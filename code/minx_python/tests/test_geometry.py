import numpy as np
import pytest
from minxpy.geometry import (CameraGeometry, geocentric_radius, rotate_disparities,
                             zenith_components, zero_wind_heights, height_wind_samples)
from minxpy.examples import demo_bundle
from minxpy.retrieval import retrieve_point, RetrievalConfig, QualityFlag
from minxpy.consensus import find_consensus


def demo_geometry():
    b = demo_bundle()
    return CameraGeometry(b["zenith_deg"], b["terrain_m"], b["time_offset_s"],
                          float(geocentric_radius(45.)))


def idl_zero_wind_reference(g, d):
    # Literal scalar translation of GetZeroWindHeight, using the original
    # determinant formula rather than the vector-ray Python implementation.
    outputs = np.full(len(d), np.nan)
    ref, radius = g.reference_index, g.radius_m
    zr = np.deg2rad(g.zenith_deg[ref, 1])
    xr, yr = 0., radius+g.terrain_m[ref]
    xrp, yrp = xr-100000*np.sin(zr), yr+100000*np.cos(zr)
    for cam in range(len(d)):
        if cam == ref or not np.isfinite(d[cam]):
            continue
        beta = d[cam]*g.pixel_size_m/radius
        xc = (radius+g.terrain_m[cam])*np.cos(np.pi/2-beta)
        yc = (radius+g.terrain_m[cam])*np.sin(np.pi/2-beta)
        zn = np.deg2rad(g.zenith_deg[cam, 1])-beta
        xcp, ycp = xc-100000*np.sin(zn), yc+100000*np.cos(zn)
        determinant = (xr-xrp)*(yc-ycp)-(yr-yrp)*(xc-xcp)
        x = ((xr*yrp-yr*xrp)*(xc-xcp)-(xr-xrp)*(xc*ycp-yc*xcp))/determinant
        y = ((xr*yrp-yr*xrp)*(yc-ycp)-(yr-yrp)*(xc*ycp-yc*xcp))/determinant
        outputs[cam] = np.hypot(x, y)-radius
    return outputs


def test_radius_and_rotation():
    assert geocentric_radius(0) == pytest.approx(6378000.)
    assert geocentric_radius(90) == pytest.approx(6357000.)
    with pytest.raises(ValueError):
        geocentric_radius(91)
    np.testing.assert_allclose(rotate_disparities([[2., 3.]], 90), [[-3., 2.]])
    np.testing.assert_allclose(zenith_components([0, 90, 180], [60, 60, 60]),
                               [[0, 60], [60, 0], [0, -60]], atol=1e-12)


def test_zero_wind_against_literal_idl_with_nonzero_reference_and_terrain_relief():
    rng = np.random.default_rng(75)
    g0 = demo_geometry()
    zen = g0.zenith_deg.copy()
    zen[4, 1] = 1.1
    terrain = rng.uniform(200, 1300, 9)
    g = CameraGeometry(zen, terrain, g0.time_offset_s, g0.radius_m)
    disparities = rng.uniform(-25, 25, 9)
    actual = zero_wind_heights(g, disparities)
    expected = idl_zero_wind_reference(g, disparities)
    np.testing.assert_allclose(actual, expected, atol=1e-6, equal_nan=True)


def test_height_wind_samples_against_scalar_idl_equations():
    g = demo_geometry()
    disparity = np.array([-25, -18, -10, -4, 0, 4, 10, 18, 25.])
    heights = np.array([1000., 5000., 20000.])
    for component in (0, 1):
        actual = height_wind_samples(g, disparity, heights, component)
        for i, h in enumerate(heights):
            for cam in [0, 2, 3, 5, 6, 8]:
                z = np.deg2rad(g.zenith_deg[cam, component])
                zr = np.deg2rad(g.zenith_deg[4, component])
                rf = g.radius_m+h
                phi_ref = zr-np.arcsin(np.sin(np.pi-zr)*(g.radius_m+g.terrain_m[4])/rf)
                phi_cmp = z-np.arcsin(np.sin(np.pi-z)*(g.radius_m+g.terrain_m[cam])/rf)
                beta = disparity[cam]*g.pixel_size_m/(g.radius_m+(g.terrain_m[cam]+g.terrain_m[4])/2)
                expected = (beta+phi_ref-phi_cmp)*rf/g.time_offset_s[cam]
                assert actual[i, cam] == pytest.approx(expected, abs=1e-10)
        assert np.isnan(actual[:, 4]).all()


@pytest.mark.parametrize("direction", [30., 90., 145., 225., 300.])
def test_recover_independent_flat_earth_heights_and_winds(direction):
    # This fixture uses the independent planar displacement equation
    # displacement = (h-terrain)*(tan(z_cmp)-tan(z_ref)) + velocity*dt.
    # Huge radius eliminates curvature without sharing the forward demo code.
    g0 = demo_geometry()
    z = g0.zenith_deg.copy()
    z[:, 0] = np.linspace(-1, 1, 9)
    g = CameraGeometry(z, np.full(9, 400.), g0.time_offset_s, 1e14)
    h, speed = 2400., 9.
    velocity = speed*np.array([np.sin(np.deg2rad(direction)), np.cos(np.deg2rad(direction))])
    disparity = ((h-400.)*(np.tan(np.deg2rad(z))-np.tan(np.deg2rad(z[4])))
                 + velocity*g.time_offset_s[:, None])/g.pixel_size_m
    result = retrieve_point(disparity, np.full(9, 0.9), g, direction)
    assert result.valid, result.quality_flag
    assert result.height_ellipsoid_m == pytest.approx(h, abs=0.1)
    assert result.height_agl_m == pytest.approx(h-400., abs=0.1)
    assert result.wind_cross_ms == pytest.approx(velocity[0], abs=0.001)
    assert result.wind_along_ms == pytest.approx(velocity[1], abs=0.001)


def test_two_camera_consensus_returns_members_and_rejects_outlier():
    c = find_consensus([1000., 1040.], [0.8, 0.9], [2, 6])
    assert c.value == 1020.
    np.testing.assert_array_equal(c.cameras, [2, 6])
    c = find_consensus([1000., 1010., 1020., 5000.], [0.9]*4)
    assert set(c.cameras) == {0, 1, 2}
    assert c.value == pytest.approx(1010.)
    assert np.isnan(find_consensus([1000, 3000], [0.9]*2).value)
    assert np.isnan(find_consensus([1000, 1010], [0.9]*2, minimum_cameras=3).value)


def test_bad_data_and_direction_fail_closed_and_input_not_mutated():
    b, g = demo_bundle(), demo_geometry()
    d, corr = b["disparity_px"][1].copy(), b["correlations"][1].copy()
    original = d.copy()
    corr[:] = 0.1
    r = retrieve_point(d, corr, g, 45)
    assert not r.valid and r.quality_flag & QualityFlag.INSUFFICIENT_CAMERAS
    np.testing.assert_array_equal(d, original)
    r = retrieve_point(d, b["correlations"][1], g, 0)
    assert r.quality_flag == QualityFlag.POOR_GEOMETRY
    r = retrieve_point(d, b["correlations"][1], g, np.nan)
    assert r.quality_flag == QualityFlag.INVALID_INPUT
    r = retrieve_point(d, b["correlations"][1], g, 225)
    assert r.quality_flag & QualityFlag.WRONG_WIND_DIRECTION
    r = retrieve_point(d, b["correlations"][1], g, 45, RetrievalConfig(max_wind_ms=2))
    assert r.quality_flag & QualityFlag.WIND_OUT_OF_RANGE
    d[:] = -9999.
    assert not retrieve_point(d, b["correlations"][1], g, 45).valid


def test_spherical_demo_reconstruction():
    b, g = demo_bundle(), demo_geometry()
    errors = []
    for i in range(len(b["disparity_px"])):
        r = retrieve_point(b["disparity_px"][i], b["correlations"][i], g, b["wind_direction_deg"][i])
        assert r.valid, (i, r.quality_flag)
        errors.append(abs(r.height_ellipsoid_m-b["truth_height_ellipsoid_m"][i]))
        assert r.wind_cross_ms == pytest.approx(b["truth_wind_cross_ms"][i], abs=0.1)
        assert r.wind_along_ms == pytest.approx(b["truth_wind_along_ms"][i], abs=0.1)
    assert max(errors) < 25.


def test_invalid_geometry():
    g = demo_geometry()
    with pytest.raises(ValueError):
        CameraGeometry(g.zenith_deg, g.terrain_m, g.time_offset_s, g.radius_m, pixel_size_m=0)
    with pytest.raises(ValueError):
        CameraGeometry(g.zenith_deg, g.terrain_m, np.ones(9), g.radius_m)

@pytest.mark.parametrize("heading", [2., 178., 182., 358.])
def test_near_along_direction_is_not_silently_clipped(heading):
    from minxpy.examples import synthetic_disparities
    g = demo_geometry()
    velocity = 12*np.array([np.sin(np.deg2rad(heading)), np.cos(np.deg2rad(heading))])
    d = synthetic_disparities(g, 2500., *velocity)
    r = retrieve_point(d, np.full(9, 0.95), g, heading)
    assert r.quality_flag == QualityFlag.POOR_GEOMETRY
    assert not r.valid and np.isnan(r.height_ellipsoid_m)
