import numpy as np
import pytest
from minxpy.matching import match_patch, MatchConfig
from minxpy.pipeline import retrieve_images, retrieve_points
from minxpy.examples import demo_bundle
from minxpy.retrieval import QualityFlag


def translate(image, dr, dc):
    # No periodic wrapping: pixels outside the original scene are missing.
    result = np.full_like(image, np.nan)
    r0, r1 = max(0, dr), min(image.shape[0], image.shape[0]+dr)
    c0, c1 = max(0, dc), min(image.shape[1], image.shape[1]+dc)
    result[r0:r1, c0:c1] = image[r0-dr:r1-dr, c0-dc:c1-dc]
    return result


@pytest.mark.parametrize("dr,dc", [(4, -3), (-5, 2), (0, 0)])
def test_integer_match_signs_radiance_scale_and_missing_data(dr, dc):
    image = np.random.default_rng(14).normal(size=(64, 64))
    comparison = translate(image, dr, dc)*1.8+10
    comparison[29+dr, 30+dc] = np.nan
    reference_copy = image.copy()
    m = match_patch(image, comparison, (32, 32), (8, 8),
                    config=MatchConfig(patch_size=11, subpixel=False))
    assert m.valid, m.status
    assert m.disparity_along_px == -dr
    assert m.disparity_cross_px == dc
    assert m.correlation == pytest.approx(1.)
    np.testing.assert_array_equal(image, reference_copy)


def test_fractional_match():
    yy, xx = np.mgrid[:80, :80]
    rng = np.random.default_rng(91)
    centers = rng.uniform(15, 65, (45, 2))
    amplitudes = rng.uniform(-3, 3, 45)
    def texture(y, x):
        return sum(a*np.exp(-((y-r)**2+(x-c)**2)/4.5)
                   for a, (r, c) in zip(amplitudes, centers))
    dr, dc = 2.35, -1.4
    ref = texture(yy, xx)
    cmp = texture(yy-dr, xx-dc)
    m = match_patch(ref, cmp, (40, 40), (6, 6),
                    config=MatchConfig(patch_size=21, min_peak_gap=0.001))
    assert m.valid, m.status
    assert m.disparity_along_px == pytest.approx(-dr, abs=0.15)
    assert m.disparity_cross_px == pytest.approx(dc, abs=0.15)


def test_no_texture_boundary_ambiguity_and_missing_reference():
    image = np.random.default_rng(11).normal(size=(64, 64))
    assert match_patch(np.ones((64, 64)), np.ones((64, 64)), (32, 32), (5, 5)).status == "no_texture_or_valid_pairs"
    assert match_patch(image, image, (1, 1), (5, 5)).status == "reference_edge"
    assert match_patch(image, translate(image, 5, 0), (32, 32), (5, 5)).status == "boundary_peak"
    missing = image.copy()
    missing[25:40, 25:40] = -9999
    assert match_patch(missing, image, (32, 32), (6, 6)).status == "missing_reference"
    yy, xx = np.mgrid[:64, :64]
    periodic = np.sin(xx*np.pi/2)+np.cos(yy*np.pi/2)
    m = match_patch(periodic, periodic, (32, 32), (7, 7))
    assert not m.valid and m.status == "ambiguous_peak"


def image_bundle(windy=False):
    image = np.random.default_rng(9).normal(size=(80, 80))
    dr, dc = (8, -1) if windy else (4, 0)
    images = np.array([translate(image, dr, dc), image, translate(image, -dr, -dc)])
    mask = np.zeros((80, 80), dtype=np.uint8)
    mask[40, 40] = 1
    zenith = np.array([[0., -45.], [0., 0.], [0., 45.]])
    bundle = dict(images=images, plume_mask=mask, zenith_deg=zenith,
                  terrain_m=np.full(3, 100.), time_offset_s=np.array([-55., 0., 55.]),
                  latitude_deg=np.array(30.), reference_index=1, pixel_size_m=275.)
    if windy:
        bundle["wind_direction_deg"] = np.array(90.)
    return bundle


@pytest.mark.parametrize("windy", [False, True])
def test_full_image_matching_and_stereo(windy):
    bundle = image_bundle(windy)
    run = retrieve_images(**bundle, sample_stride=1, search_radius_rc=(12, 5),
                          match_config=MatchConfig(patch_size=11, subpixel=False))
    assert run["centers_rc"].tolist() == [[40, 40]]
    assert run["match_status"].tolist() == [["good", "reference", "good"]]
    r = run["results"][0]
    assert r.valid, r.quality_flag
    assert r.height_agl_m == pytest.approx(2200. if windy else 1100., abs=10.)
    if windy:
        assert r.wind_cross_ms == pytest.approx(5., abs=0.03)
        assert abs(r.wind_along_ms) < 0.03
    else:
        assert np.isnan(r.wind_cross_ms)
    np.testing.assert_array_equal(r.cameras_used, [0, 2])


def test_image_geometry_sampled_at_matched_positions():
    b = image_bundle()
    z = np.broadcast_to(b["zenith_deg"][:, None, None, :], (3, 80, 80, 2)).copy()
    terrain = np.full((3, 80, 80), np.nan)
    terrain[1, 40, 40] = 100.
    terrain[0, 44, 40] = 100.
    terrain[2, 36, 40] = 100.
    b.update(zenith_deg=z, terrain_m=terrain)
    run = retrieve_images(**b, sample_stride=1, search_radius_rc=(8, 5),
                          match_config=MatchConfig(patch_size=11, subpixel=False))
    assert run["results"][0].valid
    assert run["results"][0].height_agl_m == pytest.approx(1100., abs=10.)


def test_empty_mask_and_invalid_image_schema():
    b = image_bundle()
    b["plume_mask"][:] = 0
    run = retrieve_images(**b)
    assert run["disparity_px"].shape == (0, 3, 2)
    assert run["match_status"].shape == (0, 3)
    b["plume_mask"][40, 40] = 2
    with pytest.raises(ValueError, match="only 0 and 1"):
        retrieve_images(**b)
    b["plume_mask"][40, 40] = 1
    with pytest.raises(ValueError):
        retrieve_images(**b, sample_stride=0)


def test_batch_per_point_geometry_and_invalid_point_retention():
    b = demo_bundle()
    n = len(b["disparity_px"])
    terrain = np.tile(b["terrain_m"], (n, 1))
    terrain[2, 4] = np.nan
    r = retrieve_points(b["disparity_px"], b["correlations"], b["zenith_deg"], terrain,
                        b["time_offset_s"], b["latitude_deg"],
                        wind_direction_deg=b["wind_direction_deg"])
    assert len(r) == n
    assert r[0].valid and r[4].valid
    assert r[2].quality_flag == QualityFlag.INVALID_INPUT
    with pytest.raises(ValueError):
        retrieve_points(b["disparity_px"], b["correlations"][:, :3], b["zenith_deg"],
                        terrain, b["time_offset_s"], 45.)

def test_native_image_disparities_rotated_into_swath_axes():
    b = image_bundle()
    angle = 20.
    # Independent flat-Earth projection of an along-native displacement.
    # Re-express the camera look tangents and disparities in swath axes.
    t = np.tan(np.deg2rad(b["zenith_deg"][:, 1]))
    z = b["zenith_deg"].copy()
    z[:, 0] = np.rad2deg(np.arctan(-t*np.sin(np.deg2rad(angle))))
    z[:, 1] = np.rad2deg(np.arctan(t*np.cos(np.deg2rad(angle))))
    b["zenith_deg"] = z
    run = retrieve_images(**b, image_to_swath_deg=angle, sample_stride=1,
                          search_radius_rc=(8, 5),
                          match_config=MatchConfig(patch_size=11, subpixel=False))
    assert run["results"][0].valid
    assert run["results"][0].height_agl_m == pytest.approx(1100., abs=10.)
    assert run["native_disparity_px"][0, 0, 1] == -4.
    assert run["disparity_px"][0, 0, 0] == pytest.approx(4*np.sin(np.deg2rad(angle)))
    assert run["disparity_px"][0, 0, 1] == pytest.approx(-4*np.cos(np.deg2rad(angle)))
