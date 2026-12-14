"""Reproducible synthetic inputs for exercising the CLI, not satellite validation."""
import numpy as np
from .geometry import CameraGeometry, DEFAULT_CAMERA_TIMES_S, geocentric_radius


def synthetic_disparities(geometry, height_ellipsoid_m, wind_cross_ms=0., wind_along_ms=0.):
    """Forward evaluation of the MINX spherical solution-line equations.

    This provides demo data, not an independent test of those equations.
    Tests also use flat-Earth solutions and literal IDL ray intersections.
    """
    r, ref = geometry.radius_m, geometry.reference_index
    z = np.deg2rad(geometry.zenith_deg)
    rf = r+height_ellipsoid_m
    phi = z-np.arcsin(np.sin(np.pi-z)*(r+geometry.terrain_m[:, None])/rf)
    v = np.array([wind_cross_ms, wind_along_ms])
    beta = v*geometry.time_offset_s[:, None]/rf-phi[ref]+phi
    d = beta*(r+(geometry.terrain_m+geometry.terrain_m[ref])/2)[:, None]/geometry.pixel_size_m
    d[ref] = 0.
    return d


def demo_bundle():
    zenith = np.zeros((9, 2))
    zenith[:, 1] = [-70.5, -60., -45.6, -26.1, 0., 26.1, 45.6, 60., 70.5]
    terrain = np.full(9, 400.)
    dt = DEFAULT_CAMERA_TIMES_S.copy()
    geometry = CameraGeometry(zenith, terrain, dt, float(geocentric_radius(45.)))
    heights = np.array([900., 1800., 2500., 3500., 4700.])
    directions = np.array([90., 45., 135., 225., 315.])
    speeds = np.array([4., 8., 10., 12., 7.])
    wind_cross = speeds*np.sin(np.deg2rad(directions))
    wind_along = speeds*np.cos(np.deg2rad(directions))
    disparities = np.array([synthetic_disparities(geometry, h, x, y)
                            for h, x, y in zip(heights, wind_cross, wind_along)])
    correlations = np.full((len(heights), 9), 0.95)
    correlations[:, 4] = np.nan
    return {"disparity_px": disparities, "correlations": correlations,
            "zenith_deg": zenith, "terrain_m": terrain, "time_offset_s": dt,
            "latitude_deg": np.array(45.), "wind_direction_deg": directions,
            "pixel_size_m": np.array(275.), "reference_index": np.array(4),
            "truth_height_ellipsoid_m": heights, "truth_height_agl_m": heights-400.,
            "truth_wind_cross_ms": wind_cross, "truth_wind_along_ms": wind_along}
