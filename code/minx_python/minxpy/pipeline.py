"""Batch retrieval from prepared disparities or prepared camera image tiles."""
from __future__ import annotations
import numpy as np
from .geometry import CameraGeometry, as_valid_float, geocentric_radius, rotate_disparities
from .matching import MatchConfig, match_patch
from .retrieval import RetrievalConfig, RetrievalResult, QualityFlag, retrieve_point


def _point_array(value, n, tail_shape, name):
    a = np.asarray(value, float)
    if a.shape == tail_shape:
        return np.broadcast_to(a, (n,)+tail_shape)
    if a.shape != (n,)+tail_shape:
        raise ValueError(f"{name} must have shape {tail_shape} or {(n,)+tail_shape}")
    return a


def retrieve_points(disparity_px, correlations, zenith_deg, terrain_m,
                    time_offset_s, latitude_deg, *, wind_direction_deg=None,
                    pixel_size_m=275., reference_index=4, config=None):
    """Batch point API. Disparities (N,C,2); geometry constant or per point."""
    d, c = np.asarray(disparity_px, float), np.asarray(correlations, float)
    if d.ndim != 3 or d.shape[2] != 2 or c.shape != d.shape[:2]:
        raise ValueError("expected disparity_px (N,C,2), correlations (N,C)")
    n, nc = d.shape[:2]
    z = _point_array(zenith_deg, n, (nc, 2), "zenith_deg")
    t = _point_array(terrain_m, n, (nc,), "terrain_m")
    dt = _point_array(time_offset_s, n, (nc,), "time_offset_s")
    lat = _point_array(latitude_deg, n, (), "latitude_deg")
    directions = None if wind_direction_deg is None else _point_array(wind_direction_deg, n, (), "wind_direction_deg")
    results = []
    for i in range(n):
        try:
            geom = CameraGeometry(z[i], t[i], dt[i], float(geocentric_radius(lat[i])),
                                  reference_index, pixel_size_m)
        except ValueError:
            results.append(RetrievalResult(quality_flag=QualityFlag.INVALID_INPUT,
                                           zero_wind_quality_flag=QualityFlag.INVALID_INPUT,
                                           per_camera_height_m=np.full(nc, np.nan)))
            continue
        results.append(retrieve_point(d[i], c[i], geom,
                                      None if directions is None else directions[i], config))
    return results


def _sample_camera_field(field, positions_rc, nc, image_shape, tail_shape, name):
    a = as_valid_float(field)
    if a.shape == (nc,)+tail_shape:
        return a.copy()
    if a.shape != (nc,)+image_shape+tail_shape:
        raise ValueError(f"{name} must be per-camera constant or a full camera grid")
    out = np.full((nc,)+tail_shape, np.nan)
    for cam, (row, col) in enumerate(positions_rc):
        if not np.isfinite([row, col]).all():
            continue
        row, col = int(np.rint(row)), int(np.rint(col))
        if 0 <= row < image_shape[0] and 0 <= col < image_shape[1]:
            out[cam] = a[cam, row, col]
    return out


def retrieve_images(images, plume_mask, zenith_deg, terrain_m, time_offset_s,
                    latitude_deg, *, wind_direction_deg=None, pixel_size_m=275.,
                    reference_index=4, sample_stride=4, search_radius_rc=None,
                    match_config=None, config=None, image_to_swath_deg=0.):
    """Match and retrieve a prepared terrain-projected tile inside a supplied mask.

    images: (C,H,W) on a common image grid; rows down, columns right.
    Geometry is in swath axes. image_to_swath_deg rotates measured image
    disparities into swath axes; zero is the existing common-swath behavior.
    zenith_deg: (C,2) or (C,H,W,2); terrain_m: (C,) or (C,H,W).
    Geometry grids are sampled at actual matched camera positions (nearest
    pixel in v0.1). latitude/direction may be scalars or (H,W) reference maps.
    The plume mask must already exist. Raw HDF/SOM ingestion, resampling,
    smoke detection and image coregistration are upstream responsibilities.
    """
    if not np.isscalar(image_to_swath_deg) or not np.isfinite(image_to_swath_deg):
        raise ValueError("image_to_swath_deg must be a finite scalar angle")
    imgs = as_valid_float(images)
    mask = np.asarray(plume_mask)
    cfg, mc = config or RetrievalConfig(), match_config or MatchConfig()
    if imgs.ndim != 3 or mask.shape != imgs.shape[1:]:
        raise ValueError("images must be (C,H,W), plume_mask must be (H,W)")
    if not np.isfinite(mask).all() or not np.isin(mask, [0, 1]).all():
        raise ValueError("plume_mask must contain only 0 and 1")
    if not isinstance(sample_stride, (int, np.integer)) or sample_stride < 1:
        raise ValueError("sample_stride must be a positive integer")
    nc, height, width = imgs.shape
    if not 0 <= reference_index < nc:
        raise ValueError("reference_index is outside the camera array")
    dt = as_valid_float(time_offset_s)
    if dt.shape != (nc,) or dt[reference_index] != 0:
        raise ValueError("image time_offset_s must be (C,) with zero at reference")
    if not np.isfinite(pixel_size_m) or pixel_size_m <= 0:
        raise ValueError("pixel_size_m must be positive")
    lat = np.asarray(latitude_deg, float)
    direction = None if wind_direction_deg is None else np.asarray(wind_direction_deg, float)
    for name, field in (("latitude_deg", lat), ("wind_direction_deg", direction)):
        if field is not None and field.shape not in ((), (height, width)):
            raise ValueError(f"{name} must be scalar or an (H,W) map")
    # Check field shapes even if the mask is empty.
    positions = np.zeros((nc, 2))
    _sample_camera_field(zenith_deg, positions, nc, (height, width), (2,), "zenith_deg")
    _sample_camera_field(terrain_m, positions, nc, (height, width), (), "terrain_m")
    if search_radius_rc is not None:
        sr = np.asarray(search_radius_rc)
        if sr.shape != (2,) or not np.isfinite(sr).all() or (sr < 1).any() or not np.equal(sr, np.floor(sr)).all():
            raise ValueError("search_radius_rc must be two positive integers")
    sample = np.zeros_like(mask, dtype=bool)
    sample[::sample_stride, ::sample_stride] = mask[::sample_stride, ::sample_stride].astype(bool)
    centers = np.argwhere(sample)
    disps, native_disps, correlations, statuses, results = [], [], [], [], []
    for row, col in centers:
        positions = np.tile([row, col], (nc, 1)).astype(float)
        z0 = _sample_camera_field(zenith_deg, positions, nc, (height, width), (2,), "zenith_deg")
        d = np.full((nc, 2), np.nan)
        corr = np.full(nc, np.nan)
        status = ["reference" if i == reference_index else "invalid_geometry" for i in range(nc)]
        for cam in range(nc):
            if cam == reference_index or not np.isfinite(z0[[reference_index, cam]]).all() or not np.isfinite(dt[cam]):
                continue
            if search_radius_rc is None:
                # Conservative local-plane search envelope, padded for terrain
                # relief; not a replacement for native-product geometry loading.
                tangent_delta = np.abs(np.tan(np.deg2rad(z0[cam]))-np.tan(np.deg2rad(z0[reference_index])))
                max_h = cfg.max_height_ellipsoid_m+2000.
                motion = abs(dt[cam])*cfg.max_wind_ms if direction is not None else 0.
                xy_radius = np.ceil((max_h*tangent_delta+motion)/pixel_size_m).astype(int)+3
                rotation = np.deg2rad(image_to_swath_deg)
                cr, sr = abs(np.cos(rotation)), abs(np.sin(rotation))
                native_radius = np.ceil([cr*xy_radius[0]+sr*xy_radius[1],
                                         sr*xy_radius[0]+cr*xy_radius[1]]).astype(int)
                radius = (max(3, int(native_radius[1])), max(3, int(native_radius[0])))
            else:
                radius = search_radius_rc
            matched = match_patch(imgs[reference_index], imgs[cam], (row, col), radius,
                                  config=mc, _prepared=True)
            status[cam] = matched.status
            if matched.valid:
                d[cam] = (matched.disparity_cross_px, matched.disparity_along_px)
                corr[cam] = matched.correlation
                positions[cam] = (matched.matched_row, matched.matched_col)
            else:
                positions[cam] = np.nan
        native_disps.append(d.copy())
        d = rotate_disparities(d, image_to_swath_deg)
        z = _sample_camera_field(zenith_deg, positions, nc, (height, width), (2,), "zenith_deg")
        t = _sample_camera_field(terrain_m, positions, nc, (height, width), (), "terrain_m")
        point_lat = float(lat if lat.ndim == 0 else lat[row, col])
        point_direction = None if direction is None else float(direction if direction.ndim == 0 else direction[row, col])
        try:
            geom = CameraGeometry(z, t, dt, float(geocentric_radius(point_lat)), reference_index, pixel_size_m)
        except ValueError:
            result = RetrievalResult(quality_flag=QualityFlag.INVALID_INPUT,
                                     zero_wind_quality_flag=QualityFlag.INVALID_INPUT,
                                     per_camera_height_m=np.full(nc, np.nan))
        else:
            result = retrieve_point(d, corr, geom, point_direction, cfg)
        disps.append(d)
        correlations.append(corr)
        statuses.append(status)
        results.append(result)
    return {"centers_rc": centers, "disparity_px": np.asarray(disps).reshape(-1, nc, 2),
            "native_disparity_px": np.asarray(native_disps).reshape(-1, nc, 2),
            "image_to_swath_deg": float(image_to_swath_deg),
            "correlations": np.asarray(correlations).reshape(-1, nc),
            "match_status": np.asarray(statuses, dtype="U32").reshape(-1, nc),
            "results": results}
