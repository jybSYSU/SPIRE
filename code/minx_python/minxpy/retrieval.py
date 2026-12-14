"""MINX-derived zero-wind and direction-constrained height/wind retrieval.

Derived from NASA/Caltech MINX 4.1; see ../LICENSE.txt and ../NOTICE.md.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import IntFlag
import numpy as np
from .consensus import find_consensus
from .geometry import (CameraGeometry, as_valid_float, height_wind_samples,
                       solution_line_coefficients, zero_wind_heights)


class QualityFlag(IntFlag):
    GOOD = 0
    INSUFFICIENT_CAMERAS = 1
    POOR_GEOMETRY = 2
    NO_CONSENSUS = 4
    HEIGHT_OUT_OF_RANGE = 8
    WIND_OUT_OF_RANGE = 16
    WRONG_WIND_DIRECTION = 32
    INVALID_INPUT = 64


@dataclass(frozen=True)
class RetrievalConfig:
    min_height_agl_m: float = 250.
    max_height_ellipsoid_m: float = 6000.
    max_wind_ms: float = 30.
    min_correlation: float = 0.65
    minimum_cameras: int = 2
    max_direction_slope: float = 15.
    relaxed: bool = False
    bidirectional_wind: bool = False

    def __post_init__(self):
        vals = (self.min_height_agl_m, self.max_height_ellipsoid_m, self.max_wind_ms,
                self.min_correlation, self.max_direction_slope)
        if not all(np.isfinite(v) for v in vals):
            raise ValueError("retrieval thresholds must be finite")
        if self.min_height_agl_m < 0 or self.max_height_ellipsoid_m <= 0 or self.max_wind_ms <= 0:
            raise ValueError("invalid height or wind thresholds")
        if not 0 < self.min_correlation <= 1 or self.minimum_cameras < 2 or self.max_direction_slope <= 0:
            raise ValueError("invalid camera/correlation/slope settings")


@dataclass
class RetrievalResult:
    height_ellipsoid_m: float = float("nan")
    height_agl_m: float = float("nan")
    zero_wind_height_ellipsoid_m: float = float("nan")
    zero_wind_height_agl_m: float = float("nan")
    wind_cross_ms: float = float("nan")
    wind_along_ms: float = float("nan")
    height_camera_spread_m: float = float("nan")
    quality_flag: QualityFlag = QualityFlag.GOOD
    zero_wind_quality_flag: QualityFlag = QualityFlag.GOOD
    cameras_used: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    zero_wind_cameras_used: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    per_camera_height_m: np.ndarray = field(default_factory=lambda: np.empty(0))

    @property
    def valid(self):
        return self.quality_flag == QualityFlag.GOOD and np.isfinite(self.height_ellipsoid_m)


def retrieve_point(disparity_px, correlations, geometry: CameraGeometry,
                   wind_direction_deg=None, config: RetrievalConfig | None = None):
    """Retrieve one point from C reference-to-comparison disparity vectors.

    disparity_px: (C,2), positive cross=right and along=up in swath axes.
    wind_direction_deg is TRANSPORT TOWARD, clockwise from swath up;
    it is not a meteorological wind-from direction. None requests zero wind.
    AGL subtracts reference terrain, not fire-source terrain.
    """
    cfg = config or RetrievalConfig()
    d, corr = as_valid_float(disparity_px), as_valid_float(correlations)
    nc, ref = len(geometry.terrain_m), geometry.reference_index
    if d.shape != (nc, 2) or corr.shape != (nc,):
        raise ValueError("expected disparity_px (C,2) and correlations (C,)")
    result = RetrievalResult(per_camera_height_m=np.full(nc, np.nan))
    threshold = 0.5 if cfg.relaxed else cfg.min_correlation
    good_corr = np.isfinite(corr) & (corr >= threshold) & (corr <= 1)
    good_corr[ref] = False
    zero = zero_wind_heights(geometry, d[:, 1])
    ids = np.flatnonzero(good_corr & np.isfinite(zero) & (zero>=-500.) & (zero<=30000.))
    zcons = find_consensus(zero[ids], corr[ids], ids, minimum_cameras=cfg.minimum_cameras,
                           relaxed=cfg.relaxed)
    if not np.isfinite(zcons.value):
        result.zero_wind_quality_flag = (QualityFlag.INSUFFICIENT_CAMERAS if len(ids)<cfg.minimum_cameras
                                        else QualityFlag.NO_CONSENSUS)
    elif (zcons.value-geometry.terrain_m[ref] < cfg.min_height_agl_m
          or zcons.value > cfg.max_height_ellipsoid_m):
        result.zero_wind_quality_flag = QualityFlag.HEIGHT_OUT_OF_RANGE
    else:
        result.zero_wind_height_ellipsoid_m = zcons.value
        result.zero_wind_height_agl_m = zcons.value-geometry.terrain_m[ref]
        result.zero_wind_cameras_used = zcons.cameras
    if wind_direction_deg is None:
        result.quality_flag = result.zero_wind_quality_flag
        result.height_ellipsoid_m = result.zero_wind_height_ellipsoid_m
        result.height_agl_m = result.zero_wind_height_agl_m
        result.cameras_used = result.zero_wind_cameras_used.copy()
        result.height_camera_spread_m = zcons.spread
        result.per_camera_height_m = zero
        return result
    if not np.isfinite(wind_direction_deg):
        result.quality_flag = QualityFlag.INVALID_INPUT
        return result
    theta = np.deg2rad(float(wind_direction_deg) % 360)
    cross, along = np.sin(theta), np.cos(theta)
    if abs(cross) < 1e-8:
        result.quality_flag = QualityFlag.POOR_GEOMETRY
        return result
    slope = float(along/cross)
    # Clipping changes the supplied transport direction. Synthetic audits
    # found >250 m errors accepted as GOOD for directions 2 deg from track.
    # Reject that regime rather than manufacture a different wind prior.
    if abs(slope) > cfg.max_direction_slope:
        result.quality_flag = QualityFlag.POOR_GEOMETRY
        return result
    nreq = max(cfg.minimum_cameras, 3 if abs(slope)>=cfg.max_direction_slope/2 else 2)
    heights = np.arange(5, dtype=float)*5000.
    cx = solution_line_coefficients(heights, height_wind_samples(geometry, d[:, 0], heights, 0))
    ca = solution_line_coefficients(heights, height_wind_samples(geometry, d[:, 1], heights, 1))
    denom = ca[:, 1]-cx[:, 1]*slope
    numerical_good = np.isfinite(cx).all(axis=1) & np.isfinite(ca).all(axis=1)
    numerical_good &= np.abs(denom)>1e-10
    with np.errstate(divide="ignore", invalid="ignore"):
        h = (cx[:, 0]*slope-ca[:, 0])/denom
        vx, vy = cx[:, 0]+cx[:, 1]*h, ca[:, 0]+ca[:, 1]*h
    h[~numerical_good] = np.nan
    result.per_camera_height_m = h.copy()
    ids = np.flatnonzero(good_corr & numerical_good & (h>=-500.) & (h<=30000.))
    if len(ids) < nreq:
        result.quality_flag = QualityFlag.INSUFFICIENT_CAMERAS
        if np.count_nonzero(good_corr) >= nreq:
            result.quality_flag |= QualityFlag.POOR_GEOMETRY
        return result
    hc = find_consensus(h[ids], corr[ids], ids, minimum_cameras=nreq, relaxed=cfg.relaxed)
    if not np.isfinite(hc.value):
        result.quality_flag = QualityFlag.NO_CONSENSUS
        return result
    ids = hc.cameras
    wc = find_consensus(vx[ids], corr[ids], ids, minimum_cameras=nreq,
                        threshold_min=4., threshold_slope=0.3, relaxed=cfg.relaxed)
    wa = find_consensus(vy[ids], corr[ids], ids, minimum_cameras=nreq,
                        threshold_min=4., threshold_slope=0.3, relaxed=cfg.relaxed)
    if not np.isfinite(wc.value) or not np.isfinite(wa.value):
        result.quality_flag = QualityFlag.NO_CONSENSUS
        return result
    if hc.value-geometry.terrain_m[ref] < cfg.min_height_agl_m or hc.value > cfg.max_height_ellipsoid_m:
        result.quality_flag |= QualityFlag.HEIGHT_OUT_OF_RANGE
    if np.hypot(wc.value, wa.value) > cfg.max_wind_ms:
        result.quality_flag |= QualityFlag.WIND_OUT_OF_RANGE
    if not cfg.bidirectional_wind and (wc.value*cross < -1e-8 or wa.value*along < -1e-8):
        result.quality_flag |= QualityFlag.WRONG_WIND_DIRECTION
    if result.quality_flag != QualityFlag.GOOD:
        return result
    result.height_ellipsoid_m, result.height_agl_m = hc.value, hc.value-geometry.terrain_m[ref]
    result.wind_cross_ms, result.wind_along_ms = wc.value, wa.value
    result.cameras_used, result.height_camera_spread_m = hc.cameras, hc.spread
    return result
