"""Spherical-earth geometry translated from MINX_stereo_height.pro.

Derived from NASA/Caltech MINX 4.1; see ../LICENSE.txt and ../NOTICE.md.
Array axes are (camera, component); component order is cross, along.
Height datum is the local ellipsoid. All lengths are meters.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

CAMERA_NAMES = ("Df", "Cf", "Bf", "Af", "An", "Aa", "Ba", "Ca", "Da")
DEFAULT_CAMERA_TIMES_S = np.array([-204., -145., -92., -45.5, 0., 45.5, 92., 145., 204.])
BAD_VALUE = -9999.0


def as_valid_float(values):
    """Map MINX fill values and nonfinite numbers to NaN without mutating input."""
    out = np.array(values, dtype=float, copy=True)
    out[(out == BAD_VALUE) | ~np.isfinite(out)] = np.nan
    return out


def geocentric_radius(latitude_deg):
    """ComputeGeocentricRadius, including MINX original Earth constants."""
    lat = np.asarray(latitude_deg, dtype=float)
    if not np.all(np.isfinite(lat) & (np.abs(lat) <= 90)):
        raise ValueError("latitude_deg must be finite and in [-90, 90]")
    a, b = 6_378_000.0, 6_357_000.0
    c, s = np.cos(np.deg2rad(lat)), np.sin(np.deg2rad(lat))
    return np.sqrt(((a*a*c)**2 + (b*b*s)**2) / ((a*c)**2 + (b*s)**2))


def zenith_components(azimuth_deg, zenith_deg, north_to_axis_deg=0.0):
    """ComputeZenithComponents using MINX camera-to-ground look convention.

    azimuth_deg is clockwise from geographic north, AFTER MINX reversal
    of the native ground-to-camera vector. Output contains signed angular
    components, not tangent-vector components, exactly as in MINX.
    """
    az = np.deg2rad(np.asarray(azimuth_deg) - np.asarray(north_to_axis_deg))
    zen = np.asarray(zenith_deg, dtype=float)
    return np.stack((zen*np.sin(az), zen*np.cos(az)), axis=-1)


def rotate_disparities(disparity_cross_along_px, som_to_swath_deg):
    """RotateDisparityComponents; use An rotation for every camera."""
    d = as_valid_float(disparity_cross_along_px)
    if d.shape[-1:] != (2,):
        raise ValueError("disparities must have a final axis of length 2")
    a = np.deg2rad(som_to_swath_deg)
    x, y = d[..., 0], d[..., 1]
    return np.stack((x*np.cos(a)-y*np.sin(a), x*np.sin(a)+y*np.cos(a)), axis=-1)


@dataclass(frozen=True)
class CameraGeometry:
    """Geometry at reference/matched terrain locations for one sample.

    zenith_deg: (C,2) signed cross/along angles in swath axes.
    terrain_m: (C,) terrain elevations above the local ellipsoid.
    time_offset_s: (C,) signed acquisition times relative to reference.
    Forward times are negative, aft times positive. Scientific retrievals
    need actual product geometry/times, not nominal view angles.
    """
    zenith_deg: np.ndarray
    terrain_m: np.ndarray
    time_offset_s: np.ndarray
    radius_m: float
    reference_index: int = 4
    pixel_size_m: float = 275.0

    def __post_init__(self):
        z, t, dt = map(as_valid_float, (self.zenith_deg, self.terrain_m, self.time_offset_s))
        if z.ndim != 2 or z.shape[1] != 2:
            raise ValueError("zenith_deg must have shape (camera,2)")
        if t.shape != (len(z),) or dt.shape != t.shape:
            raise ValueError("terrain_m and time_offset_s must have shape (camera,)")
        if not 0 <= self.reference_index < len(z):
            raise ValueError("reference_index is outside the camera array")
        if not np.isfinite(self.radius_m) or self.radius_m <= 0:
            raise ValueError("radius_m must be finite and positive")
        if not np.isfinite(self.pixel_size_m) or self.pixel_size_m <= 0:
            raise ValueError("pixel_size_m must be finite and positive")
        if not np.isfinite(z[self.reference_index]).all() or not np.isfinite(t[self.reference_index]):
            raise ValueError("reference camera geometry and terrain must be valid")
        if dt[self.reference_index] != 0:
            raise ValueError("reference camera time_offset_s must be zero")
        if np.any(np.abs(z[np.isfinite(z)]) >= 90):
            raise ValueError("signed zenith components must have absolute value <90 deg")
        object.__setattr__(self, "zenith_deg", z)
        object.__setattr__(self, "terrain_m", t)
        object.__setattr__(self, "time_offset_s", dt)


def height_wind_samples(geometry: CameraGeometry, disparity_px, heights_m, component: int):
    """GetHeightWindSolutionLine: winds at trial ellipsoid heights, (H,C)."""
    d, h = as_valid_float(disparity_px), np.asarray(heights_m, dtype=float)
    if d.shape != (len(geometry.terrain_m),) or h.ndim != 1:
        raise ValueError("expected disparities (C,) and heights (H,)")
    if component not in (0, 1):
        raise ValueError("component must be 0 (cross) or 1 (along)")
    ref, r = geometry.reference_index, geometry.radius_m
    z = np.deg2rad(geometry.zenith_deg[:, component])
    rf = r+h[:, None]
    valid = np.isfinite(d) & np.isfinite(z) & np.isfinite(geometry.terrain_m)
    valid &= np.isfinite(geometry.time_offset_s) & (geometry.time_offset_s != 0)
    valid[ref] = False
    with np.errstate(invalid="ignore", divide="ignore"):
        ref_phi = z[ref]-np.arcsin(np.sin(np.pi-z[ref])*(r+geometry.terrain_m[ref])/rf)
        cmp_phi = z-np.arcsin(np.sin(np.pi-z)*(r+geometry.terrain_m)/rf)
        beta = d*geometry.pixel_size_m/(r+(geometry.terrain_m+geometry.terrain_m[ref])/2)
        winds = (beta+ref_phi-cmp_phi)*rf/geometry.time_offset_s
    winds[:, ~valid] = np.nan
    winds[~np.isfinite(winds)] = np.nan
    return winds


def solution_line_coefficients(heights_m, winds):
    """Weighted v=a+b*h fits (C,2), following GetSolutionLineEquation.

    MEASURE_ERRORS=sqrt(abs(v)) implies weights 1/abs(v). An error floor
    makes exact zero wind defined; constant solution lines are retained.
    """
    h, w = np.asarray(heights_m, float), np.asarray(winds, float)
    if h.ndim != 1 or w.ndim != 2 or w.shape[0] != len(h):
        raise ValueError("expected heights (H,) and winds (H,C)")
    out = np.full((w.shape[1], 2), np.nan)
    for cam in range(w.shape[1]):
        y = w[:, cam]
        ok = np.isfinite(y) & np.isfinite(h)
        if ok.sum() < 3 or np.ptp(h[ok]) == 0:
            continue
        x, y = h[ok], y[ok]
        if np.ptp(y) > 1e-10 and abs(np.corrcoef(x, y)[0, 1]) < 0.99:
            continue
        weights = 1/np.maximum(np.abs(y), 1e-8)
        xm, ym = np.average(x, weights=weights), np.average(y, weights=weights)
        b = np.sum(weights*(x-xm)*(y-ym))/np.sum(weights*(x-xm)**2)
        out[cam] = (ym-b*xm, b)
    return out


def zero_wind_heights(geometry: CameraGeometry, disparity_along_px):
    """GetZeroWindHeight: intersect rays on the curved Earth, return meters."""
    d = as_valid_float(disparity_along_px)
    if d.shape != geometry.terrain_m.shape:
        raise ValueError("disparity_along_px must have shape (camera,)")
    ref, r = geometry.reference_index, geometry.radius_m
    z = np.deg2rad(geometry.zenith_deg[:, 1])
    beta = d*geometry.pixel_size_m/r
    p0 = np.array([0., r+geometry.terrain_m[ref]])
    u0 = np.array([-np.sin(z[ref]), np.cos(z[ref])])
    pc = np.stack(((r+geometry.terrain_m)*np.sin(beta),
                   (r+geometry.terrain_m)*np.cos(beta)), axis=-1)
    uc = np.stack((-np.sin(z-beta), np.cos(z-beta)), axis=-1)
    det = u0[0]*uc[:, 1]-u0[1]*uc[:, 0]
    delta = pc-p0
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = (delta[:, 0]*uc[:, 1]-delta[:, 1]*uc[:, 0])/det
        sol = p0+distance[:, None]*u0
        h = np.hypot(sol[:, 0], sol[:, 1])-r
    valid = np.isfinite(d) & np.isfinite(geometry.terrain_m) & (np.abs(det)>1e-12) & np.isfinite(z)
    valid[ref] = False
    return np.where(valid & np.isfinite(h), h, np.nan)
