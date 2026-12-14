"""MINX FindBestValue camera consensus with explicit membership and units.

Derived from NASA/Caltech MINX 4.1; see ../LICENSE.txt and ../NOTICE.md.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Consensus:
    value: float
    cameras: np.ndarray
    spread: float


def find_consensus(values, correlations, camera_indices=None, *,
                   minimum_cameras=2, threshold_min=150., threshold_slope=0.15,
                   relaxed=False):
    """Port FindBestValue range scoring and correlation-squared weights.

    With >2 inputs, each cluster size supplies its most compact contiguous
    range, scored as range/(size+1)^2. The original accepted-range loop
    overwrites earlier candidates; this behavior is retained. Two-camera
    fallback uses the original stricter half-width. Values retain input
    units; the original final km conversion is deliberately omitted.
    """
    v, c = np.asarray(values, float), np.asarray(correlations, float)
    ids = np.arange(v.size) if camera_indices is None else np.asarray(camera_indices, int)
    if v.ndim != 1 or c.shape != v.shape or ids.shape != v.shape:
        raise ValueError("values, correlations and indices must be equally sized vectors")
    if minimum_cameras < 2 or threshold_min < 0 or threshold_slope < 0:
        raise ValueError("invalid consensus thresholds or minimum_cameras")
    ok = np.isfinite(v) & np.isfinite(c) & (c>0) & (c<=1) & (v!=-9999.)
    v, c, ids = v[ok], c[ok], ids[ok]
    empty = Consensus(float("nan"), np.empty(0, dtype=int), float("nan"))
    if len(v) < minimum_cameras:
        return empty
    factor = 2. if relaxed else 1.
    if len(v) == 2:
        width = (threshold_min+threshold_slope*np.mean(np.abs(v)))*factor*0.5
        if abs(v[1]-v[0]) > width:
            return empty
        # MINX returns early without populating IDs. Repair that bookkeeping
        # bug so the two-camera retrieval remains usable downstream.
        return Consensus(float(np.mean(v)), ids.copy(), float(np.std(v, ddof=1)))
    order = np.argsort(v, kind="stable")
    v, c, ids = v[order], c[order], ids[order]
    candidates = []
    for size in range(2, len(v)+1):
        ranges = v[size-1:]-v[:len(v)-size+1]
        start = int(np.argmin(ranges))
        candidates.append((float(ranges[start])/(size+1)**2, size, start))
    selected = None
    for _, size, start in sorted(candidates, key=lambda x: x[0]):
        if size == 2 or size < minimum_cameras:
            continue
        vals = v[start:start+size]
        span = max(float(np.ptp(vals)), 0.2)
        sd = max(float(np.std(vals, ddof=1)), 0.05)
        width = (threshold_min+threshold_slope*np.mean(np.abs(vals)))*factor
        if span <= width*(np.sqrt(sd/span)+0.35):
            selected = (start, size)
    if selected is None:
        if minimum_cameras > 2:
            return empty
        _, size, start = candidates[0]
        vals = v[start:start+size]
        width = (threshold_min+threshold_slope*np.mean(np.abs(vals)))*factor*0.5
        if np.ptp(vals) > width:
            return empty
        selected = (start, size)
    start, size = selected
    vals, weights = v[start:start+size], c[start:start+size]**2
    return Consensus(float(np.average(vals, weights=weights)), ids[start:start+size].copy(),
                     float(np.std(vals, ddof=1)))
