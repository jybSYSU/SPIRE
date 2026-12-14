"""Normalized patch correlation on prepared common-grid camera images.

The metric follows MINX CorrelatePlume. Search and quadratic subpixel
refinement are new NumPy implementations, not an exact IDL matcher port.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .geometry import as_valid_float


@dataclass(frozen=True)
class MatchConfig:
    patch_size: int = 15
    min_correlation: float = 0.65
    min_valid_fraction: float = 0.8
    min_peak_gap: float = 0.02
    subpixel: bool = True
    reject_boundary_peak: bool = True

    def __post_init__(self):
        if self.patch_size < 3 or self.patch_size % 2 != 1:
            raise ValueError("patch_size must be an odd integer >=3")
        if not 0 < self.min_correlation <= 1 or not 0 < self.min_valid_fraction <= 1:
            raise ValueError("invalid correlation or valid-fraction threshold")
        if not 0 <= self.min_peak_gap <= 2:
            raise ValueError("min_peak_gap must lie in [0,2]")


@dataclass(frozen=True)
class MatchResult:
    disparity_cross_px: float = float("nan")
    disparity_along_px: float = float("nan")
    correlation: float = float("nan")
    peak_gap: float = float("nan")
    status: str = "invalid"
    matched_row: float = float("nan")
    matched_col: float = float("nan")

    @property
    def valid(self):
        return self.status == "good"


def _quadratic_peak(surface, row, col):
    """Concave 2-D quadratic fit on the 3x3 neighborhood, bounded to one pixel."""
    if row == 0 or col == 0 or row == surface.shape[0]-1 or col == surface.shape[1]-1:
        return 0., 0.
    patch = surface[row-1:row+2, col-1:col+2]
    if not np.isfinite(patch).all():
        return 0., 0.
    y, x = np.mgrid[-1:2, -1:2]
    design = np.stack((x*x, y*y, x*y, x, y, np.ones_like(x)), axis=-1).reshape(-1, 6)
    a, b, c, d, e, _ = np.linalg.lstsq(design, patch.ravel(), rcond=None)[0]
    hessian = np.array([[2*a, c], [c, 2*b]])
    if np.max(np.linalg.eigvalsh(hessian)) >= -1e-12:
        return 0., 0.
    delta = -np.linalg.solve(hessian, [d, e])
    if np.max(np.abs(delta)) > 1:
        return 0., 0.
    return float(delta[1]), float(delta[0])


def match_patch(reference, comparison, center_rc, search_radius_rc, *,
                config: MatchConfig | None = None, expected_offset_rc=(0, 0),
                _prepared=False):
    """Find comparison patch and return reference-to-comparison swath disparity.

    Arrays are [row,col], row increases DOWN. Returned along disparity is
    NEGATIVE row displacement; cross disparity is positive col displacement.
    Inputs must already share terrain projection, orientation, and resolution.
    -9999/NaN/Inf are missing. No wrapping at image boundaries.
    """
    cfg = config or MatchConfig()
    ref = np.asarray(reference, float) if _prepared else as_valid_float(reference)
    cmp = np.asarray(comparison, float) if _prepared else as_valid_float(comparison)
    if ref.ndim != 2 or cmp.shape != ref.shape:
        raise ValueError("reference and comparison must be equally shaped 2-D arrays")
    center = np.asarray(center_rc)
    radius = np.asarray(search_radius_rc)
    offset = np.asarray(expected_offset_rc)
    if center.shape != (2,) or radius.shape != (2,) or offset.shape != (2,):
        raise ValueError("center, radius and expected offset must be length-two vectors")
    if not np.isfinite(center).all() or not np.equal(center, np.floor(center)).all():
        raise ValueError("center_rc must contain finite integer coordinates")
    if not np.isfinite(radius).all() or (radius < 1).any() or not np.equal(radius, np.floor(radius)).all():
        raise ValueError("search radii must be positive integers")
    if not np.isfinite(offset).all():
        raise ValueError("expected_offset_rc must be finite")
    row, col = center.astype(int)
    rr, rc = radius.astype(int)
    half = cfg.patch_size//2
    height, width = ref.shape
    if row-half < 0 or col-half < 0 or row+half >= height or col+half >= width:
        return MatchResult(status="reference_edge")
    patch = ref[row-half:row+half+1, col-half:col+half+1]
    if np.isfinite(patch).sum() < np.ceil(patch.size*cfg.min_valid_fraction):
        return MatchResult(status="missing_reference")
    er, ec = np.rint(offset).astype(int)
    lo_r, hi_r = max(half, row+er-rr), min(height-half-1, row+er+rr)
    lo_c, hi_c = max(half, col+ec-rc), min(width-half-1, col+ec+rc)
    if lo_r > hi_r or lo_c > hi_c:
        return MatchResult(status="comparison_edge")
    region = cmp[lo_r-half:hi_r+half+1, lo_c-half:hi_c+half+1]
    windows = np.lib.stride_tricks.sliding_window_view(region, patch.shape)
    surface = np.full(windows.shape[:2], np.nan)
    # Chunk rows so large searches do not materialize all patch candidates.
    chunk_rows = max(1, 500_000//max(1, windows.shape[1]*patch.size))
    for start in range(0, windows.shape[0], chunk_rows):
        block = windows[start:start+chunk_rows]
        good = np.isfinite(block) & np.isfinite(patch)
        count = good.sum(axis=(-1, -2))
        denom_count = np.maximum(count, 1)
        f = np.where(good, patch, 0.)
        g = np.where(good, block, 0.)
        fm = f.sum(axis=(-1, -2))/denom_count
        gm = g.sum(axis=(-1, -2))/denom_count
        f = np.where(good, f-fm[..., None, None], 0.)
        g = np.where(good, g-gm[..., None, None], 0.)
        ff = (f*f).sum(axis=(-1, -2))
        gg = (g*g).sum(axis=(-1, -2))
        norm = np.sqrt(ff*gg)
        with np.errstate(divide="ignore", invalid="ignore"):
            score = (f*g).sum(axis=(-1, -2))/norm
        ok = (count >= np.ceil(patch.size*cfg.min_valid_fraction)) & (norm>1e-20)
        surface[start:start+len(block)] = np.where(ok, np.clip(score, -1, 1), np.nan)
    if not np.isfinite(surface).any():
        return MatchResult(status="no_texture_or_valid_pairs")
    pr, pc = np.unravel_index(np.nanargmax(surface), surface.shape)
    peak = float(surface[pr, pc])
    alternate = surface.copy()
    alternate[max(0, pr-1):pr+2, max(0, pc-1):pc+2] = np.nan
    gap = peak-float(np.nanmax(alternate)) if np.isfinite(alternate).any() else float("nan")
    if peak < cfg.min_correlation:
        return MatchResult(correlation=peak, peak_gap=gap, status="low_correlation")
    if cfg.reject_boundary_peak and (pr in (0, surface.shape[0]-1) or pc in (0, surface.shape[1]-1)):
        return MatchResult(correlation=peak, peak_gap=gap, status="boundary_peak")
    if np.isfinite(gap) and gap < cfg.min_peak_gap:
        return MatchResult(correlation=peak, peak_gap=gap, status="ambiguous_peak")
    dr, dc = _quadratic_peak(surface, pr, pc) if cfg.subpixel else (0., 0.)
    matched_row, matched_col = lo_r+pr+dr, lo_c+pc+dc
    return MatchResult(float(matched_col-col), float(row-matched_row), peak, gap,
                       "good", float(matched_row), float(matched_col))
