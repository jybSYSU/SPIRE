#!/usr/bin/env python3
"""Faithful Python replica of the MINX V4.1 plume-height front end, on float L1B2.

The published MINX file header states the settings this replicates (O053750-B087-SPWB01):
  Retrieved with band: Both - Blue | matcher: Medium | cameras: A B C | precision: Normal
  Registration corrected: Yes | min ht 0.25 km | max ht 6 km | sample spacing 1.1 km

Replicated, procedure by procedure:
  stack        3 blocks (blk-1, blk, blk+1; 2 at the first/last block) on MINX's assembled grid: rows = 512*(block-first) +
               line, cols = GetBlockShifts cumulative cross-track shift + sample (MINX.pro)
  pass 1       MINX_stereo_disparities.pro FindDisparities at 1100 m (GetRawImageAllAt1100:
               4x4 mean for hi-res bands, native pixels for 1100 m bands), asymmetric comparison
               window = edge ring 2 + core (parallax one-sided, wind ring two-sided), integer peak
  pass 2       275 m; 1100 m bands of the off-nadir cameras are regressed against the red band
               (RegressBandAgainstRed), +-4 px search around the pass-1 offset, cubic x5 sub-peak
               (CorrelatePlume); thresholds 0.65 / 0.65
  geometry     nominal view angles, or per-point GP_GMP zenith/azimuth (GetGeomData +
               AdjustCamZenithForTerrain + ComputeZenithComponents)
  retrieval    minxpy.retrieve_point (translation of MINX_stereo_height.pro), untouched.
Disparity fed to minxpy: (cross = +col, along = -row), as MINX ("positive if right and above").
Direction line P1 -> P2 is the transport direction; angle clockwise from swath up.

usage: minxrep.py <case> [--band Blue|Red] [--cams ABC|ABCD] [--geom nominal|gp] [--pts N] [--diag]
"""
import json, sys, time
from pathlib import Path
import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402
sys.path.insert(0, str(PATHS.MINXPY))
from make_ai_input import parse_plume_file  # noqa: E402
from minxpy.retrieval import retrieve_point, RetrievalConfig  # noqa: E402
from minxpy.geometry import CameraGeometry, DEFAULT_CAMERA_TIMES_S, geocentric_radius  # noqa: E402

ROOT = PATHS.CHAIN_HOME
NINECAM = PATHS.L1B2
CAMS = ("DF", "CF", "BF", "AF", "AN", "AA", "BA", "CA", "DA")     # file-name tokens, Df..Da
VIEW = np.array([-70.5, -60.0, -45.6, -26.1, 0.0, 26.1, 45.6, 60.0, 70.5])
DT = np.array(DEFAULT_CAMERA_TIMES_S, float)
PIX_KM, MAX_HGHT_KM, MAX_WIND_MS, ALT_KM = 0.275, 6.0, 30.0, 705.0
CORR_SIZE_PASS1 = {0: 11, 1: 11, 2: 9, 3: 9, 5: 9, 6: 9, 7: 11, 8: 11}    # Medium matcher
CORR_SIZE_PASS2 = {0: 11, 1: 9, 2: 7, 3: 7, 5: 7, 6: 7, 7: 9, 8: 11}
EDGE, MIN_CORR, HALF_PASS2, FINE = 2, 0.65, 3, 5
FILL = 65515
CAM_SETS = {"ABC": [3, 5, 2, 6, 1, 7], "ABCD": [3, 5, 2, 6, 1, 7, 0, 8], "AB": [3, 5, 2, 6]}
FAIL = {0: "ok", 1: "lowcorr", 2: "slope", 3: "lowcorr1", 4: "edge2", 5: "lowcorr2", 6: "nomatch", 7: "window"}
SDS = {"Red": "Red Radiance/RDQI", "Blue": "Blue Radiance/RDQI"}


# ----------------------------------------------------------------------------- data
def l1b2(orbit, cam):
    return sorted((NINECAM / orbit).glob(f"MISR_AM1_GRP_TERRAIN_GM_*_O{orbit}_{cam}_F03_0024.hdf"))[0]


def gp_file(orbit):
    return sorted((NINECAM / orbit).glob(f"MISR_AM1_GP_GMP_*_O{orbit}_*.hdf"))[0]


def read_blocks(path, sds, b0, b1):
    """(nb*nlines, ncols) float; 0 where fill or RDQI > 1 (MINX treats radiance <= 0 as bad)."""
    from pyhdf.SD import SD, SDC
    sd = SD(str(path), SDC.READ)
    try:
        s = sd.select(sds); shp = s.info()[2]
        raw = np.asarray(s.get(start=(b0 - 1, 0, 0), count=(b1 - b0 + 1, shp[1], shp[2]))).astype(np.uint16)
    finally:
        sd.end()
    good = (raw != FILL) & ((raw & 3) <= 1)
    return np.where(good, raw >> 2, 0).astype(np.float32).reshape(-1, shp[2])


def block_shifts(an_file, b0, b1):
    """MINX GetBlockShifts: cumulative ROUND((ULCy[i]-ULCy[i-1]) / pixel size) over the loaded blocks."""
    from pyhdf.HDF import HDF
    from pyhdf import hdfext as C
    from pyhdf.VS import VS
    hdf = HDF(str(an_file), C.DFACC_READ); vs = VS(hdf)
    vd = vs.attach("PerBlockMetadataCommon")
    recs = np.array(vd.read(vd.inquire()[0]), float)
    vd.detach(); vs.end(); hdf.close()
    bn = recs[:, 0].astype(int)
    idx = {int(b): i for i, b in enumerate(bn)}
    i = np.array([idx[b] for b in range(b0, b1 + 1)])
    uly, lry = recs[i, 3] / 1000.0, recs[i, 5] / 1000.0
    pix = (lry[0] - uly[0]) / 2048.0
    return np.r_[0, np.cumsum(np.round(np.diff(uly) / pix))].astype(int)


class Band:
    """One band, 9 cameras, on the assembled 3-block grid. hi = 275 m array, lo = 1100 m array."""

    def __init__(self, orbit, band, b0, b1, shifts):
        self.hi = [None] * 9; self.lo = [None] * 9
        for k, cam in enumerate(CAMS):
            a = read_blocks(l1b2(orbit, cam), SDS[band], b0, b1)
            hires = a.shape[1] == 2048
            f = 1 if hires else 4
            nb = b1 - b0 + 1; L = a.shape[0] // nb; W = a.shape[1]
            x = (shifts - shifts.min()) // f
            out = np.zeros((a.shape[0], W + x.max()), np.float32)
            for i in range(nb):
                out[i * L:(i + 1) * L, x[i]:x[i] + W] = a[i * L:(i + 1) * L]
            (self.hi if hires else self.lo)[k] = out
        self.sizey, self.sizex = self.hi[4].shape                     # An is hi-res in both bands


def to1100(a):
    """GetRawImageAllAt1100 for hi-res data: 4x4 mean of the valid (>0) pixels."""
    H, W = a.shape
    b = a.reshape(H // 4, 4, W // 4, 4)
    n = (b > 0).sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(b > 0, b, 0).sum(axis=(1, 3)) / n
    return np.where(n > 0, m, np.nan).astype(np.float32)


def arr110(band, k):
    return to1100(band.hi[k]) if band.lo[k] is None else np.where(band.lo[k] > 0, band.lo[k], np.nan).astype(np.float32)


# ----------------------------------------------------------------------------- numerics
def _kubic(t):
    a = -0.5
    t = np.asarray(t, float)
    r1 = (a + 2) * t ** 3 - (a + 3) * t ** 2 + 1
    r2 = a * t ** 3 - 5 * a * t ** 2 + 8 * a * t - 4 * a
    return np.where(t < 1, r1, np.where(t < 2, r2, 0.0))


def expand_cubic(a, f):
    """IDL CONGRID/CUBIC=-0.5 equivalent: expand by an integer factor, cell-centre aligned."""
    H, W = a.shape
    t = (np.arange(W * f) + 0.5) / f - 0.5
    i0 = np.floor(t).astype(int); u = t - i0
    wx = np.stack([_kubic(u + 1), _kubic(u), _kubic(1 - u), _kubic(2 - u)], 1)
    ix = np.clip(i0[None, :] + np.array([-1, 0, 1, 2])[:, None], 0, W - 1)      # (4, Wo)
    t = (np.arange(H * f) + 0.5) / f - 0.5
    j0 = np.floor(t).astype(int); v = t - j0
    wy = np.stack([_kubic(v + 1), _kubic(v), _kubic(1 - v), _kubic(2 - v)], 1)
    iy = np.clip(j0[None, :] + np.array([-1, 0, 1, 2])[:, None], 0, H - 1)
    tmp = np.einsum("ok,hok->ho", wx, a[:, ix.T])                                # along x -> (H, Wo)
    return np.einsum("ok,okw->ow", wy, tmp[iy.T])                                # along y -> (Ho, Wo)


def ncc_matrix(ref, cmp_):
    """NCC of ref (p,p) at every top-left position of cmp_; masked to pixels finite in both."""
    from numpy.lib.stride_tricks import sliding_window_view
    p = ref.shape[0]
    win = sliding_window_view(cmp_, (p, p))
    ok = np.isfinite(win) & np.isfinite(ref)
    n = ok.sum(axis=(2, 3))
    a = np.where(ok, ref, 0.0); b = np.where(ok, win, 0.0)
    am = a.sum(axis=(2, 3)) / np.maximum(n, 1); bm = b.sum(axis=(2, 3)) / np.maximum(n, 1)
    da = (a - am[..., None, None]) * ok; db = (b - bm[..., None, None]) * ok
    den = np.sqrt((da * da).sum(axis=(2, 3)) * (db * db).sum(axis=(2, 3)))
    with np.errstate(invalid="ignore", divide="ignore"):
        s = (da * db).sum(axis=(2, 3)) / den
    s[n < 2] = np.nan
    return s


def good(a):
    return np.where(a > 0, a, np.nan).astype(np.float32)


# ----------------------------------------------------------------------------- costs
def chan_matrix(ref, cmp_, mode="cos"):
    """Similarity of a multi-channel reference patch ref (p,p,C) at every top-left position of
    cmp_ (h,w,C).  cos: mean over the patch of the per-pixel cosine; dot: mean per-pixel product
    (channels +-1 -> 1 - 2*hamming/nbits).  Pixels where either vector is all zero are ignored."""
    from numpy.lib.stride_tricks import sliding_window_view
    if ref.ndim == 2:
        return ncc_matrix(ref, cmp_)
    p, _, C = ref.shape
    win = sliding_window_view(cmp_, (p, p, C))[..., 0, :, :, :]        # (h-p+1, w-p+1, p, p, C)
    rn = np.sqrt((ref * ref).sum(-1))                                   # (p,p)
    wn = np.sqrt((win * win).sum(-1))                                   # (h,w,p,p)
    ok = (rn > 0) & (wn > 0)
    n = ok.sum(axis=(2, 3))
    if mode == "dot":
        s = (win * ref[None, None]).sum(-1) / C                 # mean over channels: 1 - 2*hamming/nbits
    else:
        with np.errstate(invalid="ignore", divide="ignore"):
            s = (win * ref[None, None]).sum(-1) / (rn[None, None] * wn)
    s = np.where(ok, s, 0.0).sum(axis=(2, 3)) / np.maximum(n, 1)
    s[n < 2] = np.nan
    return s


class Cost:
    """Matching-cost plug-in.  prepare() builds the per-camera stacks; p1_* / p2_* hand the reference
    patch and the comparison window of each pass to sim().  MINX's own cost is Radiance."""
    name = "base"
    thr1 = MIN_CORR
    thr2 = MIN_CORR

    def prepare(self, band, red):
        self.band, self.red = band, red
        self.sizey, self.sizex = band.sizey, band.sizex

    def p1_ref(self, rb, re):
        raise NotImplementedError

    def p1_cmp(self, k, b110, e110):
        raise NotImplementedError

    def p2_ref(self, x0, y0, x1, y1):
        """Reference patch of pass 2 between the (clipped) window corners; must be (p2, p2) or the point fails."""
        raise NotImplementedError

    def p2_cmp(self, k, x1, y1, n):
        raise NotImplementedError

    def sim(self, ref, cmp_):
        return ncc_matrix(ref, cmp_)

    def confidence(self, value, which, where):
        """Confidence recorded for a peak (used by the thresholds and the backend's weights).
        Default: the similarity at the peak."""
        return value

    def sim1(self, ref, cmp_):                      # pass 1 / pass 2 hooks (default: the same similarity)
        return self.sim(ref, cmp_)

    def sim2(self, ref, cmp_):
        return self.sim(ref, cmp_)


class Hybrid(Cost):
    """Pass 1 from one cost, pass 2 from another ('hybrid:A:B'): e.g. hybrid:ncc:cnn."""
    def __init__(self, first, second):
        self.a, self.b = first, second
        self.name = f"hybrid_{first.name}_{second.name}"
        self.thr1, self.thr2 = first.thr1, second.thr2

    def prepare(self, band, red):
        self.a.prepare(band, red); self.b.prepare(band, red)
        self.sizey, self.sizex = band.sizey, band.sizex

    def p1_ref(self, rb, re):
        return self.a.p1_ref(rb, re)

    def p1_cmp(self, k, b110, e110):
        return self.a.p1_cmp(k, b110, e110)

    def sim1(self, ref, cmp_):
        return self.a.sim1(ref, cmp_)

    def p2_ref(self, x0, y0, x1, y1):
        return self.b.p2_ref(x0, y0, x1, y1)

    def p2_cmp(self, k, x1, y1, n):
        return self.b.p2_cmp(k, x1, y1, n)

    def sim2(self, ref, cmp_):
        return self.b.sim2(ref, cmp_)


class Radiance(Cost):
    """MINX: NCC on the radiance of the chosen band (lo-res off-nadir blue regressed against red)."""
    name = "ncc"

    def prepare(self, band, red):
        super().prepare(band, red)
        self.a110 = {k: arr110(band, k) for k in range(9)}

    def p1_ref(self, rb, re):
        return good(self.a110[4][rb[1] // 4:re[1] // 4 + 1, rb[0] // 4:re[0] // 4 + 1])

    def p1_cmp(self, k, b110, e110):
        return good(self.a110[k][b110[1]:e110[1] + 1, b110[0]:e110[0] + 1])

    def p2_ref(self, x0, y0, x1, y1):
        return good(self.band.hi[4][y0:y1, x0:x1])

    def p2_cmp(self, k, x1, y1, n):
        x2, y2 = x1 + n - 1, y1 + n - 1
        if self.band.lo[k] is None:
            return good(self.band.hi[k][y1:y2 + 1, x1:x2 + 1])
        return regress_window(self.band, self.red, k, x1, x2, y1, y2)


def log_radiance(a):
    """log of the 275 m radiance stack (0 -> nan)."""
    return np.where(a > 0, np.log(np.where(a > 0, a, 1.0)), np.nan).astype(np.float32)


def feat_loghp(a, sigma=4.0):
    """log-radiance minus a Gaussian low-pass: fine texture without the plume-scale brightness ramp."""
    from scipy.ndimage import gaussian_filter
    L = log_radiance(a)
    filled = np.where(np.isfinite(L), L, np.nanmean(L)).astype(np.float32)
    v = np.isfinite(L).astype(np.float32)
    hp = filled - gaussian_filter(filled * v, sigma) / np.maximum(gaussian_filter(v, sigma), 1e-3)
    return np.where(np.isfinite(L), hp, np.nan).astype(np.float32)[..., None]


def feat_grad(a, sigma=1.0):
    """unit gradient vectors of the Gaussian-smoothed log radiance: cosine = gradient-direction agreement."""
    from scipy.ndimage import gaussian_filter
    L = log_radiance(a)
    filled = np.where(np.isfinite(L), L, np.nanmean(L)).astype(np.float32)
    v = np.isfinite(L).astype(np.float32)
    sm = gaussian_filter(filled * v, sigma) / np.maximum(gaussian_filter(v, sigma), 1e-3)
    gy, gx = np.gradient(sm)
    nrm = np.sqrt(gx * gx + gy * gy)
    ok = (v > 0.99) & (nrm > 1e-3)
    g = np.stack([gx, gy], -1) / np.maximum(nrm, 1e-6)[..., None]
    return np.where(ok[..., None], g, 0.0).astype(np.float32)


def feat_census(a, r=2):
    """5x5 census transform as +-1 channels (invalid pixels or centres -> 0); use with mode 'dot'."""
    L = log_radiance(a)
    okc = np.isfinite(L)
    filled = np.where(okc, L, 0.0).astype(np.float32)
    H, W = L.shape
    out = np.zeros((H, W, (2 * r + 1) ** 2 - 1), np.float32)
    c = 0
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx == 0 and dy == 0:
                continue
            nb = np.roll(np.roll(filled, dy, axis=0), dx, axis=1)
            okn = np.roll(np.roll(okc, dy, axis=0), dx, axis=1)
            m = okc & okn
            out[..., c] = np.where(m, np.sign(filled - nb), 0.0)
            c += 1
    return out


FEATURES = {"loghp": feat_loghp, "grad": feat_grad, "census": feat_census}


class Feature(Cost):
    """Channels per pixel from a feature function of each camera's 275 m Red radiance; pass 1 uses
    their 4x4 block means, pass 2 the native pixels.  sim mode: cos / dot / ncc (single channel).
    conf = 'own': the similarity at the peak is the confidence; 'ncc': the NCC of the Red radiance at
    the learned peak (the cost localises, NCC confirms)."""

    def __init__(self, feature, mode, thr1=None, thr2=None, conf="own"):
        self.fn = FEATURES[feature] if isinstance(feature, str) else feature
        self.name = getattr(self.fn, "name", feature if isinstance(feature, str) else "feature")
        self.mode = mode
        if thr1 is not None:
            self.thr1 = thr1
        if thr2 is not None:
            self.thr2 = thr2
        self.conf = conf                # 'own': the similarity at the peak; 'ncc': NCC of the Red radiance at the peak

    def prepare(self, band, red):
        super().prepare(band, red)
        self.f275 = [self.fn(red.hi[k]) for k in range(9)]
        self.f110 = [to1100_masked(f) for f in self.f275]
        self._n1 = {}
        self._n2 = {}
        if self.conf == "ncc":
            self.a110 = {k: arr110(red, k) for k in range(9)}
            self.hi = {k: good(red.hi[k]) for k in range(9)}

    def p1_ref(self, rb, re):
        self._r1 = (rb, re)
        return self.f110[4][rb[1] // 4:re[1] // 4 + 1, rb[0] // 4:re[0] // 4 + 1]

    def p1_cmp(self, k, b110, e110):
        if self.conf == "ncc":
            rb, re = self._r1
            self._n1 = ncc_matrix(good(self.a110[4][rb[1] // 4:re[1] // 4 + 1, rb[0] // 4:re[0] // 4 + 1]), good(self.a110[k][b110[1]:e110[1] + 1, b110[0]:e110[0] + 1]))
        return self.f110[k][b110[1]:e110[1] + 1, b110[0]:e110[0] + 1]

    def p2_ref(self, x0, y0, x1, y1):
        self._r2 = (x0, y0, x1, y1)
        return self.f275[4][y0:y1, x0:x1]

    def p2_cmp(self, k, x1, y1, n):
        if self.conf == "ncc":
            x0, y0, xa, ya = self._r2
            self._n2 = ncc_matrix(self.hi[4][y0:ya, x0:xa], self.hi[k][y1:y1 + n, x1:x1 + n])
        return self.f275[k][y1:y1 + n, x1:x1 + n]

    def confidence(self, value, which, where):
        if self.conf != "ncc":
            return value
        if which == "p1":
            iy, ix = where
            return float(self._n1[iy, ix])
        fy, fx, c1 = where
        r = int(round((fy + 0.5) / FINE - 0.5)); c = int(round((fx + 0.5) / FINE - 0.5))
        return float(self._n2[c1 + r, c1 + c])

    def sim(self, ref, cmp_):
        if ref.ndim == 2:
            return ncc_matrix(ref, cmp_)
        return chan_matrix(np.nan_to_num(ref), np.nan_to_num(cmp_), self.mode)


def make_cost(name, thr1=None, thr2=None):
    """'ncc' (MINX radiance), 'feature:<name>:<mode>' e.g. feature:grad:cos, or an object name in COSTS."""
    if name == "ncc":
        c = Radiance()
    elif name.startswith("hybrid:"):
        _, a, b = name.split(":")
        c = Hybrid(make_cost(a, thr1, thr2), make_cost(b, thr1, thr2))
    elif name.startswith("feature:"):
        _, feat, mode = name.split(":")
        c = Feature(feat, mode)
    else:
        c = COSTS[name]()
    if thr1 is not None:
        c.thr1 = thr1
    if thr2 is not None:
        c.thr2 = thr2
    return c


COSTS = {}


def to1100_masked(f):
    """4x4 block mean of a (H,W,C) feature stack; all-invalid blocks -> nan."""
    H, W, C = f.shape
    b = f.reshape(H // 4, 4, W // 4, 4, C)
    valid = np.isfinite(f[..., 0])
    n = valid.reshape(H // 4, 4, W // 4, 4).sum(axis=(1, 3))
    m = np.nan_to_num(b).sum(axis=(1, 3)) / np.maximum(n, 1)[..., None]
    return np.where((n > 0)[..., None], m, np.nan).astype(np.float32)


# ----------------------------------------------------------------------------- matcher
def p1_geometry(x, y, k, sizey):
    """Window geometry of pass 1 (all in the units MINX uses): reference window [rb, re] at 275 m,
    comparison window [b110, e110] at 1100 m, the offset totarget of the target from the window start,
    and hp = half the patch.  The NCC index (ix, iy) corresponds to an offset of
    (ix + hp, iy + hp) - totarget in 1100 m pixels."""
    p1 = CORR_SIZE_PASS1[k]; hp = p1 // 2
    s275 = p1 * 4
    tx, ty = int(np.floor(x / 4) * 4), int(np.floor(y / 4) * 4)         # REF.target_275
    rb = np.array([tx, ty]) - (s275 // 8) * 4                              # IDL integer division
    re = rb + s275 - 1
    if rb[1] < 0:
        rb[1] = 0; re[1] = s275 - 1
    if re[1] > sizey - 1:
        re[1] = sizey - 1; rb[1] = re[1] - s275 + 1
    wind_ring = abs(DT[k]) * MAX_WIND_MS / 1000.0 / PIX_KM
    par_x = MAX_HGHT_KM / PIX_KM * ((1024.0 - tx) * PIX_KM) / ALT_KM
    par_y = MAX_HGHT_KM / PIX_KM * np.tan(np.radians(VIEW[k]))
    core = []
    for par in (par_x, par_y):
        c = max(int(np.ceil((2 * wind_ring + abs(par)) / 4.0)), 1)
        core.append(c + (c % 2 == 0))
    totarget = np.array([hp + EDGE + (core[0] - 1 if par_x > 0 else 0),
                         hp + EDGE + (core[1] - 1 if par_y > 0 else 0)], float)
    size = np.array([2 * (hp + EDGE) + core[0], 2 * (hp + EDGE) + core[1]])
    b110 = np.floor(np.array([x, y]) / 4.0 - totarget).astype(int)
    b275, e275 = b110 * 4, b110 * 4 + size * 4 - 1
    if b275[1] < 0:
        sh = b275[1]; b275[1] = 0; e275[1] = b275[1] + size[1] * 4 - 1
        b110[1] = 0; totarget[1] += sh / 4.0
    if e275[1] > sizey - 1:
        sh = e275[1] - sizey + 1; e275[1] = sizey - 1; b275[1] = e275[1] - size[1] * 4 + 1
        b110[1] = e275[1] // 4 - size[1] + 1; totarget[1] += sh / 4.0
    e110 = b110 + size - 1
    return dict(rb=rb, re=re, b110=b110, e110=e110, totarget=totarget, size=size, hp=hp, p1=p1)


def _shp(a):
    """shape of a window (costs may hand over (radiance, feature) tuples)."""
    return (a[0] if isinstance(a, tuple) else a).shape


def pass1(cost, x, y, k, sizey):
    """Coarse pass at 1100 m. Returns (save_offset[x,y] in 275 m px, y down), fail code)."""
    g = p1_geometry(x, y, k, sizey)
    rb, re, b110, e110, totarget, size, hp, p1 = g["rb"], g["re"], g["b110"], g["e110"], g["totarget"], g["size"], g["hp"], g["p1"]
    ref = cost.p1_ref(rb, re)
    if _shp(ref)[0] != p1 or _shp(ref)[1] != p1:
        return None, 7
    cmp_ = cost.p1_cmp(k, b110, e110)
    if _shp(cmp_)[0] != size[1] or _shp(cmp_)[1] != size[0]:
        return None, 7
    s = cost.sim1(ref, cmp_)
    if not np.isfinite(s).any():
        return None, 6
    iy, ix = np.unravel_index(np.nanargmax(s), s.shape)
    cost.mc1 = cost.confidence(float(s[iy, ix]), "p1", (iy, ix))
    if s[iy, ix] < cost.thr1:
        return None, 3
    off = np.array([ix + hp, iy + hp], float) - totarget
    return np.fix(off * 4).astype(int), 0


def regress_window(band, red, k, x1, x2, y1, y2):
    """RegressBandAgainstRed: camera window of a 1100 m band on the 275 m red texture."""
    X1 = x1 // 4 * 4; X2 = (x2 + 1) // 4 * 4 - 1; X2 += 4 if X2 < x2 else 0
    Y1 = y1 // 4 * 4; Y2 = (y2 + 1) // 4 * 4 - 1; Y2 += 4 if Y2 < y2 else 0
    r275 = red.hi[k][Y1:Y2 + 1, X1:X2 + 1]
    lo = band.lo[k][Y1 // 4:Y2 // 4 + 1, X1 // 4:X2 // 4 + 1]
    r110 = to1100(r275)
    ok = (lo > 0) & np.isfinite(r110) & (r110 > 0)
    ratio = np.where(ok, lo / np.where(r110 > 0, r110, 1), 0.0).astype(np.float32)
    pseudo = expand_cubic(ratio, 4) * r275
    return pseudo[y1 - Y1:y2 - Y1 + 1, x1 - X1:x2 - X1 + 1]


def pass2(cost, k, x, y, save):
    """Fine pass at 275 m around the pass-1 offset. Returns ((cross, along) px, corr, fail code)."""
    p2 = CORR_SIZE_PASS2[k]
    H, W = cost.sizey, cost.sizex
    rb = np.array([int(x - p2 // 2), int(y - p2 // 2)])
    ref = cost.p2_ref(max(rb[0], 0), max(rb[1], 0), min(rb[0] + p2, W), min(rb[1] + p2, H))
    if _shp(ref)[0] != p2 or _shp(ref)[1] != p2:
        return None, np.nan, 7
    n = 2 * p2 + 1
    tgt = np.round(np.array([x, y]) + save).astype(int)
    c0 = tgt - p2
    x1, y1, x2, y2 = max(c0[0], 0), max(c0[1], 0), min(c0[0] + n - 1, W - 1), min(c0[1] + n - 1, H - 1)
    if (x2 - x1 + 1, y2 - y1 + 1) != (n, n):
        return None, np.nan, 7
    cmp_ = cost.p2_cmp(k, x1, y1, n)
    s = cost.sim2(ref, cmp_)
    if not np.isfinite(s).any():
        return None, np.nan, 6
    npos = p2 + 1
    c1 = npos // 2 - HALF_PASS2 - 1
    blk = s[c1:c1 + 2 * HALF_PASS2 + 3, c1:c1 + 2 * HALF_PASS2 + 3]
    if not np.isfinite(blk).all():
        return None, np.nan, 6
    fine = expand_cubic(blk, FINE)
    fy, fx = np.unravel_index(np.nanargmax(fine), fine.shape)
    nf = fine.shape[0]
    if fx <= 0 or fx >= nf - 1 or fy <= 0 or fy >= nf - 1:
        return None, np.nan, 4
    mc = cost.confidence(float(fine[fy, fx]), "p2", (fy, fx, c1))    # the cost may report another confidence (e.g. NCC at its peak)
    if mc < cost.thr2:
        return None, mc, 5
    off = (np.array([fx, fy]) + 0.5) / FINE - 0.5 + c1 + p2 // 2 - p2    # fine index = patch top-left; centre = +hp
    d = off + save
    return (float(d[0]), float(-d[1])), mc, 0


def match_point(cost, k, x, y):
    r1 = pass1(cost, x, y, k, cost.sizey)
    if r1[0] is None:
        return None, np.nan, r1[1], None
    save = r1[0]
    d, mc, code = pass2(cost, k, x, y, save)
    return d, mc, code, [int(save[0]), int(save[1])]


# ----------------------------------------------------------------------------- geometry
class Nominal:
    def __init__(self):
        self.z = np.zeros((9, 2)); self.z[:, 1] = VIEW

    def at(self, i, blk, x, y, terr):
        return self.z


def _bilin(A, u, v):
    """Bilinear sample of a lo-res stack at fractional cell coordinates (NaN-aware)."""
    H, W = A.shape
    u = min(max(u, 0.0), H - 1.0); v = min(max(v, 0.0), W - 1.0)
    i0, j0 = int(np.floor(u)), int(np.floor(v)); i1, j1 = min(i0 + 1, H - 1), min(j0 + 1, W - 1)
    wu, wv = u - i0, v - j0
    acc = 0.0; wsum = 0.0
    for (a, b, w) in ((i0, j0, (1 - wu) * (1 - wv)), (i1, j0, wu * (1 - wv)), (i0, j1, (1 - wu) * wv), (i1, j1, wu * wv)):
        if np.isfinite(A[a, b]):
            acc += w * A[a, b]; wsum += w
    return acc / wsum if wsum > 0.35 else np.nan


def adjust_zenith_terrain(zen_deg, terr_m, radius):
    """MINX AdjustCamZenithForTerrain: view angle at the ellipsoid -> at the terrain surface."""
    R = radius; CD = R + ALT_KM * 1000.0; CA = R + terr_m
    zen = np.radians(zen_deg)
    angBCD = zen - np.arcsin(R / CD * np.sin(np.pi - zen))
    AD = np.sqrt(CA ** 2 + CD ** 2 - 2 * CA * CD * np.cos(angBCD))
    angCAD = np.arccos(np.clip((AD ** 2 + CA ** 2 - CD ** 2) / (2 * AD * CA), -1, 1))
    return np.degrees(np.pi - angCAD)


def swath_angle(an_hi):
    """MINX GetSomToSwathDirec for the An camera: slope of the first / last valid sample per line,
    i.e. the angle of the swath ground track relative to the SOM (image) line axis, clockwise
    positive (the track's northward direction leans east when positive)."""
    lines, first, last = [], [], []
    for i in range(an_hi.shape[0]):
        idx = np.flatnonzero(an_hi[i] > 0)
        if idx.size:
            if idx[0] > 0:
                lines.append(i); first.append(idx[0])
            if idx[-1] > 0:
                last.append(idx[-1])
    lines = np.array(lines, float); first = np.array(first, float); last = np.array(last[:len(lines)], float)
    ang = []
    for y in (first, last):
        if y.min() != y.max():
            b = np.polyfit(lines, y, 1)[0]
            ang.append(-np.degrees(np.arctan(b)))
    return float(np.mean(ang)) if ang else 0.0


_GP_CACHE = {}


def same_block_geometry_rows(res):
    ok = np.isfinite(res[:, 1]) & (res[:, 1] != 0)
    blk0 = res[:, 3].astype(int)
    return ok & (blk0 == blk0[0])


def grid_orientation(orbit, blk):
    """Affine lon/lat per 275 m sample and line from the block's AGP grid, for degenerate plume-point fits."""
    import re
    from pyhdf.SD import SD, SDC
    path = int(re.search(r"_P(\d{3})_", l1b2(orbit, "AN").name).group(1))
    sd = SD(str(NINECAM / "agp" / f"MISR_AM1_AGP_P{path:03d}_F01_24.hdf"), SDC.READ)
    try:
        fields = []
        for name in ("GeoLongitude", "GeoLatitude"):
            s = sd.select(name); shp = s.info()[2]
            a = np.asarray(s.get(start=(blk - 1, 0, 0), count=(1, shp[1], shp[2])))[0].astype(float)
            a[a < -900] = np.nan
            fields.append(a)
    finally:
        sd.end()
    r, c = np.mgrid[0:fields[0].shape[0], 0:fields[0].shape[1]]
    ok = np.isfinite(fields[0]) & np.isfinite(fields[1])
    design = np.stack([(c[ok] + 0.5) * 4, (r[ok] + 0.5) * 4, np.ones(ok.sum())], 1)
    lon, *_ = np.linalg.lstsq(design, fields[0][ok], rcond=None)
    lat, *_ = np.linalg.lstsq(design, fields[1][ok], rcond=None)
    return lon[0], lon[1], lat[0], lat[1], float(np.mean(fields[1][ok]))


class GP:
    """Per-point camera zenith components from GP_GMP, as MINX GetGeomData -> AdjustCamZenithForTerrain ->
    ComputeZenithComponents, in MINX's swath frame (the ground-track direction = SOM line axis turned
    by the swath-edge angle), expressed as minxpy expects (cross = right of the track, along = up-track).
    The orientation of the (sample, line) grid in geographic terms comes from an affine fit to the
    official points' lon/lat, or the block's AGP grid when those points are collinear."""

    def __init__(self, orbit, b0, b1, shifts, res, R, theta=0.0, blk=None):
        swath_angle_kw = {"theta": theta}
        key = (orbit, b0, b1, tuple(int(v) for v in shifts))
        if key not in _GP_CACHE:                       # the per-block zenith / azimuth grids, read once per block
            from pyhdf.SD import SD, SDC
            sd = SD(str(gp_file(orbit)), SDC.READ)
            nb = b1 - b0 + 1
            xc = (shifts - shifts.min()) // 64
            zen, azi = [], []
            for cam in CAMS:
                Z = np.full((nb * 8, 32 + int(xc.max())), np.nan); A = np.full_like(Z, np.nan)
                z = np.asarray(sd.select(cam.title() + "Zenith")[:][b0 - 1:b1], float)
                a = np.asarray(sd.select(cam.title() + "Azimuth")[:][b0 - 1:b1], float)
                z[z < -100] = np.nan; a[a < -100] = np.nan
                for i in range(nb):
                    Z[i * 8:(i + 1) * 8, xc[i]:xc[i] + 32] = z[i]
                    A[i * 8:(i + 1) * 8, xc[i]:xc[i] + 32] = a[i]
                zen.append(Z); azi.append(A)
            sd.end()
            _GP_CACHE.clear(); _GP_CACHE[key] = (zen, azi)
        self.zen, self.azi = _GP_CACHE[key]
        # image-frame orientation: lon/lat per sample and line from the official points
        use = same_block_geometry_rows(res)
        S, L = res[use, 4], res[use, 5]
        Amat = np.stack([np.ones(use.sum()), S, L], 1)
        (a0, a1, a2), *_ = np.linalg.lstsq(Amat, res[use, 1], rcond=None)
        (b0_, b1, b2), *_ = np.linalg.lstsq(Amat, res[use, 2], rcond=None)
        lat0 = float(np.mean(res[use, 2]))
        p2, p4 = np.radians(2 * lat0), np.radians(4 * lat0)
        m_lat = 111132.954 - 559.822 * np.cos(p2) + 1.175 * np.cos(p4)          # m per degree
        m_lon = 111412.84 * np.cos(np.radians(lat0)) - 93.5 * np.cos(3 * np.radians(lat0))
        vs = np.array([a1 * m_lon, b1 * m_lat]); vl = np.array([a2 * m_lon, b2 * m_lat])   # (E, N) metres per sample / per line
        if blk is not None and (np.linalg.matrix_rank(Amat) < 3 or not np.isfinite([vs, vl]).all() or min(np.linalg.norm(vs), np.linalg.norm(vl)) == 0):
            a1, a2, b1, b2, lat0 = grid_orientation(orbit, blk)
            p2, p4 = np.radians(2 * lat0), np.radians(4 * lat0)
            m_lat = 111132.954 - 559.822 * np.cos(p2) + 1.175 * np.cos(p4)
            m_lon = 111412.84 * np.cos(np.radians(lat0)) - 93.5 * np.cos(3 * np.radians(lat0))
            vs = np.array([a1 * m_lon, b1 * m_lat]); vl = np.array([a2 * m_lon, b2 * m_lat])
        # components of a unit look vector along the (unit) sample and line axes: u = alpha*e_s + beta*e_l
        self.M = np.linalg.inv(np.stack([vs / np.linalg.norm(vs), vl / np.linalg.norm(vl)], 1))
        self.R = R
        self.vs, self.vl = vs, vl
        self.theta = np.radians(swath_angle_kw.get("theta", 0.0))     # swath-track angle, clockwise
        self.theta_deg = np.degrees(self.theta)

    def rotate(self, d):
        """Disparity (cross, along) vectors in image axes -> swath-frame (cross, along)."""
        c, s_ = np.cos(self.theta), np.sin(self.theta)
        return np.stack([d[..., 0] * c - d[..., 1] * s_, d[..., 0] * s_ + d[..., 1] * c], -1)

    def at(self, i, blk, x, y, terr):
        out = np.full((9, 2), np.nan)
        for k in range(9):
            u = (y + 0.5) / 64.0 - 0.5
            z = _bilin(self.zen[k], u, (x + 0.5) / 64.0 - 0.5)
            a = _bilin(self.azi[k], u, (x + 0.5) / 64.0 - 0.5)
            if not (np.isfinite(z) and np.isfinite(a)):
                continue
            z = adjust_zenith_terrain(z, terr, self.R)
            A = np.radians(a - 180.0)                       # MINX reversal: look direction (instrument -> ground)
            alpha, beta = self.M @ np.array([np.sin(A), np.cos(A)])   # along +sample, +line
            along_img, cross_img = -beta, alpha            # image frame: cross = +col, along = up = -row
            c, s_ = np.cos(self.theta), np.sin(self.theta)
            out[k] = (z * (cross_img * c - along_img * s_), z * (cross_img * s_ + along_img * c))
        return out


def forward_disparity(geom, h_msl, w_cross, w_along):
    """MINX's forward model (inverse of minxpy.height_wind_samples): the disparity (cross, along) in px
    that a feature at ellipsoid height h_msl carried by the wind (m/s, MINX signs) produces in each
    camera relative to An.  geometry as handed to retrieve_point (swath frame)."""
    z = np.deg2rad(geom.zenith_deg)                      # (9, 2)
    r, pix = geom.radius_m, geom.pixel_size_m
    t, tref = geom.terrain_m, geom.terrain_m[geom.reference_index]
    rf = r + h_msl
    phi = z - np.arcsin(np.sin(np.pi - z) * (r + t[:, None]) / rf)
    phi_ref = z[geom.reference_index] - np.arcsin(np.sin(np.pi - z[geom.reference_index]) * (r + tref) / rf)
    rr = r + (t + tref) / 2.0
    W = np.stack([np.full(9, w_cross), np.full(9, w_along)], 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = ((W * geom.time_offset_s[:, None]) / rf - (phi_ref - phi)) * rr[:, None] / pix
    d[geom.reference_index] = 0.0
    return d


def direction_deg(direc):
    ds = direc[1][3] - direc[0][3]; dl = direc[1][4] - direc[0][4]
    return float(np.degrees(np.arctan2(ds, -dl)) % 360)


# ----------------------------------------------------------------------------- driver
_BAND_CACHE = {}


def load_case(case, band, bpad=1, ref=None, cache=True):
    off_f = ref or json.load(open(ROOT / "results" / case / "compare_SPWB.json"))["official"]
    _h, poly, direc, res = parse_plume_file(str(off_f))
    import re
    orbit = re.search(r"O(\d{6})-", Path(off_f).name).group(1)
    blk = int(res[0, 3]) if len(res) else int(re.search(r"-B0*(\d+)", Path(off_f).name).group(1))
    b0, b1 = max(1, blk - bpad), min(180, blk + bpad)
    shifts = block_shifts(l1b2(orbit, "AN"), b0, b1)
    key = (orbit, blk, band, bpad)
    if not cache:
        B = Band(orbit, band, b0, b1, shifts)
        R = Band(orbit, "Red", b0, b1, shifts) if band != "Red" else B
    elif key in _BAND_CACHE:                        # one block at a time: the 3-block stacks are ~250 MB per band
        B, R, shifts = _BAND_CACHE[key]
    else:
        B = Band(orbit, band, b0, b1, shifts)
        R = Band(orbit, "Red", b0, b1, shifts) if band != "Red" else B
        _BAND_CACHE.clear(); _BAND_CACHE[key] = (B, R, shifts)
    xoff = shifts - shifts.min()
    return dict(orbit=orbit, blk=blk, b0=b0, xoff=xoff, shifts=shifts, poly=poly, direc=direc, res=res, band=B, red=R,
                off_f=off_f)


def run(case, band="Blue", cams="ABC", geom="nominal", n_pts=None, diag=0, tag="", ref=None, nowind=False, swath=True, cost=None, sweep=None, stem=None):
    """cost: a Cost instance or the name of a registered cost ('ncc', 'loghp', 'grad', 'census')."""
    t0 = time.time()
    C = load_case(case, band, ref=ref)
    res, B, R = C["res"], C["band"], C["red"]
    cost = cost if isinstance(cost, Cost) else make_cost(cost or "ncc")
    cost.prepare(B, R)
    sweep = [float(v) if ":" not in v else tuple(float(t) for t in v.split(":")) for v in sweep.split(",")] if isinstance(sweep, str) else sweep
    if sweep:                                   # keep every camera that found a peak; thresholds applied later
        cost.thr1 = cost.thr2 = -2.0
    tag = (tag + "_" if tag else "") + cost.name
    if not len(res):
        return summarize(case, band, cams, geom, tag, [], res, None, t0, stem)
    G = Nominal()
    idx = np.arange(len(res))
    if n_pts and len(idx) > n_pts:
        idx = np.linspace(0, len(idx) - 1, n_pts).round().astype(int)
    lat = float(np.mean([p[1] for p in C["poly"]]))
    Rgeo = float(geocentric_radius(lat))
    blk = C["blk"]
    ddeg = direction_deg(C["direc"]) if (len(C["direc"]) and not nowind) else None
    if geom == "gp":
        theta = swath_angle(R.hi[4]) if swath else 0.0
        G = GP(C["orbit"], C["b0"], C["b0"] + len(C["shifts"]) - 1, C["shifts"], res, Rgeo, theta, blk=blk)
        zs = G.at(0, blk, int(res[0, 4]) + int(C["xoff"][blk - C["b0"]]), 512 * (blk - C["b0"]) + int(res[0, 5]), float(res[0, 8]))
        if ddeg is not None:                           # direction line drawn in image axes -> swath frame
            dvec = G.rotate(np.array([[np.sin(np.radians(ddeg)), np.cos(np.radians(ddeg))]]))[0]
            ddeg = float(np.degrees(np.arctan2(dvec[0], dvec[1])) % 360)
        print(f"GP zenith (cross, along) at first point: {np.round(zs, 2).tolist()} | swath-track angle {G.theta_deg:.2f} deg | "
              f"sample/line dirs (E,N m): {np.round(G.vs, 1).tolist()} {np.round(G.vl, 1).tolist()}", flush=True)
    use = CAM_SETS[cams]
    global use_cams
    use_cams = list(use)
    z9 = np.zeros((9, 2)); z9[:, 1] = VIEW
    out = []
    n_edge = 0
    for i in idx:
        b = int(res[i, 3]); x = int(res[i, 4]) + int(C["xoff"][b - C["b0"]]); y = 512 * (b - C["b0"]) + int(res[i, 5])
        terr = float(res[i, 8])
        d = np.full((9, 2), np.nan); c = np.full(9, np.nan); codes = {}; sv = {}; mc1 = np.full(9, np.nan)
        for k in use:
            dd, mc, code, save = match_point(cost, k, x, y)
            codes[k] = code
            mc1[k] = getattr(cost, "mc1", np.nan)
            if dd is not None:
                d[k] = G.rotate(np.array(dd)) if geom == "gp" else dd; c[k] = mc
            sv[k] = save
        try:
            zg = G.at(i, b, x, y, terr)
            geom_o = CameraGeometry(zg, np.full(9, terr), DT.copy(), Rgeo, 4, 275.0)
            r = retrieve_point(d, c, geom_o, ddeg, RetrievalConfig(min_correlation=max(cost.thr2, 0.01)))   # backend threshold = matcher threshold
        except Exception:
            n_edge += 1                                    # a point at the block's outer ring: geometry undefined, skipped (not the whole plume)
            continue
        # what MINX's own solution says each camera should have measured
        has_w = res[i, 10] > -1000; has_h = has_w or res[i, 9] > -1000
        dexp = (forward_disparity(geom_o, res[i, 10] if has_w else res[i, 9], res[i, 12] if has_w else 0.0, res[i, 13] if has_w else 0.0)[use]
                if has_h else np.full((len(use), 2), np.nan))
        out.append(dict(i=int(i), x=x, y=y, samp=float(res[i, 4]), line=float(res[i, 5]), terr=terr,
                        h=None if r.height_agl_m is None or not np.isfinite(r.height_agl_m) else float(r.height_agl_m),
                        h0=float(r.zero_wind_height_agl_m) if np.isfinite(r.zero_wind_height_agl_m) else None,
                        q=int(r.quality_flag), q0=int(r.zero_wind_quality_flag), n_cam=int(np.isfinite(c).sum()),
                        wc=float(r.wind_cross_ms) if np.isfinite(r.wind_cross_ms) else None,
                        wa=float(r.wind_along_ms) if np.isfinite(r.wind_along_ms) else None,
                        off=float(res[i, 9]), wnd=float(res[i, 10]), o_across=float(res[i, 12]), o_along=float(res[i, 13]),
                        disp=d[use].round(3).tolist(), dexp=np.round(dexp, 3).tolist(), corr=c[use].tolist(), codes=codes, save1=sv,
                        mc1=mc1[use].tolist(), zg=np.round(zg, 3).tolist(), ddeg=ddeg,
                        per_cam=r.per_camera_height_m[use].round(0).tolist()))
        if diag and len(out) <= diag:
            print(f"pt {i}: ({x},{y}) official NoWnd {res[i, 9]:.0f} W/Wnd {res[i, 10]:.0f} | " +
                  " ".join(f"{CAMS[k]}:{FAIL[codes[k]]}" for k in use))
            for k in use:
                print(f"    {CAMS[k]} pass1 {sv[k]} disp {None if not np.isfinite(d[k]).all() else d[k].round(2)} corr {c[k]:.3f} hcam {r.per_camera_height_m[k]:.0f}")
            print(f"    -> h0 {out[-1]['h0']} h {out[-1]['h']} q {int(r.quality_flag)} wind ({out[-1]['wc']}, {out[-1]['wa']}) official ({res[i, 12]}, {res[i, 13]})")
    if out:
        out[0]["_sweep"] = sweep or []
        out[0]["_Rgeo"] = Rgeo
    if n_edge:
        print(f"    {n_edge} point(s) skipped: geometry undefined at the block edge", flush=True)
    return summarize(case, band, cams, geom, tag, out, res, ddeg, t0, stem)


def find_best_value(vals, ccs, a=150.0, b=0.15):
    """MINX_stereo_height.pro FindBestValue for heights (Type 1/2): the largest cluster of sorted
    per-camera values whose spread passes the (std-dependent) acceptance width, correlation**2
    weighted mean; 2-camera values must agree within half the width.  Returns (value, member idx)."""
    vals = np.asarray(vals, float); ccs = np.asarray(ccs, float); n = len(vals)
    if n < 2:
        return np.nan, []
    if n == 2:
        ok = abs(vals[0] - vals[1]) <= (a + b * np.mean(np.abs(vals))) * 0.5
        return (float(np.mean(vals)) if ok else np.nan), ([0, 1] if ok else [])
    o = np.argsort(vals); v = vals[o]; c = ccs[o]
    levels = []
    for delta in range(1, n - 1):                                   # runs of delta + 2 cameras
        w = (delta + 2) ** 2
        levels.append(min((((v[i + delta + 1] - v[i]) / w, i, i + delta + 1) for i in range(0, n - delta - 1)), key=lambda e: e[0]))
    good = None
    for _, lo, hi in sorted(levels, key=lambda e: e[0]):
        rng = v[hi] - v[lo]; sd = v[lo:hi + 1].std(ddof=1)
        accept = (a + b * np.mean(np.abs(v[lo:hi + 1]))) * (np.sqrt(max(sd, 0.05) / max(rng, 0.2)) + 0.35)
        if rng <= accept:
            good = (lo, hi); break
    if good is None:
        if abs(v[-1] - v[0]) > (a + b * np.mean(np.abs(v))) * 0.5:
            return np.nan, []
        good = (0, n - 1)
    lo, hi = good
    w = c[lo:hi + 1] ** 2
    return float((v[lo:hi + 1] * w).sum() / w.sum()), list(o[lo:hi + 1])


def valid_col(a):
    """Official MINX result columns that hold a value."""
    return (a != -9999) & (a > -90)


def sweep_row(out, t1, t2, m0=None, m1=None, cams=None, Rgeo=None):
    """Evaluate the pipeline at matcher thresholds (t1 = pass 1, t2 = pass 2) on a run made with the
    thresholds off: matcher-only statistics and the end-to-end heights above terrain."""
    cams = cams or use_cams
    Rgeo = Rgeo or out[0].get("_Rgeo", 6.378e6)
    if m0 is None:
        m0 = valid_col(np.array([o["off"] for o in out]) - np.array([o["terr"] for o in out]))
    if m1 is None:
        m1 = valid_col(np.array([o["wnd"] for o in out]) - np.array([o["terr"] for o in out]))
    okm, okp, errs, hs0, hs1 = 0, 0, [], [], []
    for o in out:
        dd = np.full((9, 2), np.nan); cc = np.full(9, np.nan)
        for j, k in enumerate(cams):
            if o["codes"][k] == 0 and o["mc1"][j] >= t1 and o["corr"][j] >= t2:
                dd[k] = o["disp"][j]; cc[k] = o["corr"][j]
        geo = CameraGeometry(np.array(o["zg"], float), np.full(9, o["terr"]), DT.copy(), Rgeo, 4, 275.0)
        rr = retrieve_point(dd, cc, geo, o["ddeg"], RetrievalConfig(min_correlation=max(min(t1, t2), 0.01)))
        h = rr.height_agl_m; h0 = rr.zero_wind_height_agl_m
        if h is not None and np.isfinite(h) and o["wnd"] > -1000:
            hs1.append(h - (o["wnd"] - o["terr"]))
        if h0 is not None and np.isfinite(h0) and o["off"] > -1000:
            hs0.append(h0 - (o["off"] - o["terr"]))
        for j, k in enumerate(cams):
            e = np.array(o["dexp"][j], float)
            if not np.isfinite(e).all():
                continue
            okp += 1
            if np.isfinite(dd[k]).all():
                okm += 1; errs.append(np.hypot(*(dd[k] - e)))
    errs = np.array(errs); hs0 = np.array(hs0); hs1 = np.array(hs1)
    g = lambda a, f: (f(a) if a.size else None)
    return dict(thr1=t1, thr2=t2, pass_rate=okm / okp if okp else None, within_px=g(errs, lambda a: float((a <= 1).mean())),
                within2_px=g(errs, lambda a: float((a <= 2).mean())), med_err_px=g(errs, np.median),
                wnd_cov=g(hs1, lambda a: float(a.size / max(m1.sum(), 1))), wnd_bias=g(hs1, np.mean),
                wnd_mae=g(hs1, lambda a: float(np.median(np.abs(a)))), wnd_w250=g(hs1, lambda a: float((np.abs(a) <= 250).mean())),
                nownd_cov=g(hs0, lambda a: float(a.size / max(m0.sum(), 1))), nownd_bias=g(hs0, np.mean), nownd_mae=g(hs0, lambda a: float(np.median(np.abs(a)))),
                nownd_w250=g(hs0, lambda a: float((np.abs(a) <= 250).mean())))


def summarize(case, band, cams, geom, tag, out, res, ddeg, t0, stem=None):
    """Against the official file.  Its NoWnd / W/Wnd columns are heights above SEA LEVEL (the
    header's 'Median ht (m > fire)' is NoWnd minus the fire elevation); the replica's are above
    terrain, so the official terrain column is removed before comparing."""
    def v(a):
        return (a != -9999) & (a > -90)
    terr = np.array([o["terr"] for o in out])
    o_off = np.array([o["off"] for o in out]) - terr; o_wnd = np.array([o["wnd"] for o in out]) - terr
    h = np.array([np.nan if o["h"] is None else o["h"] for o in out], float)
    h0 = np.array([np.nan if o["h0"] is None else o["h0"] for o in out], float)
    # the same per-camera heights (MSL) through MINX's own consensus rule
    h0f = np.full(len(out), np.nan)
    for j, o in enumerate(out):
        pc = np.array(o["per_cam"], float); cc = np.array(o["corr"], float)
        ok = np.isfinite(pc) & (pc != 0)
        if ok.sum() >= 2:
            best, _ = find_best_value(pc[ok], cc[ok])
            h0f[j] = best - o["terr"]
        o["h0_fbv"] = None if not np.isfinite(h0f[j]) else float(h0f[j])
    m1 = v(o_wnd); m0 = v(o_off)
    dw = np.where(m1, h - o_wnd, np.nan); d0 = np.where(m0, h0 - o_off, np.nan); df = np.where(m0, h0f - o_off, np.nan)
    codes = {}
    for o in out:
        for k, cd in o["codes"].items():
            codes[k] = codes.get(k, [0, 0]); codes[k][0 if cd == 0 else 1] += 1
    fc = {}
    for o in out:
        if o["q"] != 0:
            fc[int(o["q"])] = fc.get(int(o["q"]), 0) + 1

    def st(d, m):
        d = d[np.isfinite(d)]
        if d.size == 0:
            return dict(cov=0.0, n=0, bias=None, mad=None, mae=None, rmse=None, within250=None)
        return dict(cov=float(d.size / max(m.sum(), 1)), n=int(d.size), bias=float(d.mean()), mad=float(np.median(np.abs(d - d.mean()))),
                    mae=float(np.median(np.abs(d))), rmse=float(np.sqrt((d ** 2).mean())), within250=float((np.abs(d) <= 250).mean()))
    W, Z, F = st(dw, m1), st(d0, m0), st(df, m0)
    # matcher-only statistics (before any consensus): measured vs MINX-implied displacement per camera
    sweep, Rgeo_sweep = (out[0].get("_sweep", []), out[0].get("_Rgeo", 6.378e6)) if out else ([], 6.378e6)
    E, E1, E2, E3 = [], [], [], []
    n_pairs = n_pass = 0
    per_cam = {}
    for o in out:
        for j, k in enumerate(use_cams):
            e = np.array(o["dexp"][j], float); m = np.array(o["disp"][j], float)
            if not np.isfinite(e).all():
                continue
            n_pairs += 1
            pc = per_cam.setdefault(CAMS[k], [0, 0, 0.0, []])
            pc[1] += 1
            if np.isfinite(m).all() and o["codes"][k] == 0:
                n_pass += 1; pc[0] += 1
                err = np.hypot(*(m - e)); E.append(err); E1.append(abs(m[1] - e[1])); E2.append(e[1]); E3.append(m[1] - e[1])
                pc[2] += err; pc[3].append(err)
    E, E1, E3 = np.array(E), np.array(E1), np.array(E3)
    M = dict(pairs=n_pairs, pass_rate=(n_pass / n_pairs if n_pairs else None), n=n_pass,
             within_px=float((E <= 1.0).mean()) if E.size else None, within2_px=float((E <= 2.0).mean()) if E.size else None,
             med_err_px=float(np.median(E)) if E.size else None, med_along_err_px=float(np.median(E1)) if E1.size else None,
             bias_along_px=float(E3.mean()) if E3.size else None,
             per_cam={k: dict(pass_rate=v[0] / v[1] if v[1] else None, within_px=float((np.array(v[3]) <= 1.0).mean()) if v[3] else None,
                              med_err_px=float(np.median(v[3])) if v[3] else None) for k, v in per_cam.items()})
    SW = [sweep_row(out, *(thr if isinstance(thr, tuple) else (thr, thr)), m0=m0, m1=m1, cams=use_cams, Rgeo=Rgeo_sweep) for thr in (sweep or [])]
    s = dict(n=len(out), dir_deg=None if ddeg is None else round(ddeg, 1), wnd=W, nowind=Z, nowind_fbv=F, matcher=M, sweep=SW, flags=fc,
             cam_fail={CAMS[int(k)]: v2 for k, v2 in codes.items()}, cams_per_pt=float(np.median([o["n_cam"] for o in out])) if out else 0.0)
    def line(name, q):
        g = lambda a: "  None" if a is None else f"{a:6.0f}"
        return (f"{name} cov {100*q['cov']:3.0f}% ({q['n']}/{len(out)}) bias {g(q['bias'])} MAD {g(q['mad'])} MAE {g(q['mae'])} "
                f"rmse {g(q['rmse'])} <=250m {100*(q['within250'] or 0):3.0f}%")
    print(f"[MINX replica {band} {cams} {geom}] {case} (official columns converted to above-terrain): dir {s['dir_deg']} | "
          + " | ".join(line(n, q) for n, q in (("W/Wnd", W), ("NoWnd", Z), ("NoWnd-FindBestValue", F)))
          + f" | cams/pt {s['cams_per_pt']:.1f} | matcher: pass {100 * (M['pass_rate'] or 0):.0f}% of {M['pairs']}, <=1px {100 * (M['within_px'] or 0):.0f}%, "
            f"med err {M['med_err_px'] if M['med_err_px'] is None else round(M['med_err_px'], 2)}px ({time.time()-t0:.0f}s)", flush=True)
    print(f"    per-camera fail: {s['cam_fail']}", flush=True)
    for sw in SW:
        print(f"    thr {sw['thr1']:.2f}/{sw['thr2']:.2f}: pass {100 * (sw['pass_rate'] or 0):3.0f}% <=1px {100 * (sw['within_px'] or 0):3.0f}% med {sw['med_err_px'] or 0:.2f}px | "
              f"W/Wnd cov {100 * (sw['wnd_cov'] or 0):3.0f}% bias {sw['wnd_bias'] or 0:+5.0f} MAE {sw['wnd_mae'] or 0:4.0f} <=250 {100 * (sw['wnd_w250'] or 0):3.0f}% | "
              f"NoWnd cov {100 * (sw['nownd_cov'] or 0):3.0f}% bias {sw['nownd_bias'] or 0:+5.0f} MAE {sw['nownd_mae'] or 0:4.0f} <=250 {100 * (sw['nownd_w250'] or 0):3.0f}%", flush=True)
    name = f"replica_{tag + '_' if tag else ''}{band}_{cams}_{geom}_{stem or case}.json"      # stem: one file per plume when several share a block
    (ROOT / "results_costvol").mkdir(parents=True, exist_ok=True)
    json.dump(dict(case=case, band=band, cams=cams, geom=geom, summary=s, pts=out), open(ROOT / "results_costvol" / name, "w"), default=float)
    return out, s


if __name__ == "__main__":
    case = sys.argv[1]
    band = sys.argv[sys.argv.index("--band") + 1] if "--band" in sys.argv else "Blue"
    cams = sys.argv[sys.argv.index("--cams") + 1] if "--cams" in sys.argv else "ABC"
    geom = sys.argv[sys.argv.index("--geom") + 1] if "--geom" in sys.argv else "nominal"
    n_pts = int(sys.argv[sys.argv.index("--pts") + 1]) if "--pts" in sys.argv else None
    diag = int(sys.argv[sys.argv.index("--diag") + 1]) if "--diag" in sys.argv else 0
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
    ref = sys.argv[sys.argv.index("--ref") + 1] if "--ref" in sys.argv else None
    cost = make_cost(sys.argv[sys.argv.index("--cost") + 1] if "--cost" in sys.argv else "ncc",
                     float(sys.argv[sys.argv.index("--thr1") + 1]) if "--thr1" in sys.argv else None,
                     float(sys.argv[sys.argv.index("--thr2") + 1]) if "--thr2" in sys.argv else None)
    run(case, band, cams, geom, n_pts, diag, tag, ref, "--nowind" in sys.argv, "--no-swath" not in sys.argv, cost,
        sys.argv[sys.argv.index("--sweep") + 1] if "--sweep" in sys.argv else None)
