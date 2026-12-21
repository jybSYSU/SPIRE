#!/usr/bin/env python3
"""Smoke-plume height chain v1 (route C): L1B2 + a bounding box -> plume heights, no digitising.

What a human still supplies: ONE bounding box around the plume (MINX Samp/Line coordinates of the block,
275 m).  Finding that box automatically is the open stage (task: detection); the diagnostics are
det_eval.py (U-Net), det_proxy.py (brightness proxy), det_stereo.py (stereo scan), det_sam.py (SAM points).

Stages, all from the L1B2 / AGP files of the orbit (official plume files are only read for evaluation):
  1. outline  SAM (ViT-B), box prompt = the box + 10 %, on the An true-colour 275 m image; mask max-pooled
              to 1.1 km, contour -> polygon in 275 m block coordinates.
  2. wind     direction line from the first polygon vertex along ERA5's boundary-layer-mean transport azimuth
              (--direction era5: pilot CSV where available, otherwise the official digitised line, flagged),
              or the official digitised line (--direction official), or none (zero-wind heights only).
  3. heights  the validated MINX replica (minxrep.py): MINX's 1.1 km grid points inside the polygon,
              two-stage A/B/C blue-band matching, GP geometry, minxpy backend; geolocation from the AGP.
  4. output   MINX-format file, CSV, PNG map, JSON; with --case also a comparison with the official record
              (polygon IoU, azimuths, nearest-neighbour heights, plume medians).
  --scan      additionally: block-wide coarse elevation map (zero-wind heights every 16 px = 4.4 km, 13 s),
              i.e. every elevated feature of the block, labelled or not; PNG + CSV + npy.

usage:
  python autochain.py --orbit 053750 --block 87 --box 820,220,1400,460 [--direction era5|official|none] [--scan]
  python autochain.py --case O053750-B087 [--direction era5]        (box = official polygon's bbox, evaluated)
  python autochain.py --all --direction era5 --tag auto_era5          (batch table)
  python autochain.py --orbit 053750 --block 87 --scan --box 0,0,0,0  (elevation map only)
"""
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402
PROJ = PATHS.PROJECT
sys.path.insert(0, str(PROJ / "scripts"))
import minxrep  # noqa: E402,F401  (also puts minxpy on sys.path)
import overlay_official_polygon as O  # noqa: E402

ROOT = PATHS.CHAIN_HOME
NAS = PATHS.L1B2
OUT = ROOT / "results_auto"
PILOT = PROJ / "results/review_20261124/outputs/direction_pilot_plumes.csv"
SAM_CKPT = str(PATHS.MODELS / "sam_vit_b_01ec64.pth")
UNET_CKPT = PROJ / "results/train_all_v1_stable/unet_9ch_best.pt"
NROW, NCOL, BAND = 128, 512, 4
M_LAT, M_LON = 111132.954, 111412.84      # metres per degree, as minxrep.GP
_MODELS = {}
SAM_CLIP = True                                   # chain v1: keep only the SAM mask inside the prompt box (26 cases: +72 -> +57 m)


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def path_of(orbit):
    return int(re.search(r"_P(\d{3})_", minxrep.l1b2(orbit, "AN").name).group(1))


# ----------------------------------------------------------------------------- geolocation
def agp_block(orbit, blk, sds):
    from pyhdf.SD import SD, SDC
    sd = SD(str(NAS / "agp" / f"MISR_AM1_AGP_P{path_of(orbit):03d}_F01_24.hdf"), SDC.READ)
    try:
        s = sd.select(sds); shp = s.info()[2]
        a = np.asarray(s.get(start=(blk - 1, 0, 0), count=(1, shp[1], shp[2])))[0].astype(float)
    finally:
        sd.end()
    a[a < -900] = np.nan
    return a


def bilin(A, r, c):
    """Sample a (128, 512) 1.1 km field at fractional 1.1 km coordinates r, c (nan-aware)."""
    r = np.clip(r, 0, A.shape[0] - 1.001); c = np.clip(c, 0, A.shape[1] - 1.001)
    r0 = np.floor(r).astype(int); c0 = np.floor(c).astype(int)
    wr, wc = r - r0, c - c0
    v = np.zeros_like(r, float); w = np.zeros_like(r, float)
    for dr, dc, ww in ((0, 0, (1 - wr) * (1 - wc)), (0, 1, (1 - wr) * wc), (1, 0, wr * (1 - wc)), (1, 1, wr * wc)):
        x = A[r0 + dr, c0 + dc]
        ok = np.isfinite(x)
        v += np.where(ok, np.nan_to_num(x), 0) * ww; w += ok * ww
    return np.where(w > 0.3, v / np.maximum(w, 1e-6), np.nan)


class Geo:
    """lon / lat / terrain of one block on its 1.1 km AGP grid, and the local Jacobian."""

    def __init__(self, orbit, blk):
        self.lon = agp_block(orbit, blk, "GeoLongitude"); self.lat = agp_block(orbit, blk, "GeoLatitude")
        self.elev = np.nan_to_num(agp_block(orbit, blk, "AveSceneElev"), nan=0.0)

    def at(self, samp, line):
        """lon, lat, terrain (m) at 275 m block coordinates (terrain: the AGP pixel, as MINX's Elev column)."""
        samp, line = np.asarray(samp, float), np.asarray(line, float)
        terr = self.elev[np.clip((line / BAND).astype(int), 0, NROW - 1), np.clip((samp / BAND).astype(int), 0, NCOL - 1)]
        return bilin(self.lon, line / BAND, samp / BAND), bilin(self.lat, line / BAND, samp / BAND), terr

    def jac(self, samp, line):
        """((E, N) metres per 275 m pixel of sample, (E, N) metres per pixel of line)."""
        d = 8
        lo, la, _ = self.at(np.array([samp - d, samp + d, samp, samp]), np.array([line, line, line - d, line + d]))
        m_lon = M_LON * np.cos(np.radians(np.nanmean(la)))
        return (lo[1] - lo[0]) / (2 * d) * m_lon, (la[1] - la[0]) / (2 * d) * M_LAT, \
            (lo[3] - lo[2]) / (2 * d) * m_lon, (la[3] - la[2]) / (2 * d) * M_LAT

    def to_px(self, samp, line, east, north):
        """Displacement (east, north) metres -> (d samp, d line) pixels (Jacobian at the point, or at the
        block centre when the point lies outside the block)."""
        if not (16 <= samp <= 2032 and 16 <= line <= 496):
            samp, line = NCOL * BAND / 2, NROW * BAND / 2
        E, N, E2, N2 = self.jac(samp, line)
        return np.linalg.solve(np.array([[E, E2], [N, N2]]), np.array([east, north]))

    def affine(self):
        """Least-squares [lon, lat] = A @ [samp, line] + b over the block's AGP grid (275 m coordinates)."""
        r, c = np.mgrid[0:NROW, 0:NCOL]
        ok = np.isfinite(self.lon) & np.isfinite(self.lat)
        M = np.stack([(c[ok] + 0.5) * BAND, (r[ok] + 0.5) * BAND, np.ones(ok.sum())], 1)
        cx, *_ = np.linalg.lstsq(M, self.lon[ok], rcond=None)
        cy, *_ = np.linalg.lstsq(M, self.lat[ok], rcond=None)
        return np.array([[cx[0], cx[1]], [cy[0], cy[1]]]), np.array([cx[2], cy[2]])

    def to_block(self, lon, lat):
        """lon / lat -> (samp, line) at 275 m through the inverse affine."""
        A, b = self.affine()
        sl = np.linalg.solve(A, np.stack([np.asarray(lon, float) - b[0], np.asarray(lat, float) - b[1]]))
        return sl[0], sl[1]

    def azimuth(self, p0, p1):
        """Transport azimuth (clockwise from north) of the image-frame line p0 -> p1.
        The Jacobian is taken at the midpoint, kept where its +-8 px stencil lies inside the block (along track 8..500):
        beyond, the AGP interpolation is clamped to the block edge, the along-track derivatives vanish and the azimuth
        was wrong -- by ~55 deg for an oblique axis, ~170 deg for a purely along-track one.  axis_direction() calls this
        with the polygon's centre and centre + 100 px * axis, so every plume whose centre lies within ~50 px of the
        top or bottom block edge with its axis pointing out got a wrong transport direction (11-29; az_edge_check.py)."""
        ds, dl = p1[0] - p0[0], p1[1] - p0[1]
        s, l = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
        E, N, E2, N2 = self.jac(float(np.clip(s, 8, NCOL * BAND - 8)), float(np.clip(l, 8, NROW * BAND - 12)))
        return float(np.degrees(np.arctan2(E * ds + E2 * dl, N * ds + N2 * dl)) % 360)


# ----------------------------------------------------------------------------- 1. outline
def an_rgb(orbit, blk, bands=None):
    """An true colour (512, 2048, 3) uint8 of one block, contrast-stretched over the block."""
    bands = bands if bands is not None else an_bands(orbit, blk)
    return np.stack([O.stretch(b) for b in bands], -1)


def sam_predictor():
    from segment_anything import SamPredictor, sam_model_registry
    if "sam" not in _MODELS:
        sam = sam_model_registry["vit_b"](checkpoint=SAM_CKPT)
        _MODELS["sam"] = SamPredictor(sam.to(device()).eval())
    return _MODELS["sam"]


def an_bands(orbit, blk):
    """An Red / Green / Blue radiance of one block (float, NaN where no data)."""
    f = str(minxrep.l1b2(orbit, "AN"))
    return [O.read_band_file(f, b, blk, blk) for b in ("Red", "Green", "Blue")]


def sam_polygon(bands, box, point=None, margin=200, inflate=0.10, all_masks=False, use_box=True, clip=None):
    """SAM (ViT-B) on the An true colour of a crop around the box (x0, y0, x1, y1 at 275 m; + `margin` px of
    context, contrast-stretched over the crop).  Prompts: the box + inflate (None = no box) and an optional
    interior `point` (x, y).  -> for each mask: vertices (n, 2) as (samp, line) at 275 m, 1.1 km mask grid,
    predicted IoU, 275 m mask.  The best-scoring mask, or all of them with all_masks=True."""
    import torch
    x0, y0, x1, y1 = [float(v) for v in box]
    R0, R1 = max(0, int(y0 - margin)), min(512, int(y1 + margin)); C0, C1 = max(0, int(x0 - margin)), min(2048, int(x1 + margin))
    rgb = np.stack([O.stretch(b[R0:R1, C0:C1]) for b in bands], -1)
    pred = sam_predictor()
    pred.set_image(np.ascontiguousarray(rgb))
    kw = dict(multimask_output=True)
    if use_box and box is not None:
        dx, dy = inflate * (x1 - x0), inflate * (y1 - y0)
        kw["box"] = np.array([max(x0 - C0 - dx, 0), max(y0 - R0 - dy, 0), min(x1 - C0 + dx, C1 - C0 - 1), min(y1 - R0 + dy, R1 - R0 - 1)])
    if point is not None:
        kw.update(point_coords=np.array([[point[0] - C0, point[1] - R0]], float), point_labels=np.array([1]))
    with torch.inference_mode():
        masks, scores, _ = pred.predict(**kw)
    if clip is not None:                                           # keep only the part inside (x0, y0, x1, y1) at 275 m
        cx0, cy0, cx1, cy1 = clip
        masks = masks.copy()
        masks[:, :max(0, int(cy0) - R0), :] = False
        masks[:, max(0, int(cy1) - R0 + 1):, :] = False
        masks[:, :, :max(0, int(cx0) - C0)] = False
        masks[:, :, max(0, int(cx1) - C0 + 1):] = False
    outs = []
    for k in range(masks.shape[0]):
        m = masks[k].astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        if n > 1:                                            # the largest component
            m = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        full = np.zeros((512, 2048), np.uint8); full[R0:R0 + m.shape[0], C0:C0 + m.shape[1]] = m
        grid = full.reshape(NROW, BAND, NCOL, BAND).max(axis=(1, 3))
        cnts, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea).reshape(-1, 1, 2)
        eps = 1.0
        while True:
            approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
            if len(approx) <= 48 or eps > 50:
                break
            eps *= 1.3
        verts = np.clip((approx.astype(np.float32) + 0.5) * BAND, [0, 0], [2047, 511])
        outs.append((verts, grid, float(scores[k]), full))
    if not outs:
        return (None, np.zeros((NROW, NCOL), np.uint8), 0.0, np.zeros((512, 2048), np.uint8)) if not all_masks else []
    return outs if all_masks else max(outs, key=lambda o: o[2])


def poly_iou(a, b):
    """IoU of two automatic polygons ((n, 2) as (samp, line)) on the 1.1 km grid."""
    x = np.zeros((NROW, NCOL), np.uint8); y = np.zeros((NROW, NCOL), np.uint8)
    cv2.fillPoly(x, [np.round(a / BAND).astype(np.int32)], 1); cv2.fillPoly(y, [np.round(b / BAND).astype(np.int32)], 1)
    u = int((x | y).sum())
    return int((x & y).sum()) / u if u else 0.0


def iou_grid(verts, poly_off):
    """IoU of an automatic polygon and the official polygon on the 1.1 km grid."""
    a = np.zeros((NROW, NCOL), np.uint8); b = np.zeros((NROW, NCOL), np.uint8)
    if verts is not None and len(verts) >= 3:
        cv2.fillPoly(a, [np.round(verts / BAND).astype(np.int32)], 1)
    if poly_off is not None and len(poly_off) >= 3:
        cv2.fillPoly(b, [np.round(poly_off[:, [3, 4]] / BAND).astype(np.int32)], 1)
    inter, union = int((a & b).sum()), int((a | b).sum())
    return (inter / union if union else 0.0), int(a.sum()), int(b.sum())


# ----------------------------------------------------------------------------- block-wide elevation scan
def blue_stack(orbit, blk):
    """[9, 128, 512] blue band of one block on the An 1.1 km grid (camera order as in the U-Net training)."""
    def to1100_strict(a):
        H, W = a.shape
        b = a.reshape(H // BAND, BAND, W // BAND, BAND)
        ok = b > 0; n = ok.sum(axis=(1, 3))
        return np.where(n >= 13, np.where(ok, b, 0).sum(axis=(1, 3)) / np.maximum(n, 1), np.nan).astype(np.float32)
    st = np.zeros((9, NROW, NCOL), np.float32)
    for k, cam in enumerate(minxrep.CAMS):
        a = minxrep.read_blocks(minxrep.l1b2(orbit, cam), minxrep.SDS["Blue"], blk, blk)
        st[k] = to1100_strict(a) if a.shape[0] == 512 else np.where(a > 0, a, np.nan)
    return st


def stereo_scan(orbit, blk, geo, step=16, tag="scan"):
    """Coarse elevation scan of the block (physics first): MINX replica zero-wind heights on a step-px grid
    where all nine cameras have data.  Every returned height passed the >= 250 m AGL gate and a camera
    consensus, so finite = elevated.  Returns (points, h0 image at 275 m with NaN elsewhere); cached."""
    f = OUT / f"O{orbit}-B0{blk}_{tag}{step}" / f"Plumes_O{orbit}-B0{blk}-SPNB01.txt"
    cache = f.with_name(f.name.split("-SP")[0] + f"_h0_{step}.npy")
    if cache.exists():
        return None, np.load(cache)
    ok = np.isfinite(blue_stack(orbit, blk)).all(0)
    pts = np.array([(s, l) for l in range(0, 512, step) for s in range(0, 2048, step) if ok[l // BAND, s // BAND]], int).reshape(-1, 2)
    verts = np.array([[0, 0], [2047, 0], [2047, 511], [0, 511]], float)
    f.parent.mkdir(parents=True, exist_ok=True)
    write_minx_file(f, orbit, blk, verts, None, pts, geo)
    out, _s = minxrep.run(f"O{orbit}-B0{blk}", band="Blue", cams="ABC", geom="gp", tag=tag, ref=str(f), nowind=True)
    h0 = np.full((512, 2048), np.nan, np.float32)
    for o in out:
        if o["h0"] is not None and np.isfinite(o["h0"]) and o["q0"] == 0:
            h0[int(o["line"]), int(o["samp"])] = o["h0"]
    np.save(cache, h0)
    return out, h0


def load_scan(orbit, blk, step=16, tag="scan"):
    """The cached coarse scan of a block (h0 image, NaN where not elevated), or None."""
    f = OUT / f"O{orbit}-B0{blk}_{tag}{step}" / f"Plumes_O{orbit}-B0{blk}-SPNB01.txt"
    f = f.with_name(f.name.split("-SP")[0] + f"_h0_{step}.npy")
    return np.load(f) if f.exists() else None


def elevated_components(h0, step=16, min_cells=6):
    """Connected elevated regions of a scan -> candidates (largest first) with 275 m bounding boxes."""
    s = h0[::step, ::step]
    m = cv2.morphologyEx(np.isfinite(s).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    cands = []
    for j in range(1, n):
        x, y, w, h, area = stats[j]
        if area >= min_cells:
            cands.append(dict(label=int(j), bbox=(int(x * step), int(y * step), int(w * step), int(h * step)), cells=int(area),
                              h0_median=float(np.nanmedian(s[lab == j])), h0_p90=float(np.nanpercentile(s[lab == j], 90)), lab=lab == j))
    return s, sorted(cands, key=lambda c: -c["cells"])


def scan_map(orbit, blk, h0, step, geo, dest):
    """PNG (true colour + elevated cells coloured by zero-wind height, candidate boxes) and CSV of the scan."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle
    s, cands = elevated_components(h0, step)
    rgb = an_rgb(orbit, blk)
    fig, ax = plt.subplots(figsize=(20, 6))
    ax.imshow(rgb)
    rr, cc = np.where(np.isfinite(s))
    sc = ax.scatter(cc * step + step / 2, rr * step + step / 2, c=s[rr, cc], cmap="turbo", vmin=250, vmax=max(1000, np.nanpercentile(s, 95)),
                    s=22, edgecolors="k", linewidths=0.2)
    plt.colorbar(sc, ax=ax, label="zero-wind height above terrain (m), 4.4 km grid")
    for i, c in enumerate(cands):
        x, y, w, h = c["bbox"]
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="yellow", lw=1.2))
        ax.text(x + 4, y + 12, f"{i}: {c['cells']} cells, med {c['h0_median']:.0f} m", color="yellow", fontsize=8)
    ax.set_title(f"O{orbit} block {blk}: block-wide elevation scan - {len(rr)} elevated of {s.size} cells ({cands and len(cands)} regions)", fontsize=10)
    ax.set_xlim(0, 2048); ax.set_ylim(512, 0); fig.tight_layout(); fig.savefig(dest, dpi=90); plt.close(fig)
    with open(str(dest).replace(".png", "_points.csv"), "w") as fh:
        fh.write("samp,line,lon,lat,terr_m,h0_agl_m\n")
        if len(rr):
            lon, lat, terr = geo.at(cc * step, rr * step)
            for a, b, t, r_, c_ in zip(lon, lat, terr, rr, cc):
                fh.write(f"{c_ * step},{r_ * step},{a:.4f},{b:.4f},{t:.0f},{s[r_, c_]:.0f}\n")
    return cands


def unet_crop(st, r0, c0, h, w):
    """The crop-trained U-Net on one window, zero-padded to 128x128 as in training (a refiner, not a
    block-level detector: see det_eval.py); probability in a (128, 512) frame, NaN outside the window."""
    import torch
    from train_seg_9cam import normalize, make_unet
    if "unet" not in _MODELS:
        sd = torch.load(UNET_CKPT, map_location="cpu", weights_only=True)
        first = next(iter(sd.values()))
        model = make_unet(first.shape[1], base=first.shape[0]); model.load_state_dict(sd)
        _MODELS["unet"] = model.to(device()).eval()
    ok = np.isfinite(st)
    r0, c0 = max(r0, 0), max(c0, 0); h, w = min(h, NROW - r0), min(w, NCOL - c0)
    sub = (slice(None), slice(r0, r0 + h), slice(c0, c0 + w)); v = ok[sub].astype(np.float32)
    x = np.zeros((18, 128, 128), np.float32); R0, C0 = (128 - h) // 2, (128 - w) // 2
    x[:9, R0:R0 + h, C0:C0 + w] = normalize(st[sub], v); x[9:, R0:R0 + h, C0:C0 + w] = v
    with torch.inference_mode():
        p = torch.sigmoid(_MODELS["unet"](torch.from_numpy(x[None]).to(device()))).float().cpu().numpy()[0]
    full = np.full((NROW, NCOL), np.nan, np.float32); full[r0:r0 + h, c0:c0 + w] = p[R0:R0 + h, C0:C0 + w]
    return full


# ----------------------------------------------------------------------------- 2. wind
def era5_azimuth(case):
    rows = [r for r in csv.DictReader(open(PILOT)) if r["p_name"].split("-SPWB")[0] == case and r.get("blmean")]
    return float(rows[0]["blmean"]) if rows else None


def direction_line(p1, geo, azimuth_deg=None, official_d=None, length_px=40.0):
    """Second point of the direction line from p1 (samp, line): a transport azimuth (clockwise from north)
    through the local Jacobian, or the official digitised line's offset."""
    if official_d is not None and len(official_d) >= 2:
        return np.array(p1, float) + (np.array(official_d[-1][3:5], float) - np.array(official_d[0][3:5], float))
    if azimuth_deg is None:
        return None
    ds, dl = geo.to_px(p1[0], p1[1], length_px * 275.0 * np.sin(np.radians(azimuth_deg)), length_px * 275.0 * np.cos(np.radians(azimuth_deg)))
    return np.array(p1, float) + np.array([ds, dl])


# ----------------------------------------------------------------------------- 3. heights
def grid_points(verts):
    """MINX's sampling: the block's 1.1 km grid (multiples of 4 px) inside the polygon.  The outermost
    16-px ring of a block is left out: there the per-point camera geometry can be undefined (the replica
    raises instead of returning heights)."""
    contour = verts.reshape(-1, 1, 2).astype(np.float32)                     # cv2 wants (x, y) = (samp, line)
    pts = []
    for l in range(max(int(verts[:, 1].min() // BAND) * BAND, 16), min(int(verts[:, 1].max()), NROW * BAND - 16) + 1, BAND):
        for s in range(max(int(verts[:, 0].min() // BAND) * BAND, 16), min(int(verts[:, 0].max()), NCOL * BAND - 16) + 1, BAND):
            if cv2.pointPolygonTest(contour, (float(s), float(l)), False) >= 0:
                pts.append((s, l))
    return np.array(pts, int).reshape(-1, 2)


HEADER = """Orbit number   : {orbit}
Path number    : {path}
Block number   : {blk}
Region name            : {name}
Region aerosol type    : Smoke
Region geometry type   : Polygon
Region wind dir type   : {windtype}
Retrieved with band    : Both - Blue
Retrieved with matcher : Medium
Retrieved with cameras : A B C
Retrieval precision    : Normal
Min ht > terrain (km)  :  0.250
Max ht > sealevel (km) :  6.000
Sample spacing (km)    :  1.100
Registration corrected : No
"""


def write_minx_file(path, orbit, blk, verts, dline, pts, geo):
    """MINX-format input file (the layout compare_plume_files.parse reads): polygon, direction line, empty results."""
    def table(rows):
        out = ["          Long-    Lat-", "   Pt#    itude    itude   Blk Samp Line", " -----  --------  -------  --- ---- ----"]
        for n, (s, l) in enumerate(rows):
            lon, lat, _ = geo.at(np.array([float(s)]), np.array([float(l)]))
            out.append(f"{n + 1:7d}    {lon[0]:9.3f}    {lat[0]:8.3f}   {blk:3d} {int(round(s)):4d} {int(round(l)):4d}")
        return out
    lines = HEADER.format(orbit=orbit, path=path_of(orbit), blk=blk, name=path.stem,
                          windtype="Direction unknown" if dline is None else "Direction provided").split("\n")
    lines.append(f"POLYGON:    {len(verts) + 1} points in this table define the digitized bounding polygon if present.")
    lines += table(list(map(tuple, verts)) + [tuple(verts[0])])
    if dline is not None:
        lines.append("DIRECTION:    2 points in this table define the digitized direction line if present.")
        lines += table([tuple(verts[0]), tuple(dline)])
    lines.append(f"RESULTS:    {len(pts)} points in this table are samples where NoWnd heights or fire power were retrieved.")
    lines += ["          Long-    Lat-                   Km to  Dg Cw  Terr    Feature Ht (m)      Windspeed (m/s)",
              "   Pt#    itude    itude   Blk Samp Line   Pt 1  Rel N  Elev  NoWnd  W/Wnd  Fltrd  Across Along Total",
              " ------  --------  -------  --- ---- ----    -----  -----  ----  -------------------  ------------------"]
    if len(pts):
        lon, lat, terr = geo.at(pts[:, 0], pts[:, 1])
        for n, (s, l) in enumerate(pts):
            km = np.hypot(s - pts[0][0], l - pts[0][1]) * 0.275
            dg = np.degrees(np.arctan2(s - pts[0][0], -(l - pts[0][1]))) % 360
            # official columns after Dg: Terr Elev, NoWnd, W/Wnd, Fltrd, Across, Along, Total (one terrain column, no extra field;
            # an extra -99 written here until 11-28 shifted the terrain into the NoWnd slot and gave the replica terrain = -99 m)
            lines.append(f"{n + 1:7d}    {lon[n]:9.3f}    {lat[n]:8.3f}   {blk:3d} {int(s):4d} {int(l):4d}  {km:5.1f} {dg:6.1f} {terr[n]:6.0f}"
                         "   -9999   -9999   -9999  -99.9 -99.9 -99.9")
    Path(path).write_text("\n".join(lines) + "\n")


def run_plume(orbit, blk, verts, dline, geo, name, band="Blue", cams="ABC", tag="auto"):
    """MINX replica on the automatic polygon; name = output sub-directory name."""
    pts = grid_points(verts)
    f = OUT / name / f"Plumes_O{orbit}-B0{blk}-SPNB01.txt"
    f.parent.mkdir(parents=True, exist_ok=True)
    write_minx_file(f, orbit, blk, verts, dline, pts, geo)
    out, s = minxrep.run(f"O{orbit}-B0{blk}", band=band, cams=cams, geom="gp", tag=tag, ref=str(f), stem=f"{Path(f).parent.parent.name}_{Path(f).parent.name}_{Path(f).stem}")
    return out, f


def height_status(n_grid_points, n_points, n_wwnd, gate=3):
    if not n_grid_points:
        return "no_grid_points"
    if not n_points:
        return "no_retrieved_points"
    return "ok" if (n_wwnd or 0) >= gate else "below_gate"


def summarize_plume(out, azimuth):
    h = np.array([np.nan if o["h"] is None else o["h"] for o in out], float)
    h0 = np.array([np.nan if o["h0"] is None else o["h0"] for o in out], float)
    ok, ok0 = np.isfinite(h) & (h > 0), np.isfinite(h0) & (h0 > 0)
    q = lambda a, p: float(np.nanpercentile(a, p)) if a.size else None
    wc = [o["wc"] for o in out if o["wc"] is not None]; wa = [o["wa"] for o in out if o["wa"] is not None]
    return dict(n_points=len(out), n_wwnd=int(ok.sum()), n_nownd=int(ok0.sum()),
                wwnd_median=q(h[ok], 50), wwnd_p10=q(h[ok], 10), wwnd_p90=q(h[ok], 90),
                nownd_median=q(h0[ok0], 50), nownd_p10=q(h0[ok0], 10), nownd_p90=q(h0[ok0], 90),
                wind_median=[float(np.median(wc)) if wc else None, float(np.median(wa)) if wa else None],
                direction_azimuth=azimuth)


# ----------------------------------------------------------------------------- 4. outputs
def write_outputs(out, f, verts, dline, orbit, blk, S, geo, box, poly_off=None, bands=None, extra=None):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle
    s = np.array([o["samp"] for o in out]); l = np.array([o["line"] for o in out])
    lon, lat, _ = geo.at(s, l) if len(out) else (np.zeros(0), np.zeros(0), np.zeros(0))
    fmt = lambda v: "" if v is None or not np.isfinite(v) else f"{v:.1f}"
    with open(f.with_name(f.name.split("-SP")[0] + "_points.csv"), "w") as fh:
        fh.write("blk,samp,line,lon,lat,terr_m,h_nownd_agl_m,h_wwnd_agl_m,w_across_ms,w_along_ms,n_cam,quality\n")
        for o, a, b in zip(out, lon, lat):
            fh.write(f"{blk},{int(o['samp'])},{int(o['line'])},{a:.4f},{b:.4f},{o['terr']:.0f},{fmt(o['h0'])},{fmt(o['h'])},"
                     f"{fmt(o['wc'])},{fmt(o['wa'])},{o['n_cam']},{o['q']}\n")
    h = np.array([np.nan if o["h"] is None else o["h"] for o in out], float)
    h0 = np.array([np.nan if o["h0"] is None else o["h0"] for o in out], float)
    use, lab = (h, "wind-corrected") if np.isfinite(h).sum() >= 3 else (h0, "zero-wind")
    bands = bands if bands is not None else an_bands(orbit, blk)
    rgb = an_rgb(orbit, blk, bands)
    x0, x1 = int(max(min(verts[:, 0].min(), box[0]) - 80, 0)), int(min(max(verts[:, 0].max(), box[2]) + 80, 2047))
    y0, y1 = int(max(min(verts[:, 1].min(), box[1]) - 80, 0)), int(min(max(verts[:, 1].max(), box[3]) + 80, 511))
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(rgb[y0:y1, x0:x1], extent=[x0, x1, y1, y0])
    ax.add_patch(Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False, edgecolor="orange", lw=1.2, label="input box"))
    if poly_off is not None:
        ax.plot(poly_off[:, 3], poly_off[:, 4], "--", color="red", lw=1.2, label="official digitising (reference only)")
    if extra is not None:                                    # chain v2: other ranked candidates and the fires
        ranked, fires = extra
        for c in ranked[1:]:
            v = c["verts"]; ax.plot(np.r_[v[:, 0], v[0, 0]], np.r_[v[:, 1], v[0, 1]], "-", color="white", lw=0.6, alpha=0.7)
        if len(fires):
            ax.scatter([q["s"] for q in fires], [q["l"] for q in fires], s=10, c="orange", marker="x", linewidths=0.8, label=f"active fires ({len(fires)})")
    ax.plot(np.r_[verts[:, 0], verts[0, 0]], np.r_[verts[:, 1], verts[0, 1]], "-", color="cyan", lw=1.4, label="chosen polygon (SAM + verifier)")
    if dline is not None:
        ax.annotate("", xy=(dline[0], dline[1]), xytext=(verts[0, 0], verts[0, 1]), arrowprops=dict(arrowstyle="->", color="yellow", lw=2), label="direction")
    sc = ax.scatter(s, l, c=use, cmap="turbo", vmin=np.nanpercentile(use, 5) if np.isfinite(use).any() else 0,
                    vmax=np.nanpercentile(use, 95) if np.isfinite(use).any() else 1, s=16, edgecolors="k", linewidths=0.3)
    plt.colorbar(sc, ax=ax, label=f"height above terrain (m), {lab}")
    ax.set_title(f"O{orbit} block {blk} - MINX replica: {S['n_wwnd']} wind-corrected / {S['n_nownd']} zero-wind heights of "
                 f"{S['n_points']} points; median {fmt(S['wwnd_median'] or S['nownd_median'])} m ({lab})", fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout(); fig.savefig(f.with_name(f.name.split("-SP")[0] + "_map.png"), dpi=110); plt.close(fig)


# ----------------------------------------------------------------------------- chain v2 (fire-driven, fully automatic)
def wwnd_coverage(orbit, blk, pts, geo, az, tag="ws"):
    """Fraction of the points that get a good wind-corrected height for a direction line at azimuth az."""
    import contextlib, io
    if not len(pts):
        return 0.0
    p0 = np.array(pts[0], float)
    dline = direction_line(p0, geo, azimuth_deg=az, length_px=200.0)
    f = OUT / "_wind_tmp" / f"Plumes_O{orbit}-B0{blk}-SPNB{os.getpid() % 100000:05d}.txt"     # one file per process
    f.parent.mkdir(parents=True, exist_ok=True)
    write_minx_file(f, orbit, blk, np.array([p0, p0 + [10, 0], p0 + [10, 10], p0 + [0, 10]], float), dline, np.array(pts, int), geo)
    with contextlib.redirect_stdout(io.StringIO()):
        out, _s = minxrep.run(f"O{orbit}-B0{blk}", band="Blue", cams="ABC", geom="gp", tag=tag, ref=str(f))
    good = [o["q"] == 0 and o["h"] is not None and np.isfinite(o["h"]) for o in out]
    return sum(good) / max(len(out), 1)


def plume_origin(verts, fires, near_px=11.0):
    """Source fire of a candidate polygon (block px): the strongest fire inside it, else the nearest one
    within 3 km, else None (the polygon is then oriented by its shape)."""
    cont = verts.reshape(-1, 1, 2).astype(np.float32)
    inside = [q for q in fires if cv2.pointPolygonTest(cont, (q["s"], q["l"]), False) >= 0]
    if inside:
        return max(inside, key=lambda q: q["frp"]), True
    if fires:
        q = max(fires, key=lambda q: cv2.pointPolygonTest(cont, (q["s"], q["l"]), True))
        if -cv2.pointPolygonTest(cont, (q["s"], q["l"]), True) <= near_px:
            return q, False
    return None, False


def axis_direction(verts, fire, geo):
    """Transport azimuth along the polygon's principal axis.  The digitiser's line runs from the source
    fire downwind: on the 26 official polygons the axis oriented away from the fire is within 15 deg of the
    official line in 25/26 cases (the stereo coverage scan: 7/26).  Without a usable fire the narrow end
    of the polygon is taken as the source."""
    g = np.zeros((NROW, NCOL), np.uint8); cv2.fillPoly(g, [np.round(verts / BAND).astype(np.int32)], 1)
    ys, xs = np.where(g > 0)
    c = np.array([(xs + 0.5) * BAND, (ys + 0.5) * BAND]); rel = c - c.mean(1, keepdims=True)
    _w, vec = np.linalg.eigh(rel @ rel.T / rel.shape[1]); axis = vec[:, 1]
    if fire is not None:
        if axis @ (np.array([fire["s"], fire["l"]]) - c.mean(1)) > 0:      # away from the fire
            axis = -axis
    else:
        proj, perp = rel.T @ axis, rel.T @ vec[:, 0]
        lo, hi = perp[proj < np.percentile(proj, 33)], perp[proj > np.percentile(proj, 67)]
        if np.ptp(lo) > np.ptp(hi):                                   # the low end is the diffuse one
            axis = -axis
    return float(geo.azimuth(c.mean(1), c.mean(1) + 100 * axis))


def stereo_direction(orbit, blk, verts, geo, n=60, step=30):
    """Transport azimuth from the stereo data: the direction along which the wind-corrected solution
    survives on most points (30-degree scan, then +-15-degree refinement)."""
    pts = grid_points(verts)
    pts = pts[np.linspace(0, len(pts) - 1, min(len(pts), n)).round().astype(int)]
    profile = {az: wwnd_coverage(orbit, blk, pts, geo, az) for az in range(0, 360, step)}
    best = max(profile, key=profile.get)
    for az in ((best - 15) % 360, (best + 15) % 360):
        profile[az] = wwnd_coverage(orbit, blk, pts, geo, az)
    best = max(profile, key=profile.get)
    return best, profile


def cand_grid(c):
    """1.1 km mask of a candidate (from its cells)."""
    g = np.zeros((NROW, NCOL), np.uint8); g[c["ys"], c["xs"]] = 1
    return g


def off_grid(poly):
    """1.1 km mask of an official polygon ((n, 5): samp, line in columns 3, 4)."""
    g = np.zeros((NROW, NCOL), np.uint8)
    if poly is not None and len(poly) >= 3:
        cv2.fillPoly(g, [np.round(poly[:, [3, 4]] / BAND).astype(np.int32)], 1)
    return g


def grid_iou(a, b):
    u = int((a | b).sum())
    return int((a & b).sum()) / u if u else 0.0


SHIFTS = ROOT / "det" / "block_shifts.json"          # cross-track offset of every block's grid, per orbit (block_shifts())
_SH = {}


def block_shifts(orbit):
    """{block number: offset in 275 m samples} of every block of the orbit: MINX's GetBlockShifts (MINX.pro), the
    cumulative ROUND of the change of the blocks' upper-left SOM y (ULCy of the L1B2 file's PerBlockMetadataCommon,
    column 3) from one block to the next, divided by the across-track pixel size (LRCy - ULCy of the first block over
    2048; column 5).  The grids of two neighbouring MISR blocks are not flush across the track.  Over all pairs of
    consecutive blocks of the library (5,679 orbits) the offset from one block to the next (S[b + 1] - S[b]) is
    -64 samples (17.6 km) in 65.1 % of the pairs, 0 in 31.9 %, +64 in 1.6 %, -128 in 1.4 %.  Among 4,313
    cross-block plumes the neighbouring block's offset is -64 for 47 %, +64 for 32 %, 0 for 15 %, +-128 for 5 %.
    Checked against the geolocation files, adjacent blocks (O047266 57/58, O045402 44/45, O056381 39/40, O045388
    42/43 and 43/44): the same column difference at every column, equal to the cache; and against the official
    files' lon / lat of the 4,313 cross-block plumes (block_stagger.py measure: a plane fitted on the file block):
    4,303 agree within 6 samples, of the other ten three were examined with the geolocation files and all three
    agree with the cache.  Blocks that are not neighbours are not related by one offset (one example, O056381 38
    against 40: -18..-20 cells across the swath); that does not matter here, only neighbours share an edge.
    Read from det/block_shifts.json (built for every orbit of the library by block_shift_cache.py); an orbit that
    is not there is read from its L1B2 An file (record 0 is a row of zeros)."""
    if not _SH and SHIFTS.exists():
        try:
            # JSON turns the block numbers into strings: they are put back, else every lookup of a neighbouring block fails
            _SH.update({o: {int(b): int(x) for b, x in S.items()} for o, S in json.load(open(SHIFTS)).items()})
        except (ValueError, OSError):
            pass
    orbit = "%06d" % int(orbit)                               # the library names orbits with six digits
    if orbit not in _SH:
        from pyhdf import hdfext as C
        from pyhdf.HDF import HDF
        from pyhdf.VS import VS
        hdf = HDF(str(minxrep.l1b2(orbit, "AN")), C.DFACC_READ)
        vs = VS(hdf)
        vd = vs.attach("PerBlockMetadataCommon")
        recs = np.array(vd.read(vd.inquire()[0]), float)
        vd.detach(); vs.end(); hdf.close()
        recs = recs[(recs[:, 0] > 0) & np.isfinite(recs).all(1) & (recs[:, 3] != 0)]
        o = np.argsort(recs[:, 0])
        uly = recs[o, 3]
        cum = np.r_[0, np.cumsum(np.round(np.diff(uly) / ((recs[o, 5][0] - uly[0]) / 2048.0)))]
        _SH[orbit] = {int(b): int(x) for b, x in zip(recs[o, 0].astype(int), cum)}
    return _SH[orbit]


def stag(orbit, blk, home):
    """How far the grid of block `blk` of the orbit lies across the track from the grid of block `home`, in 275 m
    samples: added to a sample number of block `blk` it gives that sample in the frame of `home`.  Rows need no
    such term (line + 512 * (blk - home))."""
    blk, home = int(blk), int(home)
    if blk == home:
        return 0
    S = block_shifts(orbit)
    if blk not in S or home not in S:
        raise KeyError(f"block {blk} or {home} is not in orbit {orbit}")
    return S[blk] - S[home]


def block_local(poly, blk, orbit=None):
    """Official polygon / direction vertices into the coordinate frame of block `blk`.  The official tables carry
    (lon, lat, block, sample, line) with block-local lines (0..511 at 275 m, restart in every block); a plume filed
    under block 48 may have vertices in block 49 (line 9 there = 512 + 9 in block 48's frame).  Until 11-28 the
    block column was ignored, which folded such vertices back into the file block and inflated the polygon.
    11-29: the shift was NROW (128, the 1.1 km row count) instead of NROW * BAND (512 rows at 275 m), which put the
    neighbouring-block part at a quarter of its offset (block 99 line 500 -> 372 instead of -12): every evaluation
    reference of a cross-block plume was distorted; labels (det_build, own NROW = 512) were right.
    12-03: the samples need a term too.  The grids of neighbouring blocks are staggered across the track (see
    block_shifts): a vertex of block 49 has its sample + stag(orbit, 49, 48) in block 48's frame.  Until then
    only the lines were shifted, so the in-block part of every cross-block plume (11 % of the library) was
    distorted where its edges run into the neighbouring block: for 47 % of them the in-block reference differed
    from the true polygon by more than a fifth (block_stagger.py measure).  With orbit = None the samples are
    left as they are."""
    poly = np.asarray(poly, float).reshape(-1, 5)
    q = poly.copy()
    q[:, 4] = poly[:, 4] + NROW * BAND * (poly[:, 2] - blk)
    if orbit is not None and len(poly):
        S = block_shifts(orbit)
        for i in np.where(poly[:, 2] != blk)[0]:
            q[i, 3] = poly[i, 3] + stag(orbit, int(poly[i, 2]), int(blk))
    return q


def res_local(res, orbit, blk):
    """(sample, row) of official result rows in the frame of block `blk`: each row carries its own block number
    (column 3) with its line inside that block (column 5) and its sample in that block's grid (column 4)."""
    res = np.asarray(res, float)
    res = res.reshape(-1, res.shape[-1])
    if not len(res):
        return np.zeros((0, 2))
    S = block_shifts(orbit)
    home = S[int(blk)]
    return np.column_stack([res[:, 4] + [stag(orbit, int(b), int(blk)) for b in res[:, 3]], res[:, 5] + NROW * BAND * (res[:, 3] - blk)])


BLOCK_ERRORS = []       # (file, error) of the official records block_official could not read or place: such a plume is missing from every score


def block_official(off, orbit, blk):
    """Official plume records of the block (a block may hold many; the Blue- and Red-band files repeat the
    same digitising): list of dicts with file, polygon (block-local frame; parts in the neighbouring blocks keep
    lines outside 0..511 and have the cross-track stagger of their block applied), direction line, results (as in
    the file: block-local rows), header, in-block mask `g`, in-block bbox, official area.  `g0` is the in-block mask
    of the old mapping (lines shifted, samples as in the file): distinct_official() tells digitisings of the same
    plume apart on it (see there)."""
    out = []
    for f in sorted(Path(off).parent.glob(f"Plumes_O{orbit}-B{blk:03d}-*.txt")):
        try:
            h, poly, direc, res = minxrep.parse_plume_file(str(f))
            if len(poly) >= 3:
                g0 = off_grid(block_local(poly, blk))
                poly, direc = block_local(poly, blk, orbit), block_local(direc, blk, orbit)
                H = NROW * BAND                                           # block height at 275 m (512)
                inside = (poly[:, 4] >= 0) & (poly[:, 4] <= H - 1)
                out.append(dict(file=str(f), poly=poly, direc=direc, res=res, head=h, g=off_grid(poly), g0=g0, km2_official=float(h.get("Area (sq km)", "nan") or "nan"),
                                cross_block=bool(np.any(poly[:, 2] != blk)),
                                bbox=(poly[inside, 3].min() if inside.any() else 0, max(poly[:, 4].min(), 0), poly[inside, 3].max() if inside.any() else 0, min(poly[:, 4].max(), H - 1))))
        except Exception as e:
            BLOCK_ERRORS.append((str(f), repr(e)[:120]))
    return out


def distinct_official(offs, mask="g0"):
    """One record per digitised plume (IoU > 0.9 on the in-block 1.1 km grid with a kept one = the same plume).

    mask = "g0" (the default): compared on the mask of the OLD mapping (lines shifted, samples as in the file) -- the
    mapping every table of this project was made with until 12-02, and the one the label index still decides on
    which files give a plume of a block and which repeat one (det_build.block_labels).  So the set of official plumes
    a score counts is the set it counted before the cross-track stagger went in, block for block, and the ledger of
    the reading pass keeps its rows and numbers.  mask = "g": compared on the corrected mask.  The two differ in a
    handful of digitisings that lie near the 0.9 line: O045388-B044 SPWB07 / SPWB08 (0.956 corrected, below 0.9 on the
    old mapping) and O046527-B092 SPWB01 / SPWB02 (0.900 corrected, above 0.9 on the old one)."""
    out = []
    for o in offs:
        g = o.get(mask, o["g"])
        if not any(grid_iou(g, k.get(mask, k["g"])) > 0.9 for k in out):
            out.append(o)
    return out


def dedup_differs(offs):
    """The files that the two rules for 'the same digitising' disagree on in a block: (kept only by the old mapping's
    rule, kept only by the corrected one).  Empty for almost every block (distinct_official)."""
    a = {o["file"] for o in distinct_official(offs, "g0")}
    b = {o["file"] for o in distinct_official(offs, "g")}
    return sorted(a - b), sorted(b - a)


def twin_key(file):
    """The name of an official file without its band letter: Plumes_O044385-B045-SPWB01 -> Plumes_O044385-B045-SPW01."""
    stem = Path(file).stem
    return stem[:-3] + stem[-2:] if len(stem) >= 3 else stem


def complete_heights(raw, offs=None):
    """The digitised plumes of a block (distinct_official of its files) with their official heights completed from the
    other-band twin.  A record whose result rows carry no wind-corrected height (column 10 <= -1000 everywhere; the Blue
    band often retrieves none) takes the result rows of the file of the SAME digitising in the other band when that has
    any; o['height_twin'] names that file, and is "" for every other record.  Polygon and direction line stay those of
    the record's own file.  Until 12-02 any file of the block with the same number of rows and wind-corrected heights
    was taken: of the 49 ledger rows that got a "twin" then, 38 had another plume's points.  One rule for the ledger
    and pages (case_page.load_official), the block-by-block validation (product_validate.score) and whatever else
    follows (12-03)."""
    offs = list(distinct_official(raw)) if offs is None else list(offs)
    for o in offs:
        o["height_twin"] = ""
        if not (len(o["res"]) and not (o["res"][:, 10] > -1000).any()):
            continue
        key = twin_key(o["file"])
        for t in raw:
            if t["file"] != o["file"] and twin_key(t["file"]) == key and len(t["res"]) and (t["res"][:, 10] > -1000).any():
                o["res"], o["height_twin"] = t["res"], Path(t["file"]).name
                break
    return offs


def match_official(c, offs, cg=None):
    """(best IoU, record) of a candidate against the official polygons of its block."""
    cg = cand_grid(c) if cg is None else cg
    x0, y0, x1, y1 = c["verts"][:, 0].min(), c["verts"][:, 1].min(), c["verts"][:, 0].max(), c["verts"][:, 1].max()
    best, bo = 0.0, None
    for o in offs:
        bx = o["bbox"]
        if x0 > bx[2] or bx[0] > x1 or y0 > bx[3] or bx[1] > y1:
            continue
        v = grid_iou(cg, o["g"])
        if v > best:
            best, bo = v, o
    return best, bo


def detect_threshold(model):
    """Detections = stage-2 score above this: the value chosen on the validation blocks (train_verifier.py),
    else the IoU a regressor predicts (0.3), p = 0.5 for a classifier."""
    return float(model.get("tau") or (0.3 if not hasattr(model["m2"], "predict_proba") else 0.5))


def select_detections(ranked, tau, max_det=12, nms=0.3):
    """Plumes of the block: candidates by stage-2 score, non-overlapping (IoU <= nms), above tau."""
    dets = []
    for c in ranked:
        if c.get("s2") is None or c["s2"] <= tau:
            continue
        if any(poly_iou(c["verts"], d["verts"]) > nms for d in dets):
            continue
        dets.append(c)
        if len(dets) >= max_det:
            break
    return dets


def oriented(verts, fires, geo):
    """Polygon rolled so that its first vertex is at the source (the origin fire, else the nearest point of the
    bbox centre), the origin fire record, and the transport azimuth along the axis away from it."""
    origin, origin_in = plume_origin(verts, fires)
    c0 = np.array([(verts[:, 0].min() + verts[:, 0].max()) / 2, (verts[:, 1].min() + verts[:, 1].max()) / 2]) if origin is None else np.array([origin["s"], origin["l"]])
    k = int(np.argmin(np.hypot(verts[:, 0] - c0[0], verts[:, 1] - c0[1])))
    verts = np.roll(verts, -k, axis=0)
    return verts, origin, origin_in, axis_direction(verts, origin, geo)


def orient(orbit, blk, verts, fires, geo, n=40):
    """`oriented` (axis away from the source fire, else by shape), then the two ends are checked against the
    stereo data: W/Wnd coverage along the axis and along its opposite; the axis is reversed when the opposite
    covers clearly more (a fire can sit anywhere in an automatic polygon).  Two replica runs of <= n points.
    Returns (verts, origin, origin_in, azimuth, how, cov, cov_rev)."""
    v, origin, origin_in, az = oriented(verts, fires, geo)
    how = "fire inside" if origin_in else ("near fire" if origin is not None else "shape")
    pts = grid_points(v)
    pts = pts[np.linspace(0, len(pts) - 1, min(len(pts), n)).round().astype(int)]

    c0 = wwnd_coverage(orbit, blk, pts, geo, az); c1 = wwnd_coverage(orbit, blk, pts, geo, (az + 180) % 360)
    if c1 > c0 + 0.10 and c1 >= 2 * c0:                      # reversed: the line starts at the other end
        az = (az + 180) % 360
        ref = np.array([origin["s"], origin["l"]]) if origin is not None else v.mean(0)
        v = np.roll(v, -int(np.argmax(np.hypot(v[:, 0] - ref[0], v[:, 1] - ref[1]))), axis=0); how += ", reversed by stereo"
    return v, origin, origin_in, az, how, round(c0, 2), round(c1, 2)


def auto_block(case, orbit, blk, tag="auto2", model=None, fmod=None, top=50, max_fires=30, t_block=None, tau=None, max_det=20):
    """Fully automatic: fires -> candidate polygons -> two-stage verifier -> one plume per non-overlapping
    detection above the threshold -> direction from the polygon axis -> heights.  With `case` the official
    records of the block are read for scoring only.  Returns (row, detections)."""
    import contextlib, io
    import candgen as C
    import firepoints as F
    import verifier as V
    t0 = time.time()
    geo = Geo(orbit, blk)
    off = None
    if case:
        off = str(case) if Path(case).exists() else json.load(open(ROOT / "results" / case / "compare_SPWB.json"))["official"]
    offs = block_official(off, orbit, blk) if case else []
    label = Path(case).stem.replace("Plumes_", "") if (case and Path(case).exists()) else (case or f"O{orbit}-B0{blk}")
    (OUT / f"{label}_{tag}").mkdir(parents=True, exist_ok=True)
    model = model or V.load()
    tau = detect_threshold(model) if tau is None else tau
    if t_block is None:
        t_block = F.orbit_time_min(orbit, blk)
    if fmod is None:
        fmod = F.load_for_dates([F.date_of(t_block)], "MODIS")
    row = dict(case=label, orbit=orbit, blk=blk, utc=F.date_of(t_block) + " " + ("%02d:%02d" % (int(t_block % 1440 // 60), int(t_block % 60))), tau=tau)
    fires = C.block_fires(fmod, geo, t_block, "Terra", 60) or C.block_fires(fmod, geo, t_block, "Aqua", 180)
    row.update(n_fires=len(fires), fire_sat="Terra" if C.block_fires(fmod, geo, t_block, "Terra", 60) else "Aqua")
    if not fires:
        row.update(error="no active fire in the block within the time window", secs=round(time.time() - t0, 1))
        return row, []
    with contextlib.redirect_stdout(io.StringIO()):
        bands = an_bands(orbit, blk); st = blue_stack(orbit, blk)
        h0 = load_scan(orbit, blk)
        if h0 is None:                                      # coarse stereo scan (about 13 s per block, cached)
            stereo_scan(orbit, blk, geo); h0 = load_scan(orbit, blk)
        cands = C.candidates(orbit, blk, geo, fires, t_block, bands, st, h0, max_fires=max_fires)
        for c in cands:                                     # labels as in the verifier's training: any official plume of the block
            c["iou_off"] = match_official(c, offs)[0] if offs else None
        ranked = V.rank(cands, model, top=top, physics=lambda c: C.physics(orbit, blk, c["verts"], geo))
    row["n_cands"] = len(cands)
    dets = select_detections(ranked, tau, max_det=max_det) if ranked else []
    if offs:
        row.update(n_official=len(distinct_official(offs)), good_exists=any(c["iou_off"] > 0.3 for c in cands),
                   best_iou=round(max([c["iou_off"] for c in cands] or [0]), 3), s1_topk_has_good=any(c["iou_off"] > 0.3 for c in ranked),
                   n_s2=len(ranked), n_above_tau=int(sum(c.get("s2") is not None and c["s2"] > tau for c in ranked)))
    if not ranked:
        row.update(error="no candidate polygon with physics", secs=round(time.time() - t0, 1))
        return row, []
    recs = []
    for n, c in enumerate(dets, 1):
        d = dict(rank=n, s1=round(c["s1"], 3), s2=round(c["s2"], 3), area_km2=round(c["area"], 1), sam=c["sam"], smoke=round(c["smoke"], 3),
                 elev_frac=c.get("elev_frac"), h0_med=c.get("h0_med"), n_verts=len(c["verts"]))
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                verts, origin, origin_in, az, how, c0, c1 = orient(orbit, blk, c["verts"], fires, geo)
                ext = max(np.ptp(verts[:, 0]), np.ptp(verts[:, 1]))
                dline = direction_line(verts[0], geo, azimuth_deg=az, length_px=max(40.0, 0.8 * ext))
                out, f = run_plume(orbit, blk, verts, dline, geo, f"{label}_{tag}/p{n:02d}", tag=tag)
        except Exception as e:
            d["error"] = repr(e)[:150]
            recs.append((d, c, None, None))
            continue
        S = summarize_plume(out, az)
        d.update(az_axis=round(az, 1), origin_fire=("inside" if origin_in else ("near" if origin is not None else "none")), orient=how, cov=c0, cov_rev=c1,
                 n_points=S["n_points"], n_wwnd=S["n_wwnd"], n_nownd=S["n_nownd"], wwnd_median=S["wwnd_median"], nownd_median=S["nownd_median"], file=str(f))
        if offs:
            v, o = match_official(c, offs)
            d.update(iou=round(v, 3), matched=(Path(o["file"]).name if o else None), matched_case=bool(o and o["file"] == off),
                     official_area=float(o["head"].get("Area (sq km)", "nan")) if o else None)
            if o:
                d.update(evaluate(o["poly"], o["direc"], out, geo, verts, dline, o["res"]))
                d["az_official"] = round(geo.azimuth(o["direc"][0][3:5], o["direc"][-1][3:5]), 1) if len(o["direc"]) >= 2 else None
                write_outputs(out, f, verts, dline, orbit, blk, S, geo, bbox_of(verts), o["poly"] if v > 0.3 else None, bands)
            else:
                write_outputs(out, f, verts, dline, orbit, blk, S, geo, bbox_of(verts), None, bands)
        else:
            write_outputs(out, f, verts, dline, orbit, blk, S, geo, bbox_of(verts), None, bands)
        d["polygon"] = verts.round(1).tolist(); d["direction_line"] = [round(float(dline[0]), 1), round(float(dline[1]), 1)]
        recs.append((d, c, verts, dline))
    row["dets"] = [r[0] for r in recs]
    row["n_det"] = len(recs)
    row["n_det_ok"] = int(sum(1 for r in recs if "error" not in r[0]))
    if offs:
        row["n_det_correct"] = int(sum(1 for r in recs if r[0].get("iou", 0) > 0.3))
        row["n_official_detected"] = int(sum(1 for o in distinct_official(offs) if any(r[1] is not None and grid_iou(cand_grid(r[1]), o["g"]) > 0.3 for r in recs)))
        row["case_detected"] = any(r[0].get("matched_case") and r[0]["iou"] > 0.3 for r in recs)
    if recs:
        write_block_map(orbit, blk, bands, recs, fires, distinct_official(offs), OUT / f"{label}_{tag}" / "block_map.png")
    json.dump(dict(row=row, polygons=[r[0].pop("polygon", None) for r in recs], direction_lines=[r[0].pop("direction_line", None) for r in recs]),
              open(OUT / f"{label}_{tag}" / "summary.json", "w"), indent=1, default=float)
    row["secs"] = round(time.time() - t0, 1)
    return row, [r[1] for r in recs]


def bbox_of(verts):
    return (float(verts[:, 0].min()), float(verts[:, 1].min()), float(verts[:, 0].max()), float(verts[:, 1].max()))


def write_block_map(orbit, blk, bands, recs, fires, offs, dest, title=None):
    """Whole block: every detected plume (numbered), the official digitising (reference only), the fires, and a
    table of the detections: score, polygon IoU with the official plume it matches, heights, direction."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
    fig = plt.figure(figsize=(24, 7.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[3.2, 1.25], wspace=0.02)
    ax = fig.add_subplot(gs[0]); tx = fig.add_subplot(gs[1]); tx.axis("off")
    ax.imshow(an_rgb(orbit, blk, bands), extent=[0, NCOL * BAND, NROW * BAND, 0])
    if len(fires):
        ax.scatter([q["s"] for q in fires], [q["l"] for q in fires], s=12, c="orange", marker="x", linewidths=0.8)
    for o in offs:
        ax.plot(o["poly"][:, 3], o["poly"][:, 4], "--", color="red", lw=1.1)
    lines = []
    g = lambda v, f=".0f": "-" if v is None else format(v, f)
    for d, c, verts, dline in recs:
        v = c["verts"]; col = "lime" if d.get("nms") == "containment" else "cyan"      # lime = kept by the containment exception (auto_rcnn.py --contain)
        ax.plot(np.r_[v[:, 0], v[0, 0]], np.r_[v[:, 1], v[0, 1]], "-", color=col, lw=1.6)
        if dline is not None:
            ax.annotate("", xy=(dline[0], dline[1]), xytext=(v[0, 0], v[0, 1]), arrowprops=dict(arrowstyle="->", color="yellow", lw=1.5))
        ax.text(v[:, 0].min() - 3, v[:, 1].min() - 3, f"#{d['rank']}", color=col, fontsize=11, weight="bold", ha="right", va="bottom",
                bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.6))
        if "error" in d:
            lines.append(f"#{d['rank']:<2d} score {d['s2']:.2f}  {d['area_km2']:6.0f} km2  ERROR {d['error'][:40]}"); continue
        m = ("case" if d.get("matched_case") else (d.get("matched") or "-").replace("Plumes_", "").replace(".txt", "")) if d.get("iou") is not None else ""
        lines.append(f"#{d['rank']:<2d} score {d['s2']:.2f}  {d['area_km2']:6.0f} km2  " + (f"IoU {d['iou']:.2f} {m:<22s}" if d.get("iou") is not None else "") +
                     f" height {g(d.get('wwnd_median') or d.get('nownd_median'))} m ({d['n_wwnd']} W/Wnd / {d['n_nownd']} zero-wind pts)  direction {d['az_axis']:.0f}" +
                     (f" (official {d['az_official']:.0f})" if d.get("az_official") is not None else "") +
                     (f"  diff {d['wwnd_median'] - d['med_wwnd_off']:+.0f} m" if d.get("wwnd_median") is not None and d.get("med_wwnd_off") is not None else "") +
                     (f"  holds {', '.join('#%d' % r for r in d['contains'])}" if d.get("contains") else "") + (f"  part of {', '.join('#%d' % r for r in d['part_of'])}" if d.get("part_of") else ""))
    tx.text(0.0, 1.0, (title or f"O{orbit} block {blk}: fire points -> SAM candidates -> verifier -> plumes with heights") + "\n\n" + "\n".join(lines),
            va="top", ha="left", fontsize=8.2, family="DejaVu Sans Mono", transform=tx.transAxes)
    handles = [Patch(color="orange", label=f"active fires ({len(fires)})"), Patch(color="cyan", label=f"automatic plumes ({len(recs)}), numbered by verifier score")]
    if offs:
        handles.append(Patch(color="red", label=f"official digitising, {len(offs)} plumes (reference only)"))
    handles.append(Patch(color="yellow", label="transport direction (polygon axis, checked against the stereo data)"))
    if any(d.get("nms") == "containment" for d, *_rest in recs):
        handles.append(Patch(color="lime", label="whole plume kept by the containment exception to NMS (holds the numbered pieces)"))
    ax.legend(handles=handles, loc="upper left", fontsize=9, framealpha=0.9)
    ax.set_title(title or f"O{orbit} block {blk}: fire points -> SAM candidates -> verifier -> plumes with heights", fontsize=10)
    fig.savefig(dest, dpi=100, bbox_inches="tight"); plt.close(fig)


# ----------------------------------------------------------------------------- evaluation
def evaluate(poly_off, direc_off, out, geo, verts, dline, R_off, blk=None):
    """Against the official record: polygon IoU, azimuths, nearest-neighbour heights (official W/Wnd and
    NoWnd above terrain vs automatic, pairs within 2.5 px), plume medians.  R_off = official results table.
    blk = the block the automatic points are in: the official points of a plume that crosses a block edge carry
    block-local lines and are moved into this block's frame first (without blk they are taken as they are)."""
    R_off = np.asarray(R_off, float)
    if blk is not None and R_off.ndim == 2 and len(R_off) and R_off.shape[1] > 5:
        R_off = R_off.copy(); R_off[:, 5] += NROW * BAND * (R_off[:, 3] - blk)
    iou, a_area, o_area = iou_grid(verts, poly_off)
    az_off = geo.azimuth(direc_off[0][3:5], direc_off[-1][3:5]) if len(direc_off) >= 2 else None
    az_auto = geo.azimuth(verts[0], dline) if dline is not None else None
    R = dict(iou=iou, auto_area=a_area, official_area=o_area, az_official=az_off, az_auto=az_auto)
    auto = np.array([(o["samp"], o["line"], o["h"] if o["h"] is not None else np.nan, o["h0"] if o["h0"] is not None else np.nan, o["terr"])
                     for o in out], float).reshape(-1, 5)
    for col, name in ((10, "wwnd"), (9, "nownd")):
        offv = R_off[:, col] > -1000
        dw, dterr = [], []
        if offv.any() and len(auto):
            for r in R_off[offv]:
                dist = np.hypot(auto[:, 0] - r[4], auto[:, 1] - r[5]); j = int(np.argmin(dist))
                if dist[j] <= 2.5 and np.isfinite(auto[j, 2 + (col == 9)]):
                    dw.append(auto[j, 2 + (col == 9)] - (r[col] - r[8])); dterr.append(auto[j, 4] - r[8])
        dw = np.array(dw)
        med_off = float(np.median(R_off[offv, col] - R_off[offv, 8])) if offv.any() else None
        ha = auto[np.isfinite(auto[:, 2 + (col == 9)]), 2 + (col == 9)]
        R.update({f"n_{name}_off": int(offv.sum()), f"med_{name}_off": med_off, f"med_{name}_auto": float(np.median(ha)) if ha.size else None,
                  f"n_pairs_{name}": int(dw.size), f"nn_bias_{name}": float(dw.mean()) if dw.size else None,
                  f"nn_mae_{name}": float(np.median(np.abs(dw))) if dw.size else None,
                  f"nn_w250_{name}": float((np.abs(dw) <= 250).mean()) if dw.size else None})
        if col == 10:
            R["terr_diff_median"] = float(np.median(dterr)) if dterr else None
    return R


# ----------------------------------------------------------------------------- driver
def one_case(case, orbit, blk, box, direction, tag, scan=False, step=16):
    """case = evaluation case name (results/<case>/compare_SPWB.json), or the path of an official plume file
    (library run), or None; box = (x0, y0, x1, y1) at 275 m or None (official bbox / scan only).
    Returns (row, results)."""
    t0 = time.time()
    geo = Geo(orbit, blk)
    off = poly = direc = R_off = None
    if case:
        off = str(case) if Path(case).exists() else json.load(open(ROOT / "results" / case / "compare_SPWB.json"))["official"]
        _h, poly, direc, R_off = minxrep.parse_plume_file(off)
    label = Path(case).stem.replace("Plumes_", "") if (case and Path(case).exists()) else (case or f"O{orbit}-B0{blk}")
    name0 = label if (case and Path(case).exists()) else f"O{orbit}-B0{blk}"
    (OUT / f"{name0}_{tag}").mkdir(parents=True, exist_ok=True)
    row = dict(case=label, orbit=orbit, blk=blk)
    if box is None and poly is not None:                     # evaluation: the only human input = the official plume's bbox
        ys, xs = poly[:, 4], poly[:, 3]
        box = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
    if scan:
        t1 = time.time()
        _o, h0 = stereo_scan(orbit, blk, geo, step)
        cands = scan_map(orbit, blk, h0, step, geo, OUT / f"{name0}_{tag}" / f"{name0}_scan{step}.png")
        row.update(scan_elevated_cells=int(np.isfinite(h0[::step, ::step]).sum()), scan_regions=len(cands), scan_secs=round(time.time() - t1, 1))
        if box is None:                                      # the largest elevated region as the box (automatic, unverified)
            x, y, w, h = cands[0]["bbox"] if cands else (0, 0, 0, 0)
            box = (x, y, x + w, y + h) if cands else None
            row["box_source"] = "largest elevated region of the scan"
    if box is None:
        row["secs"] = round(time.time() - t0, 1)
        return row, None
    if "box_source" not in row:
        row["box_source"] = "given" if case is None else "official polygon bbox"
    bands = an_bands(orbit, blk)
    verts, grid, score, _m = sam_polygon(bands, box, clip=(box if SAM_CLIP else None))
    row.update(box=[int(v) for v in box], sam_score=score, n_verts=0 if verts is None else len(verts), sam_clip=bool(SAM_CLIP),
               iou=iou_grid(verts, poly)[0] if poly is not None else None)
    if verts is None or len(verts) < 3:
        row.update(error="SAM produced no polygon", secs=round(time.time() - t0, 1))
        return row, None
    az_era5 = era5_azimuth(case) if (direction == "era5" and case) else None
    use_official = direction == "official" or (direction == "era5" and az_era5 is None)
    dline = direction_line(verts[0], geo, azimuth_deg=az_era5, official_d=direc if use_official else None,
                           length_px=max(40.0, 0.8 * max(np.ptp(verts[:, 0]), np.ptp(verts[:, 1]))))
    dmode = direction if dline is not None else "none"
    if direction == "era5" and az_era5 is None:
        dmode = "official(fallback: no ERA5)" if dline is not None else "none(no ERA5, no official)"
    out, f = run_plume(orbit, blk, verts, dline, geo, f"{name0}_{tag}", tag=tag)
    S = summarize_plume(out, az_era5)
    r = dict(direction=dmode, era5_azimuth=az_era5, az_auto=geo.azimuth(verts[0], dline) if dline is not None else None,
             n_points=S["n_points"], n_wwnd=S["n_wwnd"], n_nownd=S["n_nownd"], wwnd_median=S["wwnd_median"],
             nownd_median=S["nownd_median"], wind_median=S["wind_median"], file=str(f))
    if poly is not None:
        r.update(evaluate(poly, direc, out, geo, verts, dline, R_off))
    write_outputs(out, f, verts, dline, orbit, blk, S, geo, box, poly, bands)
    json.dump(dict(summary=S, eval=dict(row, **r), polygon=verts.tolist(), direction_line=None if dline is None else dline.tolist()),
              open(f.with_name(f.name.split("-SP")[0] + "_summary.json"), "w"), indent=1, default=float)
    row.update(r); row["secs"] = round(time.time() - t0, 1)
    return row, r


def fmt_row(r):
    g = lambda v, f=".0f": "nan" if v is None else format(v, f)
    if "error" in r:
        return f"{r['case']}: ERROR {r['error']}"
    if r.get("n_points") is None:
        s = f"{r['case']}: scan only"
    else:
        diff = None if r.get("wwnd_median") is None or r.get("med_wwnd_off") is None else r["wwnd_median"] - r["med_wwnd_off"]
        s = (f"{r['case']}: box {r['box_source']}, SAM {r['sam_score']:.2f} IoU {g(r.get('iou'), '.2f')} area auto/official {g(r.get('auto_area'))}/{g(r.get('official_area'))}"
             f" | dir {r.get('direction')} az auto {g(r.get('az_auto'))} official {g(r.get('az_official'))}"
             f" | {r['n_points']} pts: W/Wnd {r['n_wwnd']} med {g(r.get('wwnd_median'))}, NoWnd {r['n_nownd']} med {g(r.get('nownd_median'))}"
             f" | official W/Wnd med {g(r.get('med_wwnd_off'))} diff {g(diff, '+.0f')}, NoWnd med {g(r.get('med_nownd_off'))}"
             f" | NN pairs {r.get('n_pairs_wwnd')} bias {g(r.get('nn_bias_wwnd'), '+.0f')} MAE {g(r.get('nn_mae_wwnd'))}")
    if r.get("scan_regions") is not None:
        s += f" | scan: {r['scan_elevated_cells']} elevated cells, {r['scan_regions']} regions ({r['scan_secs']} s)"
    return s + f" | {r['secs']} s"


def batch_summary(rows):
    ok = [r for r in rows if r.get("iou") is not None]
    med = lambda a: float(np.nanmedian(a)) if len(a) else float("nan")
    print(f"\n== {len(rows)} cases; evaluated {len(ok)}; SAM polygon IoU median {med([r['iou'] for r in ok]):.2f}, > 0.3 in {sum(r['iou'] > 0.3 for r in ok)}, < 0.2 in {sum(r['iou'] < 0.2 for r in ok)}")
    for name, sel in (("all", ok), ("IoU >= 0.2", [r for r in ok if r["iou"] >= 0.2])):
        d = [r for r in sel if r.get("wwnd_median") is not None and r.get("med_wwnd_off") is not None]
        if not d:
            continue
        dd = np.array([r["wwnd_median"] - r["med_wwnd_off"] for r in d])
        print(f"   [{name}, {len(d)} cases] plume median W/Wnd (auto - official): median {np.median(dd):+.0f} m, MAD {np.median(np.abs(dd - np.median(dd))):.0f} m, "
              f"|d| <= 250 m {int((np.abs(dd) <= 250).sum())}, <= 500 m {int((np.abs(dd) <= 500).sum())}, max |d| {np.abs(dd).max():.0f} m; "
              f"NoWnd median diff {med([r['nownd_median'] - r['med_nownd_off'] for r in d if r.get('nownd_median') is not None]):+.0f} m")
        print(f"       nearest-neighbour W/Wnd: per-case MAE median {med([r['nn_mae_wwnd'] for r in d if r.get('nn_mae_wwnd') is not None]):.0f} m, "
              f"within +-250 m {100 * med([r['nn_w250_wwnd'] for r in d if r.get('nn_w250_wwnd') is not None]):.0f}%; "
              f"W/Wnd yield auto/official median {100 * med([r['n_wwnd'] / max(r['n_wwnd_off'], 1) for r in d]):.0f}%")
    az = [r for r in ok if r.get("az_auto") is not None and r.get("az_official") is not None]
    if az:
        dd = [abs((r["az_auto"] - r["az_official"] + 180) % 360 - 180) for r in az]
        print(f"   direction: |auto - official| within 15/30 deg: {sum(x <= 15 for x in dd)}/{sum(x <= 30 for x in dd)} of {len(dd)} (median {med(dd):.0f} deg); "
              + " ".join(f"{v}={sum(str(r.get('direction', '')).startswith(v) for r in ok)}" for v in ("era5", "official", "none")))
    sc = [r for r in rows if r.get("scan_regions") is not None]
    if sc:
        print(f"   scan: elevated cells median {med([r['scan_elevated_cells'] for r in sc]):.0f}, regions median {med([r['scan_regions'] for r in sc]):.0f}, {med([r['scan_secs'] for r in sc]):.0f} s per block")


def auto_summary(rows, tau_min=None, verbose=True):
    """Chain v2 over blocks with official records: detection recall / precision (IoU > 0.3), the case's own
    plume, and for the matched plumes the direction and the heights (automatic - official).  tau_min keeps the
    detections with a stage-2 score above it (the list is cut after non-maximum suppression, which is run on
    the same ordering, so this equals running the chain with that threshold)."""
    ok = [r for r in rows if "error" not in r and r.get("dets") is not None]
    det = [d for r in ok for d in r["dets"] if "error" not in d and (tau_min is None or d["s2"] > tau_min)]
    good = [d for d in det if d.get("iou") is not None and d["iou"] > 0.3]
    n_off = sum(r["n_official"] for r in ok if r.get("n_official") is not None)
    off_det = sum(len({d["matched"] for d in r["dets"] if "error" not in d and d.get("iou") is not None and d["iou"] > 0.3 and (tau_min is None or d["s2"] > tau_min)})
                  for r in ok if r.get("n_official") is not None)
    scored = [r for r in ok if r.get("n_official") is not None]
    res = dict(blocks=len(ok), scored_blocks=len(scored), official=n_off, official_detected=off_det, detections=len(det), detections_correct=len(good),
               case_detected=sum(bool(r.get("case_detected")) for r in scored), good_exists=sum(bool(r.get("good_exists")) for r in scored),
               s1_topk=sum(bool(r.get("s1_topk_has_good")) for r in scored), secs=float(np.median([r["secs"] for r in ok])) if ok else None)
    if verbose:
        print(f"\n== {len(ok)} blocks" + (f" (stage-2 > {tau_min:.2f})" if tau_min is not None else "") + f": official plumes {n_off}, detected {off_det} ({100 * off_det / max(n_off, 1):.0f}%) | "
              f"automatic plumes {len(det)}, matching an official one {len(good)} ({100 * len(good) / max(len(det), 1):.0f}%) | "
              f"the case's own plume detected in {res['case_detected']}/{len(scored)} | a good candidate existed in {res['good_exists']}, in the stage-1 top-k {res['s1_topk']} | "
              f"secs per block median {res['secs']:.0f}")
    d = [x for x in good if x.get("wwnd_median") is not None and x.get("med_wwnd_off") is not None]
    if d:
        dd = np.array([x["wwnd_median"] - x["med_wwnd_off"] for x in d])
        med = lambda a: float(np.nanmedian(a)) if len(a) else float("nan")
        mae = [x["nn_mae_wwnd"] for x in d if x.get("nn_mae_wwnd") is not None]; w250 = [x["nn_w250_wwnd"] for x in d if x.get("nn_w250_wwnd") is not None]
        az = [abs((x["az_axis"] - x["az_official"] + 180) % 360 - 180) for x in d if x.get("az_official") is not None]
        res.update(n_height=len(d), bias=float(np.median(dd)), mad=float(np.median(np.abs(dd - np.median(dd)))), within250=int((np.abs(dd) <= 250).sum()),
                    within500=int((np.abs(dd) <= 500).sum()), nn_mae=med(mae) if mae else None, nn_w250=med(w250) if w250 else None,
                    az15=int(sum(x <= 15 for x in az)), az30=int(sum(x <= 30 for x in az)), n_az=len(az))
        if verbose:
            print(f"   heights of the {len(d)} matched plumes with wind-corrected points: plume median W/Wnd (auto - official) median {res['bias']:+.0f} m, "
                  f"MAD {res['mad']:.0f} m, |d| <= 250 m {res['within250']}, <= 500 m {res['within500']}; nearest-neighbour MAE median {res['nn_mae']:.0f} m, "
                  f"within +-250 m {100 * res['nn_w250']:.0f}%; direction (polygon axis) within 15/30 deg {res['az15']}/{res['az30']} of {len(az)}")
    return res


def main():
    ap = sys.argv[1:]
    get = lambda k, d=None: ap[ap.index(k) + 1] if k in ap else d
    if "--auto" in ap:                                       # chain v2: fire-driven, fully automatic
        import verifier as V
        import firepoints as F
        tag = get("--tag", "auto2")
        model = V.load(get("--model") or V.MODEL)
        tau = float(get("--tau")) if get("--tau") else None
        jobs = []
        if "--all" in ap:
            jobs = [(c, c[1:7], int(c.split("-B")[1])) for c in sorted(d.name for d in (ROOT / "results").iterdir()
                                                                       if re.fullmatch(r"O\d{6}-B\d+", d.name) and (d / "compare_SPWB.json").exists())]
        elif get("--case"):
            c = get("--case"); jobs = [(c, c[1:7], int(re.search(r"-B(\d+)", Path(c).stem if Path(c).exists() else c).group(1)))]
        else:
            jobs = [(None, get("--orbit"), int(get("--block")))]
        fmod = F.load_for_dates(sorted({F.date_of(F.orbit_time_min(o, b)) for _c, o, b in jobs}), "MODIS")
        rows = []
        rows = []
        for case, orbit, blk in jobs:
            row, _d = auto_block(case, orbit, blk, tag=tag, model=model, fmod=fmod, tau=tau)
            rows.append(row)
            if "error" in row:
                print(f"{row['case']}: ERROR {row['error']} ({row['secs']} s)", flush=True)
            else:
                print(f"{row['case']}: {row['n_fires']} fires ({row['fire_sat']}), {row['n_cands']} candidates, {row['n_det']} plumes above {row['tau']:.2f}" + (
                    f" | official {row['n_official']}: detected {row['n_official_detected']}, correct detections {row['n_det_correct']}, case's own {'yes' if row.get('case_detected') else 'NO'}"
                    f" (good candidate {'yes' if row.get('good_exists') else 'no'}, in top-k {'yes' if row.get('s1_topk_has_good') else 'no'})" if case else "") + f" | {row['secs']} s", flush=True)
                for d in row["dets"]:
                    if "error" in d:
                        print(f"     #{d['rank']}: ERROR {d['error']}"); continue
                    g = lambda v, f=".0f": "nan" if v is None else format(v, f)
                    print(f"     #{d['rank']}: s2 {d['s2']:.2f} area {d['area_km2']:.0f} km2" + (f" IoU {d['iou']:.2f} ({'case' if d.get('matched_case') else d.get('matched')})" if d.get("iou") is not None else "")
                          + f" | az {d['az_axis']:.0f}" + (f" (official {d['az_official']:.0f})" if d.get("az_official") is not None else "")
                          + f" | {d['n_points']} pts: W/Wnd {d['n_wwnd']} med {g(d['wwnd_median'])}, NoWnd {d['n_nownd']} med {g(d['nownd_median'])}"
                          + (f" | official med {g(d.get('med_wwnd_off'))} diff {g(None if d.get('wwnd_median') is None or d.get('med_wwnd_off') is None else d['wwnd_median'] - d['med_wwnd_off'], '+.0f')}, NN MAE {g(d.get('nn_mae_wwnd'))}" if d.get("med_wwnd_off") is not None else ""), flush=True)
            json.dump(rows, open(OUT / f"batch_{tag}.json", "w"), indent=1, default=float)
        if len(rows) > 1:
            auto_summary(rows, tau_min=tau if tau is not None else None)
        return
    direction, tag = get("--direction", "era5"), get("--tag", "auto")
    scan, step = "--scan" in ap, int(get("--step", 16))
    box = tuple(int(v) for v in get("--box").split(",")) if get("--box") else None
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    if "--all" in ap:
        jobs = [(c, c[1:7], int(c.split("-B")[1])) for c in sorted(d.name for d in (ROOT / "results").iterdir()
                                                                   if re.fullmatch(r"O\d{6}-B\d+", d.name) and (d / "compare_SPWB.json").exists())]
    elif get("--case"):
        c = get("--case"); jobs = [(c, c[1:7], int(c.split("-B")[1]))]
    else:
        jobs = [(None, get("--orbit"), int(get("--block")))]
    rows = []
    for case, orbit, blk in jobs:
        row, _res = one_case(case, orbit, blk, box, direction, tag, scan, step)
        rows.append(row); print(fmt_row(row), flush=True)
        json.dump(rows, open(OUT / f"batch_{tag}.json", "w"), indent=1, default=float)
    if len(rows) > 1:
        batch_summary(rows)


if __name__ == "__main__":
    main()
