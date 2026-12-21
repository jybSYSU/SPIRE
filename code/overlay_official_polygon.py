#!/usr/bin/env python3
"""Overlay the official MINX polygon + direction line of one plume on
  (a) a true-colour crop built from the L1B2 HDF (An camera), and
  (b) a screenshot of the MINX imagery window. The screenshot is located in
      image coordinates by template-matching it against the red band of the
      camera that is on display, so the overlay lands where the user sees it.

usage: overlay_official_polygon.py <official Plumes_*.txt> <camera on display> \
                                   <screenshot.png> <out_prefix>

MINX "Samp" indexes the 2048-sample (across-track) axis, "Line" the 512-line
(within-block, along-track) axis; both are 275 m (verified by fitting the
lon/lat columns of the official file: 3.64 units/km, rms 0.04-0.12 units).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths as PATHS  # noqa: E402
import json
import re
import sys

import cv2
import numpy as np
from PIL import Image
from pyhdf.SD import SDC, SD

TERRAIN = str(PATHS.TERRAIN)
ORBIT, PATH, VER = "093285", "P139", "F03_0024"
FILL = 65515
NLINE = 512  # lines per block


# ---------------------------------------------------------------- official file
def parse_official(path):
    pts, sec = [], None
    header = {}
    for line in open(path):
        if line.startswith("POLYGON"):
            sec = "P"; continue
        if line.startswith("DIRECTION"):
            sec = "D"; continue
        if line.startswith("RESULTS"):
            break
        if ":" in line and sec is None:
            k, v = line.split(":", 1)
            header.setdefault(k.strip(), []).append(v.strip())
        t = line.split()
        if sec and len(t) == 6 and t[0].isdigit():
            pts.append((sec, float(t[1]), float(t[2]), int(t[3]), int(t[4]), int(t[5])))
    poly = [p[1:] for p in pts if p[0] == "P"]
    direc = [p[1:] for p in pts if p[0] == "D"]
    return header, poly, direc


# ---------------------------------------------------------------- HDF reading
def read_band(cam, band, blk_beg, blk_end):
    """Return (nblk*512, 2048) float radiance with NaN for fill / poor RDQI."""
    return read_band_file(f"{TERRAIN}/MISR_AM1_GRP_TERRAIN_GM_{PATH}_O{ORBIT}_{cam}_{VER}.hdf", band, blk_beg, blk_end)


def read_band_file(path, band, blk_beg, blk_end):
    """read_band for any L1B2 GRP_TERRAIN file (blocks numbered from 1; record b lives at index b-1)."""
    sd = SD(path, SDC.READ)
    try:
        sds = sd.select(f"{band} Radiance/RDQI")
        try:
            shape = sds.info()[2]
            raw = np.asarray(sds.get(start=(blk_beg - 1, 0, 0),
                                     count=(blk_end - blk_beg + 1, shape[1], shape[2])))
        finally:
            sds.endaccess()
    finally:
        sd.end()
    raw = raw.astype(np.uint16)
    good = (raw != FILL) & ((raw & 3) <= 1)
    out = np.where(good, (raw >> 2).astype(np.float32), np.nan)
    return out.reshape(-1, shape[2])


def stretch(arr, lo=1.0, hi=99.0):
    a = arr[np.isfinite(arr)]
    if a.size == 0:
        return np.zeros(arr.shape, np.uint8)
    v0, v1 = np.percentile(a, [lo, hi])
    x = np.clip((np.nan_to_num(arr, nan=v0) - v0) / max(v1 - v0, 1e-6), 0, 1)
    return (255 * x).astype(np.uint8)


# ---------------------------------------------------------------- matching
def to_gray_u8(rgb):
    g = cv2.cvtColor(np.ascontiguousarray(rgb[:, :, :3].astype(np.float32)), cv2.COLOR_RGB2GRAY)
    v0, v1 = np.percentile(g, [1, 99])
    return (255 * np.clip((g - v0) / max(v1 - v0, 1e-6), 0, 1)).astype(np.uint8)


def find_viewport(shot):
    """Image area inside the MINX window, bounded by the Motif draw-widget frame:
    a 103-grey shadow on the top/left and a 227-grey highlight on the bottom/right."""
    h, w = shot.shape[:2]
    c = shot[:, :, :3].astype(int)
    # Motif shadows/highlights: 103/227 on the desktop, 106/228 on the Xephyr display
    dark = np.all((c >= 98) & (c <= 110), axis=2)
    lite = np.all((c >= 224) & (c <= 232), axis=2)
    cd, cl = np.where(dark.sum(axis=0) > 0.6 * h)[0], np.where(lite.sum(axis=0) > 0.6 * h)[0]
    rd, rl = np.where(dark.sum(axis=1) > 0.6 * w)[0], np.where(lite.sum(axis=1) > 0.6 * w)[0]
    x0 = cd[cd < w // 2].max() + 1            # first image column (after 103 shadow)
    x1 = cl.min() - 1 if cl.size else w - 1   # last image column (before 227 highlight)
    y0 = rd[rd < h // 2].max() + 1            # first image row
    rl_lo = rl[rl > h // 2]
    y1 = rl_lo.min() - 1 if rl_lo.size else h - 1  # window may be clipped by the screen edge
    return x0, x1, y0, y1


def grad_u8(u8):
    g = cv2.GaussianBlur(u8, (0, 0), 1.2).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    m = cv2.magnitude(gx, gy)
    return (255 * np.clip(m / max(np.percentile(m, 99.5), 1e-6), 0, 1)).astype(np.uint8)


def ncc(image_u8, templ_u8):
    """Best TM_CCOEFF_NORMED location/score of templ inside image."""
    if templ_u8.shape[0] > image_u8.shape[0] or templ_u8.shape[1] > image_u8.shape[1]:
        return -1.0, 0, 0
    r = cv2.matchTemplate(image_u8, templ_u8, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(r)
    return float(score), loc[1], loc[0]  # (score, row, col)


def prep_pair(img_f, view_f):
    """Two representations used for matching: stretched intensity and gradient magnitude."""
    i8, v8 = stretch(img_f), stretch(view_f)
    return (i8, v8), (grad_u8(i8), grad_u8(v8))


def match(img_f, view, x0, y0, margin=40, coarse_step=0.025):
    """Find zoom z and offset so that view pixel (X, Y) shows image pixel
    samp = px + (X - x0 - margin)/z, line = py + (Y - y0 - margin)/z.
    view is grey (float, NaN-free); img_f is the red band with NaN for fill."""
    view_f = view[margin:-margin, margin:-margin]
    d = 2  # coarse search at half resolution
    img_d = cv2.resize(img_f, (img_f.shape[1] // d, img_f.shape[0] // d), interpolation=cv2.INTER_AREA)
    view_d = cv2.resize(view_f, (view_f.shape[1] // d, view_f.shape[0] // d), interpolation=cv2.INTER_AREA)
    (img_i, view_i), (img_g, view_g) = prep_pair(img_d, np.nan_to_num(view_d, nan=np.nanmedian(view_d)))
    best = (-1.0, None, None, None)
    scales = np.round(np.arange(0.80, 2.0001, coarse_step), 4)
    for z in scales:
        h = max(16, int(round(view_d.shape[0] / z))); w = max(16, int(round(view_d.shape[1] / z)))
        for src, img in ((view_i, img_i), (view_g, img_g)):
            templ = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA)
            s, r, c = ncc(img, templ)
            if s > best[0]:
                best = (s, z, r * d, c * d)
    score, z, py, px = best
    # refine at full resolution
    (img_i, view_i), (img_g, view_g) = prep_pair(img_f, np.nan_to_num(view_f, nan=np.nanmedian(view_f)))
    best = (-1.0, None, None, None)
    for zz in np.round(np.arange(max(0.75, z - 0.04), z + 0.0401, 0.0025), 4):
        h = max(16, int(round(view_f.shape[0] / zz))); w = max(16, int(round(view_f.shape[1] / zz)))
        for src, img in ((view_i, img_i), (view_g, img_g)):
            templ = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA)
            s, r, c = ncc(img, templ)
            if s > best[0]:
                best = (s, zz, r, c)
    score, z, py, px = best
    return {"ncc": round(float(score), 3), "zoom": float(z), "px": int(px), "py": int(py),
            "x0": int(x0 + margin), "y0": int(y0 + margin)}


def refine_block(disp, view, m, cx, cy, half=(150, 260), search=(90, 14)):
    """Re-match one block of the image against the screenshot around (cx, cy) (window px).

    MINX lays the blocks out staggered: each block is shifted cross-track by
    BlkPixOffset[block] so that the swath edge is continuous (GetBlockShifts in
    MINX.pro; offsets are multiples of 64 samples), while the "Samp" it writes
    out is the un-shifted file column (WndwCrdToMisrCrd: MisrSamp = WndwX -
    BlkPixOffset).  The global match() therefore fits the majority of the view
    but can be a whole stagger (64 px) off for a single block, so the block
    holding the plume is re-matched locally.  Returns a copy of m with px/py of
    that block."""
    vx0m, vy0m = m["x0"] - 40, m["y0"] - 40          # margin used by match()
    hh, hw = half
    sx, sy = search
    z = m["zoom"]
    view_f = np.nan_to_num(view, nan=np.nanmedian(view))
    (img_i, view_i), (img_g, view_g) = prep_pair(disp, view_f)
    # template = screenshot around the expected position (which may be off by the stagger)
    t_r0, t_c0 = int(round(cy - vy0m - hh)), int(round(cx - vx0m - hw))
    t_r0, t_c0 = max(t_r0, 0), max(t_c0, 0)
    t_r1, t_c1 = min(t_r0 + 2 * hh, view.shape[0]), min(t_c0 + 2 * hw, view.shape[1])
    r_e = m["py"] + (t_r0 - 40) / z
    c_e = m["px"] + (t_c0 - 40) / z
    s_r0, s_c0 = int(round(r_e)) - sy, int(round(c_e)) - sx
    s_r1 = s_r0 + (t_r1 - t_r0) + 2 * sy
    s_c1 = s_c0 + (t_c1 - t_c0) + 2 * sx
    s_r0, s_c0 = max(s_r0, 0), max(s_c0, 0)
    s_r1, s_c1 = min(s_r1, disp.shape[0]), min(s_c1, disp.shape[1])
    best = (-1.0, 0, 0)
    for src, img in ((view_g, img_g), (view_i, img_i)):
        tpl = src[t_r0:t_r1, t_c0:t_c1]
        s, r, c = ncc(img[s_r0:s_r1, s_c0:s_c1], tpl)
        if s > best[0]:
            best = (s, r + s_r0, c + s_c0)
    score, r_a, c_a = best
    mb = dict(m)
    mb.update(ncc=round(float(score), 3), px=float(c_a - (t_c0 - 40) / z), py=float(r_a - (t_r0 - 40) / z),
              dcol=round(float(c_a - c_e), 1), drow=round(float(r_a - r_e), 1))
    return mb


def to_screen(m, blk, samp, line, blk_beg):
    X = m["x0"] + m["zoom"] * (samp - m["px"])
    Y = m["y0"] + m["zoom"] * (line + (blk - blk_beg) * NLINE - m["py"])
    return X, Y


# ---------------------------------------------------------------- main
def main():
    official, cam, shot_path, out_prefix = sys.argv[1:5]
    blk_beg, blk_end = 39, 41
    header, poly, direc = parse_official(official)
    name = re.search(r"(O\d+-B\d+-SPW[BR]\d+)", official).group(1)
    blk = poly[0][2]
    samp = np.array([p[3] for p in poly], float); line = np.array([p[4] for p in poly], float)
    dsamp = np.array([p[3] for p in direc], float); dline = np.array([p[4] for p in direc], float)

    # (b) screenshot matching against the displayed camera
    shot = np.asarray(Image.open(shot_path).convert("RGB"))
    vx0, vx1, vy0, vy1 = find_viewport(shot)
    view = to_gray_u8(shot[vy0:vy1 + 1, vx0:vx1 + 1]).astype(np.float32)
    print(f"viewport in screenshot: x {vx0}-{vx1}, y {vy0}-{vy1}  (image area {view.shape[1]}x{view.shape[0]})")
    disp = read_band(cam, "Red", blk_beg, blk_end)
    m = match(disp, view, vx0, vy0)
    print("mapping screenshot -> image (whole view):", json.dumps(m))
    blocks = {p[2] for p in poly} | {p[2] for p in direc}
    if len(blocks) != 1:
        print(f"WARNING: plume spans blocks {sorted(blocks)}; only block {blk} is re-matched")
    X, Y = to_screen(m, blk, samp, line, blk_beg)
    dX, dY = to_screen(m, blk, dsamp, dline, blk_beg)
    m_blk = refine_block(disp, view, m, (X.min() + X.max()) / 2, (Y.min() + Y.max()) / 2)
    print(f"block {blk} re-matched locally: ncc {m_blk['ncc']}, shift vs whole view "
          f"dcol {m_blk['dcol']:+.1f}, drow {m_blk['drow']:+.1f} px")
    X, Y = to_screen(m_blk, blk, samp, line, blk_beg)
    dX, dY = to_screen(m_blk, blk, dsamp, dline, blk_beg)

    # (a) true colour crop from the An camera
    an = {b: read_band("AN", b, blk, blk) for b in ("Red", "Green", "Blue")}
    pad = 110
    s0, s1 = int(samp.min()) - pad, int(samp.max()) + pad
    l0, l1 = int(line.min()) - pad, int(line.max()) + pad
    rgb = np.dstack([stretch(an[b][l0:l1, s0:s1]) for b in ("Red", "Green", "Blue")])
    Image.fromarray(rgb).save(out_prefix + "_an_truecolor_raw.png")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon, Rectangle

    def draw_poly(ax, xs, ys, dxs, dys, lw=1.6, ms=4, fs=7, numbers=True):
        ax.add_patch(MplPolygon(np.column_stack([xs, ys]), closed=True, fill=False, ec="magenta", lw=lw))
        ax.plot(xs, ys, "o", mfc="none", mec="magenta", mew=lw, ms=ms)
        ax.plot(dxs, dys, "-", color="cyan", lw=lw)
        ax.plot(dxs, dys, "v", color="cyan", ms=ms + 1)
        ax.plot(xs[0], ys[0], "*", color="yellow", mec="k", ms=ms * 3.2, mew=0.6)
        if numbers:
            kk = pe.withStroke(linewidth=2, foreground="k")
            cx0, cy0 = xs[:-1].mean(), ys[:-1].mean()
            for i, (x, y) in enumerate(zip(xs[:-1], ys[:-1]), 1):   # polygon numbers outside the outline
                dx, dy = x - cx0, y - cy0
                n = max((dx ** 2 + dy ** 2) ** 0.5, 1e-6)
                ax.annotate(str(i), (x, y), xytext=(11 * dx / n, 11 * dy / n), textcoords="offset points",
                            color="yellow", fontsize=fs, fontweight="bold", path_effects=[kk],
                            ha="center", va="center")
            for i, (x, y) in enumerate(zip(dxs[1:], dys[1:]), 2):   # direction numbers below the line
                ax.annotate(f"d{i}", (x, y), xytext=(0, 13), textcoords="offset points",
                            color="cyan", fontsize=fs, fontweight="bold", path_effects=[kk],
                            ha="center", va="center")

    # figure 1: HDF true colour crop
    fig, ax = plt.subplots(figsize=(9, 7), dpi=130)
    ax.imshow(rgb, extent=(s0 - 0.5, s1 - 0.5, l1 - 0.5, l0 - 0.5), interpolation="nearest")
    draw_poly(ax, samp, line, dsamp, dline)
    ax.set_xlim(s0, s1); ax.set_ylim(l1, l0)
    ax.set_xlabel("Samp (across-track, 275 m)"); ax.set_ylabel(f"Line in block {blk}")
    med = header.get("Median ht (m > fire)", ["?"])[0]
    ax.set_title(f"Official MINX digitising of {name} on An true colour\n"
                 f"magenta = polygon (star = first point), cyan = direction line; median height: {med}",
                 fontsize=9.5)
    fig.tight_layout(); fig.savefig(out_prefix + "_an_truecolor.png"); plt.close(fig)

    # figure 2: screenshot + overlay, full window and zoom on the plume
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.2), dpi=110)
    ax = axes[0]
    ax.imshow(shot); ax.set_xlim(0, shot.shape[1]); ax.set_ylim(shot.shape[0], 0)
    draw_poly(ax, X, Y, dX, dY, lw=1.4, ms=4, fs=8, numbers=False)
    ax.set_title(f"MINX window (camera {cam}) with official polygon of {name} overlaid\n"
                 f"match: ncc {m['ncc']}, zoom {m['zoom']:.3f}", fontsize=9.5)
    ax.set_xlabel("screenshot x (px)"); ax.set_ylabel("screenshot y (px)")
    ax = axes[1]
    cx, cy = (X.min() + X.max()) / 2, (Y.min() + Y.max()) / 2
    hw = max(X.max() - X.min(), (Y.max() - Y.min()) * 1.9) / 2 + 90
    hh = hw / 1.9
    ax.imshow(shot); ax.set_xlim(cx - hw, cx + hw); ax.set_ylim(cy + hh, cy - hh)
    draw_poly(ax, X, Y, dX, dY, lw=1.6, ms=5, fs=9)
    ax.set_title("zoom of the left panel", fontsize=9.5)
    fig.tight_layout(); fig.savefig(out_prefix + "_on_screen.png"); plt.close(fig)

    # figure 3: click guide = where in the window + a large zoom of the screenshot around the plume
    # (tall layout: fits the empty left part of a 3440x1440 desktop, left of the MINX window)
    fig = plt.figure(figsize=(10.2, 14.6), dpi=100)
    gs = fig.add_gridspec(2, 1, height_ratios=[0.78, 1.0], hspace=0.16)
    ax = fig.add_subplot(gs[0])
    ax.imshow(shot); ax.set_axis_off()
    ax.add_patch(Rectangle((X.min() - 150, Y.min() - 110), X.max() - X.min() + 300, Y.max() - Y.min() + 220,
                           fill=False, ec="red", lw=1.6))
    ax.set_title(f"Whole MINX window (camera {cam}). Red box = zoom below", fontsize=10)
    ax = fig.add_subplot(gs[1])
    ax.imshow(shot); ax.set_xlim(cx - 185, cx + 185); ax.set_ylim(cy + 150, cy - 150); ax.set_axis_off()
    draw_poly(ax, X, Y, dX, dY, lw=2.0, ms=8, fs=17)
    ax.set_title("Click order on the smoke puff (yellow: polygon 1 → 10, then next to 1 to close;  "
                 "cyan d2 → d5: direction line;  then right-click)", fontsize=10)
    fig.savefig(out_prefix + "_click_guide.png", facecolor="white", bbox_inches="tight"); plt.close(fig)

    # report
    print(f"\nofficial {name}: polygon {len(poly)} pts, direction {len(direc)} pts, block {blk}")
    print(" pt   lon      lat     Samp  Line   ->  screen X, Y")
    for i, p in enumerate(poly, 1):
        print(f" {i:>2}  {p[0]:.3f}  {p[1]:.3f}  {p[3]:>4}  {p[4]:>4}   ->  {X[i-1]:7.1f}, {Y[i-1]:7.1f}")
    for i, p in enumerate(direc[1:], 2):
        print(f" d{i}  {p[0]:.3f}  {p[1]:.3f}  {p[3]:>4}  {p[4]:>4}   ->  {dX[i-1]:7.1f}, {dY[i-1]:7.1f}")
    inside = (X.min() > vx0 and X.max() < vx1 and Y.min() > vy0 and Y.max() < vy1)
    print(f"\npolygon fully inside the visible viewport: {inside}")
    print(f"polygon size on screen: {X.max()-X.min():.0f} x {Y.max()-Y.min():.0f} px")
    json.dump({"mapping": m_blk, "mapping_whole_view": m, "block": blk,
               "poly_screen": np.column_stack([X, Y]).round(1).tolist(),
               "dir_screen": np.column_stack([dX, dY]).round(1).tolist()},
              open(out_prefix + "_mapping.json", "w"), indent=1)


if __name__ == "__main__":
    main()
