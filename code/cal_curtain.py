#!/usr/bin/env python3
"""One (granule, block) pair of a profile-level blind test as a case figure: left the block's true colour (contrast
stretched) with every lidar profile coloured by what CALIOP saw, the chain's detections and the fires of the day;
right the lidar curtain along the block (altitude against distance along the track): every aerosol layer shaded by
its colour, clouds, the surface, and the chain's points with a wind-corrected height within 5 km of the track.

usage: python cal_curtain.py --table results_auto/calipso_blind_chosen_1718_b10.csv --orbit 098338 --blk 34 [--granule CAL_...hdf] [--fires]
"""
import argparse
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402
import calipso_orbits as O  # noqa: E402
import firepoints as F  # noqa: E402
import terra_blocks as T  # noqa: E402
from cal_gallery import COLOUR, stretch  # noqa: E402
from product_validate_strip import load_product  # noqa: E402

A = PATHS.OUT
RGB = PATHS.CHAIN_HOME / "det/rgb"
AER = {3: (0.85, 0.15, 0.15), 6: (0.85, 0.15, 0.15), 5: (0.95, 0.55, 0.1), 1: (0.5, 0.5, 0.5), 2: (0.5, 0.5, 0.5), 4: (0.5, 0.5, 0.5), 7: (0.5, 0.5, 0.5)}   # CALIOP aerosol subtypes: 3 smoke, 6 elevated smoke, 5 polluted dust


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orbit", required=True); ap.add_argument("--blk", type=int, required=True); ap.add_argument("--granule", default=None, help="the granule of the pair (the first of the block if several)")
    ap.add_argument("--table", required=True, help="profile table of calipso_blind.py (its points table of the same stem is read too)"); ap.add_argument("--points", default=None); ap.add_argument("--tags", default="v2,nb,v2c,nbc,cal", help="product tags whose rows are looked up (the chain was run on the lidar-chosen blocks under tag cal)")
    ap.add_argument("--max-dist", type=float, default=5.0); ap.add_argument("--fires", action="store_true", help="MODIS fires within 3 h of the block"); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    P = pd.read_csv(a.table, dtype={"orbit": str})
    p = P[(P.orbit == a.orbit) & (P.blk == a.blk)]
    if a.granule:
        p = p[p.granule == a.granule]
    g = p.granule.iloc[0]; p = p[p.granule == g].sort_values("profile")
    pts = pd.read_csv(a.points or Path(a.table).with_name(Path(a.table).stem + "_points.csv"), dtype={"orbit": str})
    pts = pts[(pts.orbit == a.orbit) & (pts.blk == a.blk) & (pts.granule == g) & np.isfinite(pts.w)]
    d = pickle.load(open(A / "calipso_gran" / (Path(g).stem + ".pkl"), "rb"))
    rows = load_product(a.tags); r = rows.get((a.orbit, a.blk))
    rgb = np.load(RGB / f"O{a.orbit}_B{a.blk:03d}.npy")
    W, H = 1024, 256; k = W / 2048
    im = cv2.resize(stretch(rgb), (W, H), interpolation=cv2.INTER_AREA).copy()
    for x in p.itertuples():
        cv2.circle(im, (int(x.samp * k), int(x.line * k)), 4, COLOUR[x.cls], -1, cv2.LINE_AA)
    dets = []
    if r:
        for x in r["dets"]:
            if "error" in x or x.get("s2", 0) < 0.5:
                continue
            v = np.asarray(r["polygons"][int(x["rank"]) - 1], float)[:, :2]
            cv2.polylines(im, [np.round(v * k).astype(int)], True, (255, 255, 0), 2, cv2.LINE_AA); dets.append(x)
    nf = 0
    if a.fires and r:
        t0 = F.orbit_time_min(a.orbit, a.blk)
        fr = F.load_for_dates([F.date_of(t0)], "MODIS")
        fr = fr[(fr.t - t0).abs() <= 180]
        for x in fr.itertuples():
            o = T.locate(int(a.orbit), x.lat, x.lon)
            if o is None or o["blk"] != a.blk or not o["in_swath"]:
                continue
            cv2.drawMarker(im, (int(o["samp"] * k), int(o["line"] * k)), (255, 0, 255), cv2.MARKER_CROSS, 9, 2); nf += 1
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[2.05, 1]))
    ax1.imshow(im); ax1.set_xticks([]); ax1.set_yticks([])         # the array is RGB throughout (PIL stretch, RGB colours)
    ax1.set_title(f"O{a.orbit} B{a.blk:03d}  {T.utc(F.orbit_time_min(a.orbit, a.blk))[:16]} UTC | {len(dets)} chain detections (yellow), {nf} fires within 3 h (magenta)\nlidar profiles: red smoke, orange other aerosol, yellow thin, blue cloud only, green clear", fontsize=9)
    x0 = p.profile.min(); xs = (p.profile.to_numpy() - x0) * 5.0                      # km along the track (5 km product)
    for i, j in enumerate(p.profile):
        for L in d["lay"][j]:
            c = {"aer": AER.get(L["sub"], (0.5, 0.5, 0.5)), "strat": AER.get(L["sub"], (0.5, 0.5, 0.5)), "cloud": (0.75, 0.85, 1.0), "surface": (0.55, 0.35, 0.15)}[L["kind"]]
            if L["kind"] == "surface":
                ax2.plot([xs[i] - 2.5, xs[i] + 2.5], [L["top"]] * 2, color=c, lw=2)
            elif np.isfinite(L["base"]) and np.isfinite(L["top"]):
                ax2.add_patch(Rectangle((xs[i] - 2.5, L["base"]), 5, max(L["top"] - L["base"], 0.02), facecolor=c, edgecolor="none", alpha=0.85 if L["kind"] in ("aer", "strat") else 0.6))
    for src, col, mk in (("automatic", "red", "x"), ("official", "blue", "o")):
        q = pts[pts.src == src]
        if len(q):
            xp = np.array([xs[int(np.argmin(np.abs(p.profile.to_numpy() - j)))] for j in q.profile]) + 2.5 * q.dist.to_numpy() / a.max_dist
            ax2.scatter(xp, q.w, c=col, marker=mk, s=28 if src == "automatic" else 16, label=f"{'chain' if src == 'automatic' else 'MINX'} points within {a.max_dist:g} km ({len(q)})", zorder=5)
    top = max([L["top"] for j in p.profile for L in d["lay"][j] if np.isfinite(L.get("top", np.nan))] + [pts.w.max() if len(pts) else 0]) + 0.7
    ax2.set_xlim(xs[0] - 5, xs[-1] + 5); ax2.set_ylim(0, top); ax2.set_xlabel("km along the CALIPSO track"); ax2.set_ylabel("km above sea level")
    ax2.set_title(f"CALIOP {g[35:47]} (Terra +{p.gap_min.median():.0f} min): aerosol layers red = smoke, orange = polluted dust, grey = other; clouds blue\nsurface brown", fontsize=9)
    ax2.legend(fontsize=8, loc="upper left"); ax2.grid(alpha=0.25)
    out = a.out or str(A / "cal_gallery" / f"curtain_O{a.orbit}_B{a.blk:03d}_{g[35:47]}.png")
    fig.tight_layout(); fig.savefig(out, dpi=110); print(f"{out} | {len(p)} profiles ({int((p.cls == 'smoke').sum())} smoke), {len(dets)} detections, {nf} fires, {len(pts)} points")
    for i, j in enumerate(p.profile):
        q = pts[pts.profile == j]
        if q.size or p.cls.iloc[i] in ("smoke", "other aerosol"):
            print(f"   km {xs[i]:6.0f} | {p.cls.iloc[i]:13s} | layers: " + "; ".join(f"{L['kind']} {L['base']:.2f}-{L['top']:.2f} sub {L['sub']} load {L['load']:.2f}" for L in d["lay"][j] if L["kind"] != "surface") + (" | surface %.2f" % [L["top"] for L in d["lay"][j] if L["kind"] == "surface"][0] if any(L["kind"] == "surface" for L in d["lay"][j]) else "")
                        + ("" if not q.size else " | chain W (m): " + ", ".join(f"{1000 * w:.0f} at {dd:.1f} km" for w, dd in zip(q.w, q.dist))))


if __name__ == "__main__":
    main()
