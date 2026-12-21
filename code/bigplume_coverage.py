#!/usr/bin/env python3
"""Large-plume diagnosis, second pass: where inside an official plume is there signal, and where does the detector see it?

For every official plume >= min-km2 in the listed blocks:
  * raw detector proposals (score > 0.05, no suppression): how much of the official polygon their union covers
    (all / score >= 0.2 / >= 0.5), with what precision, split into the proximal and distal half along the official
    transport direction and into 8 segments along that direction;
  * official digitised points: share with a wind-corrected height, how far along the axis they extend;
  * visibility per segment: deviation of the blurred blue band (and grey) from the ring around that segment
    (3 x ring MAD), so a smoky ring on one side does not hide the other side.
Writes one CSV row per plume and prints summary tables.

usage: python bigplume_coverage.py [--blocks results_auto/bigplume_blocks_v2.txt] [--limit N] [--out results_auto/bigplume_coverage.csv]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402
import autochain as A  # noqa: E402
import det_lib as D  # noqa: E402
from bigplume_diag import mask_of  # noqa: E402

NSEG = 8


def axis_frame(m, direc):
    """centroid, unit axis (from the first to the last direction vertex) and the along-axis coordinate of every pixel."""
    ys, xs = np.where(m); c = np.array([xs.mean(), ys.mean()])
    d = np.asarray(direc)[:, 3:5].astype(float)
    ax = d[-1] - d[0] if len(d) >= 2 else np.array([1.0, 0.0]); ax = ax / max(np.linalg.norm(ax), 1e-6)
    return c, ax, (xs - c[0]) * ax[0] + (ys - c[1]) * ax[1], ys, xs


def seg_stats(img_b, img_g, m, direc, pts_xy):
    """Per-segment (8 bins along the axis, equal pixel count): visibility in blue and grey, official point count."""
    c, ax, proj, ys, xs = axis_frame(m, direc)
    edges = np.quantile(proj, np.linspace(0, 1, NSEG + 1)); seg = np.clip(np.searchsorted(edges, proj, side="right") - 1, 0, NSEG - 1)
    out = dict(vis_b=np.full(NSEG, np.nan), vis_g=np.full(NSEG, np.nan), con_b=np.full(NSEG, np.nan), con_g=np.full(NSEG, np.nan), npts=np.zeros(NSEG, int))
    K3 = np.ones((3, 3), np.uint8); ell = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dil = cv2.dilate(m.astype(np.uint8), K3); ring = (cv2.dilate(dil, ell(41)) > 0) & ~(cv2.dilate(dil, ell(17)) > 0)
    ry, rx = np.where(ring); rproj = (rx - c[0]) * ax[0] + (ry - c[1]) * ax[1]
    b = cv2.GaussianBlur(img_b.astype(np.float32), (0, 0), 4); g = cv2.GaussianBlur(img_g.astype(np.float32), (0, 0), 4)
    for s in range(NSEG):
        inw = seg == s; rw = (rproj >= edges[s]) & (rproj < edges[s + 1])
        if rw.sum() < 30:
            rw = np.abs(rproj - 0.5 * (edges[s] + edges[s + 1])) < np.ptp(edges) / NSEG   # nearest ring pixels if the bin is empty
        if rw.sum() < 10 or inw.sum() < 20:
            continue
        for key, im in (("b", b), ("g", g)):
            rmed = float(np.median(im[ry[rw], rx[rw]])); rmad = float(np.median(np.abs(im[ry[rw], rx[rw]] - rmed))) + 1.0
            con = np.abs(im[ys[inw], xs[inw]] - rmed) / rmad
            out[f"con_{key}"][s] = float(np.median(con)); out[f"vis_{key}"][s] = float((con > 3).mean())
    if len(pts_xy):
        pp = (pts_xy[:, 0] - c[0]) * ax[0] + (pts_xy[:, 1] - c[1]) * ax[1]
        ps = np.clip(np.searchsorted(edges, pp, side="right") - 1, -1, NSEG)
        for s, w in ((s, (ps == s)) for s in range(NSEG)):
            out["npts"][s] = int(w.sum())
    return out, edges, c, ax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", default=str(PATHS.OUT / "bigplume_blocks_v2.txt")); ap.add_argument("--min-km2", type=float, default=1000.0)
    ap.add_argument("--model", default=str(PATHS.WEIGHTS / "det_rcnn_best_v2.pt")); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(PATHS.OUT / "bigplume_coverage.csv"))
    a = ap.parse_args()
    paths = {}
    for month, odir, orbit, blk, kind, path in json.load(open(A.OUT / "library_index.json")):
        paths.setdefault((orbit, int(blk)), path)
    blocks = [tuple(l.split()) for l in open(a.blocks) if l.strip()]
    blocks = [(o, int(b)) for o, b in blocks][:a.limit or None]
    model, ck = D.load_checkpoint(a.model, torch.device("cuda")); model.eval()
    rows = []; t0 = time.time()
    for n, (orbit, blk) in enumerate(blocks, 1):
        try:
            img = np.ascontiguousarray(D.image_of(orbit, blk))
        except Exception as e:
            print("image error", orbit, blk, repr(e)[:80], flush=True); continue
        offs = A.distinct_official(A.block_official(paths[(orbit, blk)], orbit, blk))
        big = [o for o in offs if float(o["head"].get("Area (sq km)", "0") or 0) >= a.min_km2]
        if not big:
            continue
        with torch.inference_mode():
            raw = D.detect_block(model, img, None, score_thr=0.05, max_det=500, nms_iou=1.0)
        rmasks = [d["mask"] > 0 for d in raw]; rscores = np.array([d["score"] for d in raw])
        blue = img[:, :, 2]; grey = img.astype(np.float32).mean(2)
        for o in big:
            m = mask_of(o["poly"]); g = o["g"]
            ious = np.array([A.grid_iou(D.cand_grid(d), g) for d in raw]) if raw else np.zeros(0)
            res = o["res"]; ww = res[:, 10] > -9000
            pts_xy = A.res_local(res, orbit, blk)                       # official points in this block's frame: a row of a neighbouring block carries its line and sample shift
            # keep the ones inside this block
            inb = (pts_xy[:, 0] >= 0) & (pts_xy[:, 0] < 2048) & (pts_xy[:, 1] >= 0) & (pts_xy[:, 1] < 512)
            rec = dict(orbit=orbit, blk=blk, file=Path(o["file"]).name, km2=float(o["head"].get("Area (sq km)", "nan")), area_px=int(m.sum()),
                       best_iou_raw=float(ious.max()) if len(ious) else 0.0, n_pieces=int((ious > 0.1).sum()),
                       n_pts=int(inb.sum()), n_wwnd=int((ww & inb).sum()), frac_wwnd=float((ww & inb).sum() / max(inb.sum(), 1)),
                       cross_block=int(o["cross_block"]))
            c, ax, proj, ys, xs = axis_frame(m, o["direc"])
            for thr in (0.05, 0.2, 0.5):
                sel = [i for i in range(len(raw)) if rscores[i] >= thr and (rmasks[i] & cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8))).any()]
                if sel:
                    u = np.zeros_like(m)
                    for i in sel:
                        u |= rmasks[i]
                    inter = (u & m).sum(); near = (u & cv2.dilate(m.astype(np.uint8), np.ones((21, 21), np.uint8))).sum()
                    rec[f"cov{int(thr * 100):02d}"] = inter / m.sum(); rec[f"prec{int(thr * 100):02d}"] = inter / max(u.sum(), 1); rec[f"prec_near{int(thr * 100):02d}"] = near / max(u.sum(), 1)
                    rec[f"n{int(thr * 100):02d}"] = len(sel); rec[f"score{int(thr * 100):02d}"] = float(rscores[sel].max())
                    prox = proj < 0
                    rec[f"cov_prox{int(thr * 100):02d}"] = float((u[ys[prox], xs[prox]]).mean()) if prox.any() else np.nan
                    rec[f"cov_dist{int(thr * 100):02d}"] = float((u[ys[~prox], xs[~prox]]).mean()) if (~prox).any() else np.nan
                else:
                    for k in ("cov", "prec", "prec_near", "n", "score", "cov_prox", "cov_dist"):
                        rec[f"{k}{int(thr * 100):02d}"] = 0.0 if k != "score" else 0.0
            # per-segment profile
            try:
                s, edges, c, ax = seg_stats(blue, grey, m, o["direc"], pts_xy[inb & ~np.isnan(pts_xy).any(1)])
                rec.update({f"visb{i}": float(s["vis_b"][i]) for i in range(NSEG)}); rec.update({f"visg{i}": float(s["vis_g"][i]) for i in range(NSEG)})
                rec.update({f"conb{i}": float(s["con_b"][i]) for i in range(NSEG)}); rec.update({f"npts{i}": int(s["npts"][i]) for i in range(NSEG)})
                pp = (pts_xy[inb & ww, 0] - c[0]) * ax[0] + (pts_xy[inb & ww, 1] - c[1]) * ax[1]
                ps = np.clip(np.searchsorted(edges, pp, side="right") - 1, -1, NSEG)
                rec.update({f"nw{i}": int((ps == i).sum()) for i in range(NSEG)})
                rec["axis_len"] = float(np.ptp(edges)); rec["axis_cx"] = float(c[0]); rec["axis_cy"] = float(c[1]); rec["axis_dx"] = float(ax[0]); rec["axis_dy"] = float(ax[1])
            except Exception as e:
                rec["seg_error"] = repr(e)[:60]
            rows.append(rec)
        if n % 50 == 0:
            print(f"[{n}/{len(blocks)}] {len(rows)} plumes, {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows); df.to_csv(a.out, index=False); print("wrote", a.out, len(df), "rows")
    und = df[df.best_iou_raw <= 0.3]; det = df[df.best_iou_raw > 0.3]
    med = lambda d, k: float(np.nanmedian(d[k])) if len(d) else float("nan")
    for name, d in (("not detected", und), ("detected", det)):
        print(f"{name:13s} n {len(d):4d}: area px median {med(d, 'area_px'):.0f} | raw union (score>=0.05) covers {100 * med(d, 'cov05'):.0f}% of the polygon (proximal {100 * med(d, 'cov_prox05'):.0f}%, distal {100 * med(d, 'cov_dist05'):.0f}%), precision {100 * med(d, 'prec05'):.0f}% (within 10 px of it {100 * med(d, 'prec_near05'):.0f}%) | "
              f"score>=0.2: covers {100 * med(d, 'cov20'):.0f}%, prec {100 * med(d, 'prec20'):.0f}% | score>=0.5: covers {100 * med(d, 'cov50'):.0f}%, prec {100 * med(d, 'prec50'):.0f}% | pieces {med(d, 'n05'):.0f}, best score {med(d, 'score05'):.2f}")
    print("\nsegment profile along the axis (segment 0 = proximal/source end, 7 = distal end), medians:")
    for name, d in (("not detected", und), ("detected", det)):
        vb = [med(d, f"visb{i}") for i in range(NSEG)]; cg = [med(d, f"conb{i}") for i in range(NSEG)]
        np_ = [med(d, f"npts{i}") for i in range(NSEG)]; nw = [med(d, f"nw{i}") for i in range(NSEG)]
        print(f"  {name}: visible blue " + " ".join(f"{v:.2f}" for v in vb) + " | contrast " + " ".join(f"{v:.1f}" for v in cg))
        print(f"  {' ' * len(name)}: official pts " + " ".join(f"{v:4.0f}" for v in np_) + " | with W/Wnd " + " ".join(f"{v:4.0f}" for v in nw))
    for lo, hi in ((1000, 2000), (2000, 5000), (5000, 1e12)):
        s = und[(und.km2 >= lo) & (und.km2 < hi)]
        if len(s):
            print(f"  undetected {lo}-{hi if hi < 1e9 else ''} km2: n {len(s)}, union covers {100 * med(s, 'cov05'):.0f}% (prox {100 * med(s, 'cov_prox05'):.0f} / dist {100 * med(s, 'cov_dist05'):.0f}%), prec {100 * med(s, 'prec05'):.0f}%, vis(all) {np.nanmedian(s[[f'visb{i}' for i in range(NSEG)]].values):.2f}, frac_wwnd {100 * med(s, 'frac_wwnd'):.0f}%")
    print(f"\nundetected: union covers >= 50% of the polygon in {100 * (und.cov05 >= 0.5).mean():.0f}%, >= 30% in {100 * (und.cov05 >= 0.3).mean():.0f}%, < 10% in {100 * (und.cov05 < 0.1).mean():.0f}%")
    print(f"undetected with >= 10 official W/Wnd points in the block: {100 * (und.n_wwnd >= 10).mean():.0f}%; median share of digitised points with height {100 * med(und, 'frac_wwnd'):.0f}%")


if __name__ == "__main__":
    main()
