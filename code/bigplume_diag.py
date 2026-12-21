#!/usr/bin/env python3
"""Large-plume diagnosis on the chain v3 product.  For every official plume above a size threshold (default
1000 km2) in the blocks the product has run: was it detected (best IoU over the product's detections, score >
0.5), how many raw detector proposals it was broken into (detector at score > 0.05, no suppression), how much of the official
polygon is actually visible in the An true colour (local contrast against a ring around the polygon; proximal
and distal halves along the official transport direction), and the height difference when matched.  Also
writes the list of blocks holding large plumes (the subset for a dedicated training later).

usage: python bigplume_diag.py --tag lib [--min-km2 1000] [--out results_auto/bigplume_<tag>.csv]
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402
import autochain as A  # noqa: E402
import det_lib as D  # noqa: E402


def mask_of(poly):
    """Polygon mask at 275 m; official records carry (x, lon, lat, samp, line, ...), product polygons (samp, line)."""
    p = np.asarray(poly, float)
    sl = p[:, 3:5] if p.shape[1] >= 5 else p[:, :2]
    m = np.zeros((512, 2048), np.uint8); cv2.fillPoly(m, [np.round(sl).astype(np.int32)], 1)
    return m > 0


def grid_of_mask(m):
    return m.reshape(A.NROW, A.BAND, A.NCOL, A.BAND).max(axis=(1, 3)).astype(np.uint8)


def visibility(img, m, direc):
    """Fraction of the polygon where the blurred image stands out from a ring around it; split along the
    official transport direction into the half toward the source (proximal) and away from it (distal)."""
    gray = cv2.GaussianBlur(img.astype(np.float32).mean(2), (0, 0), 4)
    dil = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
    ell = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    ring = (cv2.dilate(dil, ell(41)) > 0) & ~(cv2.dilate(dil, ell(17)) > 0)          # 8-20 px around the polygon
    if ring.sum() < 50:
        ring = (cv2.dilate(dil, ell(81)) > 0) & ~m
    rmed, rmad = float(np.median(gray[ring])), float(np.median(np.abs(gray[ring] - np.median(gray[ring])))) + 1.0
    contrast = np.abs(gray - rmed) / rmad
    vis = contrast > 3.0
    inside = m
    ys, xs = np.where(inside); c = np.array([xs.mean(), ys.mean()])
    d = np.asarray(direc)[:, 3:5].astype(float)
    axis = d[-1] - d[0] if len(d) >= 2 else np.array([1.0, 0.0])
    axis = axis / max(np.linalg.norm(axis), 1e-6)
    proj = (xs - c[0]) * axis[0] + (ys - c[1]) * axis[1]
    v = vis[inside]
    return float(v.mean()), float(v[proj < 0].mean()) if (proj < 0).any() else float("nan"), float(v[proj >= 0].mean()) if (proj >= 0).any() else float("nan"), rmad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="lib"); ap.add_argument("--min-km2", type=float, default=1000.0); ap.add_argument("--model", default=str(PATHS.WEIGHTS / "det_rcnn_best.pt"))
    ap.add_argument("--min-score", type=float, default=0.5); ap.add_argument("--out", default=None); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    paths = {}
    for month, odir, orbit, blk, kind, path in json.load(open(A.OUT / "library_index.json")):
        paths.setdefault((orbit, blk), path)
    month_of = {}
    for l in open(D.DET / "blocks.jsonl"):
        try:
            r = json.loads(l); month_of[(r["orbit"], r["blk"])] = r["month"]
        except Exception:
            pass
    rows = {}
    for f in sorted(glob.glob(str(A.OUT / f"product_{a.tag}_p*.jsonl"))):
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                if "error" not in r and (r["orbit"], r["blk"]) in paths:
                    rows[(r["orbit"], r["blk"])] = r
    model, ck = D.load_checkpoint(a.model, torch.device("cuda")); model.eval()
    recs, blocks_big = [], set()
    t0 = time.time()
    for n, ((orbit, blk), r) in enumerate(sorted(rows.items()), 1):
        if a.limit and n > a.limit:
            break
        offs = A.distinct_official(A.block_official(paths[(orbit, blk)], orbit, blk))
        big = [o for o in offs if float(o["head"].get("Area (sq km)", "0") or 0) >= a.min_km2]   # official header area (block_official is block-aware since 11-28)
        if not big:
            continue
        blocks_big.add((orbit, blk))
        img = np.ascontiguousarray(D.image_of(orbit, blk))
        with torch.inference_mode():
            raw = D.detect_block(model, img, None, score_thr=0.05, max_det=500, nms_iou=1.0)   # no suppression at all: true raw proposals
        prod = [d for d in r["dets"] if "error" not in d and d["s2"] > a.min_score]
        pgrids = [grid_of_mask(mask_of(r["polygons"][d["rank"] - 1])) for d in prod]
        for o in big:
            m = mask_of(o["poly"]); g = o["g"]
            ious = [A.grid_iou(pg, g) for pg in pgrids]
            b = int(np.argmax(ious)) if ious else -1
            rec = dict(orbit=orbit, blk=blk, month=month_of.get((orbit, blk)), file=Path(o["file"]).name, km2=float(o["head"].get("Area (sq km)", "nan")),
                       extent_px=int(max(np.ptp(o["poly"][:, 3]), np.ptp(o["poly"][:, 4]))), best_iou=float(ious[b]) if b >= 0 else 0.0,
                       score=float(prod[b]["s2"]) if b >= 0 else 0.0, det_area=float(prod[b]["area_km2"]) if b >= 0 else 0.0)
            if b >= 0 and ious[b] > 0.3:
                dm = mask_of(r["polygons"][prod[b]["rank"] - 1])
                rec.update(coverage=float((dm & m).sum() / max(m.sum(), 1)), inside=float((dm & m).sum() / max(dm.sum(), 1)))
                offv = o["res"][:, 10] > -1000
                if prod[b].get("wwnd_median") is not None and offv.any():
                    rec["dh"] = float(prod[b]["wwnd_median"]) - float(np.median(o["res"][offv, 10] - o["res"][offv, 8]))
            raw_ious = [A.grid_iou(D.cand_grid(d), g) for d in raw]
            rec["raw_best_iou"] = float(max(raw_ious)) if raw_ious else 0.0
            rec["raw_best_score"] = float(raw[int(np.argmax(raw_ious))]["score"]) if raw_ious else 0.0
            rec["pieces"] = int(sum(x > 0.1 for x in raw_ious))
            try:
                vis, vp, vd, rmad = visibility(img, m, o["direc"])
                rec.update(vis=vis, vis_prox=vp, vis_dist=vd, ring_mad=rmad)
            except Exception as e:
                rec["vis_error"] = repr(e)[:80]
                if sum("vis_error" in q for q in recs) <= 3:
                    print("visibility error:", rec["vis_error"], flush=True)
            recs.append(rec)
        if n % 100 == 0:
            print(f"[{n}/{len(rows)} blocks] {len(recs)} large plumes so far, {time.time() - t0:.0f} s", flush=True)
    out = Path(a.out) if a.out else A.OUT / f"bigplume_{a.tag}.csv"
    keys = sorted({k for r in recs for k in r}, key=lambda k: (k not in ("orbit", "blk", "month", "file", "km2", "extent_px", "best_iou", "score", "coverage", "inside", "dh", "pieces", "raw_best_iou", "raw_best_score", "vis", "vis_prox", "vis_dist"), k))
    with open(out, "w") as fh:
        fh.write(",".join(keys) + "\n")
        for r in recs:
            fh.write(",".join("" if r.get(k) is None else (f"{r[k]:.3f}" if isinstance(r.get(k), float) else str(r[k])) for k in keys) + "\n")
    (A.OUT / f"bigplume_blocks_{a.tag}.txt").write_text("".join(f"{o} {b}\n" for o, b in sorted(blocks_big)))
    print(f"{len(recs)} official plumes >= {a.min_km2:.0f} km2 in {len(blocks_big)} blocks (product rows: {len(rows)} blocks); wrote {out}")
    if not recs:
        return
    bi = np.array([r["best_iou"] for r in recs]); sc = np.array([r["score"] for r in recs]); ex = np.array([r["extent_px"] for r in recs])
    pc = np.array([r["pieces"] for r in recs]); rb = np.array([r["raw_best_iou"] for r in recs]); rs = np.array([r["raw_best_score"] for r in recs])
    vis = np.array([r.get("vis", np.nan) for r in recs]); vp = np.array([r.get("vis_prox", np.nan) for r in recs]); vd = np.array([r.get("vis_dist", np.nan) for r in recs])
    dh = np.array([r["dh"] for r in recs if "dh" in r])
    print(f"detected (IoU > 0.3): {100 * (bi > 0.3).mean():.0f}% | IoU > 0.5: {100 * (bi > 0.5).mean():.0f}% | never proposed (raw best IoU < 0.1): {100 * (rb < 0.1).mean():.0f}% | raw best IoU > 0.3: {100 * (rb > 0.3).mean():.0f}%")
    print(f"extent: median {np.median(ex):.0f} px, > 512 px {100 * (ex > 512).mean():.0f}% | raw proposals overlapping (pieces): median {np.median(pc):.0f}, >= 3 pieces {100 * (pc >= 3).mean():.0f}%")
    print(f"visibility (share of the official polygon standing out from its surroundings): all {np.nanmedian(vis):.2f}, proximal half {np.nanmedian(vp):.2f}, distal half {np.nanmedian(vd):.2f}")
    for name, sel in (("detected", bi > 0.3), ("not detected", bi <= 0.3)):
        if sel.any():
            print(f"   {name:13s} n {sel.sum():4d}: extent median {np.median(ex[sel]):.0f} px, km2 median {np.median([recs[i]['km2'] for i in np.where(sel)[0]]):.0f}, visible all/prox/dist {np.nanmedian(vis[sel]):.2f}/{np.nanmedian(vp[sel]):.2f}/{np.nanmedian(vd[sel]):.2f}, pieces {np.median(pc[sel]):.0f}, raw best IoU {np.median(rb[sel]):.2f} (score {np.median(rs[sel]):.2f})")
    for lo, hi in ((1000, 2000), (2000, 4000), (4000, 1e9)):
        sel = np.array([lo <= r["km2"] < hi for r in recs])
        if sel.any():
            print(f"   size {lo}-{hi if hi < 1e9 else ''} km2: n {sel.sum():4d}, detected {100 * (bi[sel] > 0.3).mean():.0f}%, IoU > 0.5 {100 * (bi[sel] > 0.5).mean():.0f}%, visible {np.nanmedian(vis[sel]):.2f} (distal {np.nanmedian(vd[sel]):.2f}), pieces {np.median(pc[sel]):.0f}")
    if len(dh):
        print(f"heights of the matched large plumes (n {len(dh)}): bias {np.median(dh):+.0f} m, MAD {np.median(np.abs(dh - np.median(dh))):.0f} m, within 250 m {100 * (np.abs(dh) <= 250).mean():.0f}%")
    by = {}
    for i, r in enumerate(recs):
        by.setdefault(r["month"], []).append(i)
    print("by month: " + " | ".join(f"{m}: n {len(ix)}, detected {100 * (bi[ix] > 0.3).mean():.0f}%, visible {np.nanmedian(vis[ix]):.2f}" for m, ix in sorted(by.items())))


if __name__ == "__main__":
    main()
