#!/usr/bin/env python3
"""Large-plume diagnosis, definitive per-plume table with the production detector (v2) and truly raw proposals.

Every official plume >= min-km2 in the listed blocks gets one row with:
  raw   : proposals at score > 0.05 from every tile, no suppression at all: best IoU with the official polygon and
          the score of that proposal, the union coverage of the polygon (all / score >= 0.2 / >= 0.5), precision;
  final : the production output (score > 0.5, NMS 0.3 + inside rule, top 30): best IoU and score;
  cause : why the plume is not in the final output --
          detected | suppressed (a raw proposal with IoU > 0.3 and score > 0.5 exists but NMS / inside rule / top-30
          dropped it) | low_score (a proposal with IoU > 0.3, score 0.2-0.5) | fragments (no proposal with IoU > 0.3
          but the union covers >= 30% of the polygon) | not_seen (union < 30%);
  plus the digitised fraction of the polygon (area within 8 px of an official point), official height share,
  distance to the data edge, and the segment-wise blue visibility (from bigplume_coverage.seg_stats).

usage: python bigplume_table.py [--blocks results_auto/bigplume_blocks_v2.txt] [--limit N] [--out results_auto/bigplume_table.csv]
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
from bigplume_diag import mask_of, grid_of_mask  # noqa: E402
from bigplume_coverage import seg_stats, NSEG  # noqa: E402

R = 8


def raw_items(model, img):
    """(score, box at 275 m, mask bool at 275 m) for every tile output above 0.05, no suppression."""
    dev = next(model.parameters()).device; items = []
    with torch.inference_mode():
        for x0 in D.OFFSETS:
            out = model([D.normalize(img[:, x0:x0 + D.TILE], None).to(dev)])[0]
            k = out["scores"] > 0.05
            b = out["boxes"][k].float().cpu().numpy(); b[:, [0, 2]] += x0
            p = out["masks"][k][:, 0].float().cpu().numpy() > 0.5
            for n in range(int(k.sum())):
                m = np.zeros(img.shape[:2], bool); m[:, x0:x0 + D.TILE] = p[n]
                items.append((float(out["scores"][k][n]), b[n], m))
    return items


def iou_box(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]); inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-6)


def inside(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return max(0, x1 - x0) * max(0, y1 - y0) / max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", default=str(PATHS.OUT / "bigplume_blocks_v2.txt")); ap.add_argument("--min-km2", type=float, default=1000.0)
    ap.add_argument("--model", default=str(PATHS.WEIGHTS / "det_rcnn_best_v2.pt")); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(PATHS.OUT / "bigplume_table.csv"))
    a = ap.parse_args()
    paths = {}
    for month, odir, orbit, blk, kind, path in json.load(open(A.OUT / "library_index.json")):
        paths.setdefault((orbit, int(blk)), path)
    blocks = [tuple(l.split()) for l in open(a.blocks) if l.strip()][:a.limit or None]
    model, ck = D.load_checkpoint(a.model, torch.device("cuda")); model.eval()
    rows = []; t0 = time.time()
    for n, (orbit, blk) in enumerate(blocks, 1):
        blk = int(blk)
        try:
            img = np.ascontiguousarray(D.image_of(orbit, blk)); offs = A.distinct_official(A.block_official(paths[(orbit, blk)], orbit, blk))
        except Exception as e:
            print("error", orbit, blk, repr(e)[:80], flush=True); continue
        big = [o for o in offs if float(o["head"].get("Area (sq km)", "0") or 0) >= a.min_km2]
        if not big:
            continue
        items = raw_items(model, img)
        with torch.inference_mode():
            final = D.detect_block(model, img, None, score_thr=0.5)
        fgrid = [grid_of_mask(d["mask"] > 0) for d in final]
        valid = (img > 0).any(2); vx = np.where(valid.any(0))[0]; vy = np.where(valid.any(1))[0]
        blue = img[:, :, 2]; grey = img.astype(np.float32).mean(2)
        for o in big:
            m = mask_of(o["poly"]); g = o["g"]; ys, xs = np.where(m)
            ious = np.array([A.grid_iou(grid_of_mask(it[2]), g) for it in items]) if items else np.zeros(0)
            bi = int(np.argmax(ious)) if len(ious) else -1
            fi = [A.grid_iou(fg, g) for fg in fgrid]; fb = int(np.argmax(fi)) if fi else -1
            res = o["res"]; ww = res[:, 10] > -9000
            xy = A.res_local(res, orbit, blk)                                # official points in this block's frame (a row of a neighbouring block carries its line and sample shift)
            inb = (xy[:, 0] >= 0) & (xy[:, 0] < 2048) & (xy[:, 1] >= 0) & (xy[:, 1] < 512)
            rec = dict(orbit=orbit, blk=blk, file=Path(o["file"]).name, km2=float(o["head"].get("Area (sq km)", "nan")), area_px=int(m.sum()),
                       raw_best_iou=float(ious[bi]) if bi >= 0 else 0.0, raw_best_score=float(items[bi][0]) if bi >= 0 else 0.0,
                       final_iou=float(fi[fb]) if fb >= 0 else 0.0, final_score=float(final[fb]["score"]) if fb >= 0 else 0.0,
                       n_pts=int(inb.sum()), frac_wwnd=float((ww & inb).sum() / max(inb.sum(), 1)),
                       edge=float(min(xs.min() - vx.min(), vx.max() - xs.max(), ys.min() - vy.min(), vy.max() - ys.max())) if len(vx) and len(vy) else 0.0)
            px, py = xy[inb, 0].astype(int), xy[inb, 1].astype(int)
            if len(px):
                pm = np.zeros((512, 2048), np.uint8); pm[py, px] = 1
                pm = cv2.dilate(pm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * R + 1, 2 * R + 1)))
                rec["digitised"] = float((pm[m] > 0).mean())
            else:
                rec["digitised"] = np.nan
            for thr, key in ((0.05, "05"), (0.2, "20"), (0.5, "50")):
                sel = [it for it in items if it[0] >= thr and (it[2] & cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8))).any()]
                if sel:
                    u = np.zeros_like(m)
                    for it in sel:
                        u |= it[2]
                    rec[f"cov{key}"] = float((u & m).sum() / m.sum()); rec[f"prec{key}"] = float((u & m).sum() / u.sum())
                else:
                    rec[f"cov{key}"] = rec[f"prec{key}"] = 0.0
            # cause
            if rec["final_iou"] > 0.3:
                rec["cause"] = "detected"
            elif rec["raw_best_iou"] > 0.3 and rec["raw_best_score"] >= 0.5:
                killer = "rank>30"
                for j in range(len(items)):
                    if items[j][0] <= items[bi][0]:
                        break
                    if iou_box(items[j][1], items[bi][1]) > 0.3:
                        killer = "NMS"; break
                    if inside(items[bi][1], items[j][1]) > 0.9:
                        killer = "inside"; break
                rec["cause"] = f"suppressed_{killer}"
            elif rec["raw_best_iou"] > 0.3:
                rec["cause"] = "low_score"
            elif rec["cov05"] >= 0.3:
                rec["cause"] = "fragments"
            else:
                rec["cause"] = "not_seen"
            try:
                s, edges, c, ax = seg_stats(blue, grey, m, o["direc"], np.stack([px, py], 1).astype(float))
                vb = s["vis_b"]; rec["vis_max"] = float(np.nanmax(vb)); rec["vis_mean"] = float(np.nanmean(vb)); rec["vis_seg"] = int(np.nanargmax(vb))
            except Exception as e:
                rec["seg_error"] = repr(e)[:40]
            rows.append(rec)
        if n % 50 == 0:
            print(f"[{n}/{len(blocks)}] {len(rows)} plumes, {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows); df.to_csv(a.out, index=False); print("wrote", a.out, len(df), "rows")
    med = lambda d, k: float(np.nanmedian(d[k])) if len(d) else float("nan")
    print("\ncause | n | share | km2 | digitised fraction | frac W/Wnd | edge<20px | vis_max | raw union covers | raw best IoU | raw best score")
    for cause, d in df.groupby("cause"):
        print(f"{cause:18s} n {len(d):4d} ({100 * len(d) / len(df):3.0f}%) | km2 {med(d, 'km2'):5.0f} | digitised {100 * med(d, 'digitised'):3.0f}% | W/Wnd {100 * med(d, 'frac_wwnd'):3.0f}% | edge {100 * (d.edge < 20).mean():3.0f}% | "
              f"vis_max {med(d, 'vis_max'):.2f} | union {100 * med(d, 'cov05'):3.0f}% | raw IoU {med(d, 'raw_best_iou'):.2f} | raw score {med(d, 'raw_best_score'):.2f}")
    print("\nby cause and size (n):"); print(pd.crosstab(df.cause, pd.cut(df.km2, [1000, 2000, 5000, 1e9], labels=["1-2k", "2-5k", ">5k"])).to_string())
    print("\nby cause and digitised fraction (n):"); print(pd.crosstab(df.cause, pd.cut(df.digitised, [0, 0.15, 0.4, 0.7, 1.01], labels=["<15%", "15-40%", "40-70%", ">70%"])).to_string())


if __name__ == "__main__":
    main()
