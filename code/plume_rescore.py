#!/usr/bin/env python3
"""Re-score the official plumes of a block list with any detector checkpoint: the light twin of bigplume_table.py.

For every distinct official plume of the block (all sizes unless --min-km2) one row with
  raw    : proposals at score > 0.05 from every tile, no suppression -- best IoU with the official polygon and
           the score of that proposal; highest score among the proposals with IoU > 0.3 (raw_max30); union
           coverage of the polygon on the 1.1 km grid at 0.05 / 0.2 / 0.5;
  final  : the production output (score > 0.5, NMS 0.3 + inside rule, top 30) -- best IoU and its score;
  cause  : detected | suppressed_NMS / suppressed_rank>30 | low_score | fragments | not_seen  (as bigplume_table);
  meta   : official area, block split (train / val / test), extent, cross-block.
No visibility statistics (detector-independent; join bigplume_table.csv on orbit, blk, file for those).

The network sees each tile on its own, exactly as detect_block does in production (a batched pass is not
bit-identical: scores move by up to 0.02 and borderline proposals flip); the final output is rebuilt from the
same per-tile outputs with detect_block's rules (score > 0.5, suppress(), top 30), so the network runs once per
block.  Parsing the official files (0.7 s per block of pure Python) happens in a small process pool.

usage: python plume_rescore.py --model /mnt/ssd2/minx_auto/det_rcnn_best_v2.pt \
           (--blocks results_auto/bigplume_blocks_v2.txt | --sample 600 [--split train]) [--min-km2 0] --out x.csv
"""
import argparse
import collections
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as P  # noqa: E402
import autochain as A  # noqa: E402
import det_lib as D  # noqa: E402
from bigplume_diag import grid_of_mask  # noqa: E402
from bigplume_table import iou_box, inside  # noqa: E402

ZERO = np.zeros((0, A.NROW, A.NCOL), np.uint8)


@torch.inference_mode()
def run_block(model, img, raw_thr=0.05, final_thr=0.5):
    """One batched forward pass over the block's tiles -> (item grids, scores, boxes, final grids, final scores)."""
    dev = next(model.parameters()).device
    out = [model([D.normalize(np.ascontiguousarray(img[:, x0:x0 + D.TILE])).to(dev)])[0] for x0 in D.OFFSETS]   # one tile per call, as in production
    G, res, boxes, masks50, masks20 = [], [], [], {}, {}
    for x0, o in zip(D.OFFSETS, out):
        k = o["scores"] > raw_thr
        if not k.any():
            continue
        b = o["boxes"][k].float().cpu().numpy(); b[:, [0, 2]] += x0
        p = o["masks"][k][:, 0].float().cpu().numpy() > 0.5
        s = o["scores"][k].float().cpu().numpy()
        for n in range(int(k.sum())):
            m = np.zeros(img.shape[:2], bool); m[:, x0:x0 + D.TILE] = p[n]
            boxes.append(b[n]); res.append(float(s[n])); G.append(grid_of_mask(m))
            if s[n] > final_thr:
                masks50[len(res) - 1] = m
            if s[n] > 0.2:                                           # kept for the proposal cache (threshold experiments without the GPU)
                masks20[len(res) - 1] = m
    G, res, boxes = (np.stack(G) if G else ZERO), np.array(res, float), (np.stack(boxes) if boxes else np.zeros((0, 4)))
    idx = sorted(masks20)
    pack = np.packbits(np.stack([masks20[i] for i in idx]), axis=-1) if idx else np.zeros((0, img.shape[0], img.shape[1] // 8), np.uint8)
    order = sorted(range(len(res)), key=lambda i: -res[i])                # detect_block: stable sort by score, then suppress
    order = [i for i in order if res[i] > final_thr]
    FG, fs = [], []
    if order:
        keep = D.suppress(np.stack([boxes[i] for i in order]), np.array([res[i] for i in order]), 0.3)[:30]
        for j in keep:
            i = order[j]
            if D.to_polygon(masks50[i]) is None:                          # as detect_block: drop masks without a polygon
                continue
            FG.append(G[i]); fs.append(res[i])
    return G, res, boxes, (np.stack(FG) if FG else ZERO), np.array(fs, float), (np.array(idx, int), res[idx], boxes[idx], pack)


def read_cache(path):
    """(scores, boxes, masks bool (n, 512, 2048)) of the cached proposals (score > 0.2) of a block."""
    z = np.load(path, allow_pickle=False)
    return z["res"], z["boxes"], np.unpackbits(z["masks"], axis=-1)[..., :2048].astype(bool) if len(z["res"]) else np.zeros((0, 512, 2048), bool)


def parse_official(path, orbit, blk):
    return A.distinct_official(A.block_official(path, orbit, blk))


def score_block(G, res, boxes, FG, fs, offs, orbit, blk, min_km2, split):
    """The per-plume rows of one block from the numpy outputs of run_block."""
    rows = []
    for o in offs:
        km2 = float(o["head"].get("Area (sq km)", "nan") or "nan")
        if not km2 >= min_km2:
            continue
        g = o["g"]; p = o["poly"]; na = int(g.sum())
        rec = dict(orbit=orbit, blk=blk, file=Path(o["file"]).name, km2=km2, split=split, n_official=len(offs),
                   extent_px=int(max(np.ptp(p[:, 3]), np.ptp(p[:, 4]))), cross_block=bool(np.any(p[:, 2] != blk)))
        if len(G):
            inter = (G & g).sum((1, 2)); union = (G | g).sum((1, 2)); ious = inter / np.maximum(union, 1)
            bi = int(np.argmax(ious)); ok30 = ious > 0.3; touch = inter > 0
            rec.update(raw_best_iou=float(ious[bi]), raw_best_score=float(res[bi]), raw_max30=float(res[ok30].max()) if ok30.any() else 0.0,
                       raw_n30=int(ok30.sum()), n_raw=int(len(res)), n_raw50=int((res > 0.5).sum()))
            for thr, key in ((0.05, "05"), (0.2, "20"), (0.5, "50")):
                sel = (res > thr) & touch
                if sel.any():
                    u = G[sel].any(0); hit = int((u & g).sum())
                    rec[f"gcov{key}"] = hit / na; rec[f"gprec{key}"] = hit / max(int(u.sum()), 1)
                else:
                    rec[f"gcov{key}"] = rec[f"gprec{key}"] = 0.0
        else:
            rec.update(raw_best_iou=0.0, raw_best_score=0.0, raw_max30=0.0, raw_n30=0, n_raw=0, n_raw50=0, gcov05=0.0, gprec05=0.0,
                       gcov20=0.0, gprec20=0.0, gcov50=0.0, gprec50=0.0)
        if len(FG):
            fi = (FG & g).sum((1, 2)) / np.maximum((FG | g).sum((1, 2)), 1); fb = int(np.argmax(fi))
            rec.update(final_iou=float(fi[fb]), final_score=float(fs[fb]), final_max30=float(fs[fi > 0.3].max()) if (fi > 0.3).any() else 0.0)
        else:
            rec.update(final_iou=0.0, final_score=0.0, final_max30=0.0)
        if rec["final_iou"] > 0.3:
            rec["cause"] = "detected"
        elif rec["raw_best_iou"] > 0.3 and rec["raw_best_score"] > 0.5:
            killer = "rank>30"                                   # every higher-scoring proposal (raw items are sorted per tile only)
            for j in sorted(range(len(res)), key=lambda i: -res[i]):
                if res[j] <= res[bi]:
                    break
                if iou_box(boxes[j], boxes[bi]) > 0.3:
                    killer = "NMS"; break
                if inside(boxes[bi], boxes[j]) > 0.9:
                    killer = "inside"; break
            rec["cause"] = f"suppressed_{killer}"
        elif rec["raw_best_iou"] > 0.3:
            rec["cause"] = "low_score"
        elif rec["gcov05"] >= 0.3:
            rec["cause"] = "fragments"
        else:
            rec["cause"] = "not_seen"
        rows.append(rec)
    return rows


def parse_and_score(job):
    path, orbit, blk, min_km2, split, G, res, boxes, FG, fs = job
    return score_block(G, res, boxes, FG, fs, parse_official(path, orbit, blk), orbit, blk, min_km2, split)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(P.WEIGHTS / "det_rcnn_best_v2.pt"))
    ap.add_argument("--blocks", default=None, help="file of 'orbit blk' lines"); ap.add_argument("--sample", type=int, default=0, help="random library blocks with official plumes")
    ap.add_argument("--split", default=None, help="train | val | test (with --sample)"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-km2", type=float, default=0.0); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--index", default=None, help="label index carrying the splits (default det/blocks.jsonl)")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--cache", default=None, help="also write every proposal with score > 0.2 (score, box, packed mask) to O<orbit>-B<blk>.npz in this directory")
    ap.add_argument("--out", default=str(P.OUT / "plume_rescore.csv")); ap.add_argument("--report", default=None, help="summary (default: <out>.txt)")
    a = ap.parse_args()
    if a.index:
        D.INDEX = Path(a.index)
    paths = {}
    for month, odir, orbit, blk, kind, path in json.load(open(A.OUT / "library_index.json")):
        paths.setdefault((orbit, int(blk)), path)
    split_of = {(r["orbit"], r["blk"]): r["split"] for r in D.load_index(None)}
    if a.blocks:
        blocks = [(o, int(b)) for o, b in (l.split() for l in open(a.blocks) if l.strip())]
    else:
        cand = [r for r in D.load_index(None) if r["plumes"] and (a.split is None or r["split"] == a.split) and (r["orbit"], r["blk"]) in paths]
        rng = np.random.default_rng(a.seed); pick = rng.choice(len(cand), min(a.sample, len(cand)), replace=False)
        blocks = [(cand[i]["orbit"], int(cand[i]["blk"])) for i in pick]
    blocks = blocks[:a.limit or None]
    if a.cache:
        Path(a.cache).mkdir(parents=True, exist_ok=True)
    pool = mp.get_context("fork").Pool(a.procs)                 # before any CUDA context: the children only parse files
    free, total = torch.cuda.mem_get_info()
    print(f"GPU free {free / 2**30:.1f} of {total / 2**30:.1f} GB | {len(blocks)} blocks | model {a.model}", flush=True)
    model, ck = D.load_checkpoint(a.model, torch.device("cuda")); model.eval()
    print("checkpoint iteration", ck.get("it"), "val", ck.get("val"), flush=True)
    rows, t0, nerr, inflight = [], time.time(), 0, collections.deque()
    for n, (orbit, blk) in enumerate(blocks, 1):
        try:
            img = np.ascontiguousarray(D.image_of(orbit, blk))
            G, res, boxes, FG, fs, cache = run_block(model, img)
        except Exception as e:
            print("error", orbit, blk, repr(e)[:100], flush=True); nerr += 1; continue
        if a.cache:
            np.savez(Path(a.cache) / f"O{orbit}-B{blk:03d}.npz", res=cache[1], boxes=cache[2], masks=cache[3])
        inflight.append(pool.apply_async(parse_and_score, ((paths.get((orbit, blk)), orbit, blk, a.min_km2, split_of.get((orbit, blk), "?"), G, res, boxes, FG, fs),)))
        while inflight and (len(inflight) >= 8 or n == len(blocks)):
            rows += inflight.popleft().get()
            if len(inflight) < 8 and n != len(blocks):
                break
        if n % 100 == 0:
            torch.cuda.empty_cache()                            # shared GPU: give back the reserved blocks
            print(f"[{n}/{len(blocks)}] {len(rows)} plumes, {time.time() - t0:.0f} s", flush=True)
    pool.close(); pool.join()
    df = pd.DataFrame(rows); df.to_csv(a.out, index=False); print("wrote", a.out, len(df), "rows", f"{time.time() - t0:.0f} s", flush=True)
    if len(df):
        report(df, a.report or str(a.out).replace(".csv", ".txt"), a.out)


def report(df, dest, name):
    """Detection by cause and by size; for the big (>= 1000 km2) plumes also by block split."""
    with open(dest, "w") as fh:
        def say(s=""):
            print(s, flush=True); fh.write(s + "\n")
        med = lambda d, k: float(np.nanmedian(d[k])) if len(d) else float("nan")
        say(f"== {name}: {len(df)} official plumes in {df.groupby(['orbit', 'blk']).ngroups} blocks")
        for title, d in (("all", df), (">= 1000 km2", df[df.km2 >= 1000])):
            if not len(d):
                continue
            say(f"\n{title} (n {len(d)}): cause | n | share | km2 | raw best IoU | raw best score | raw max score (IoU>0.3) | union covers (1.1 km)")
            for cause, e in d.groupby("cause"):
                say(f"   {cause:20s} n {len(e):5d} ({100 * len(e) / len(d):3.0f}%) | km2 {med(e, 'km2'):5.0f} | IoU {med(e, 'raw_best_iou'):.2f} | score {med(e, 'raw_best_score'):.2f} | "
                    f"max {med(e, 'raw_max30'):.2f} | cov {100 * med(e, 'gcov05'):3.0f}%")
        big = df[df.km2 >= 1000]
        if len(big):
            say("\nbig plumes: cause x split (n)"); say(pd.crosstab(big.cause, big.split).to_string())
            say("\nbig plumes by split: detected (final IoU > 0.3) | median score of the best-IoU proposal | share with such a proposal (IoU > 0.3)")
            for s, d in big.groupby("split"):
                say(f"   {s:6s} n {len(d):4d} | {100 * (d.final_iou > 0.3).mean():3.0f}% | {med(d, 'raw_best_score'):.2f} | {100 * (d.raw_best_iou > 0.3).mean():3.0f}%")
        say("\nby size: n | detected (final IoU>0.3) | share with a raw proposal IoU>0.3 and score >= 0.5 / 0.3 / 0.2 | median score of best-IoU proposal | train / held-out detected")
        for lab, d in df.groupby(pd.cut(df.km2, [0, 50, 100, 200, 500, 1000, 2000, 1e9], labels=["<50", "50-100", "100-200", "200-500", "500-1k", "1-2k", ">2k"]), observed=True):
            tr = d[d.split == "train"]; ho = d[d.split != "train"]
            say(f"   {lab:8s} n {len(d):5d} | {100 * (d.final_iou > 0.3).mean():3.0f}% | {100 * (d.raw_max30 >= 0.5).mean():3.0f}% / {100 * (d.raw_max30 >= 0.3).mean():3.0f}% / "
                f"{100 * (d.raw_max30 >= 0.2).mean():3.0f}% | {med(d, 'raw_best_score'):.2f} | train {100 * (tr.final_iou > 0.3).mean() if len(tr) else float('nan'):3.0f}% (n {len(tr)}) / "
                f"held-out {100 * (ho.final_iou > 0.3).mean() if len(ho) else float('nan'):3.0f}% (n {len(ho)})")
    print("report", dest, flush=True)


if __name__ == "__main__":
    main()
