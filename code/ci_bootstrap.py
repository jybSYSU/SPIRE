#!/usr/bin/env python3
"""Recall, precision and height agreement of the standard evaluation with 95 % confidence intervals from a block
bootstrap over clusters of non-independent plumes.

The plumes of one day share fires, weather and the operators who digitised them, so they are not independent draws;
the paper plan asks for date-clustered intervals on detection rates.  Every official plume / detection / pair gets
its cluster; a resample draws the clusters with replacement and adds up their counts (recall and precision of a
resample describe the same draw).  For comparison the interval that treats plumes as independent is given too.
Clusters: date (default), or --cluster cycle_path = 16-day repeat cycle x group of 3 neighbouring paths, a proxy
for "same event, same region" that also ties together the days of one fire complex.

  detection: results_auto/product_<tags>_strip.csv (one row per official plume; tags joined by '+') and
             product_<tags>_strip_dets.csv (one per detection)
  heights:   --pairs, the per-pair table of product_validate.py (block by block): all matched pairs, and one pair
             per official plume (its best-matching detection)

usage: python ci_bootstrap.py --tags v2,nb --pairs results_auto/plumes_v2nbv2cnbc.csv [--resamples 2000]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402
import firepoints as F  # noqa: E402

RES = PATHS.OUT


def clusters_of(df, mode):
    return np.array([F.date_of(F.orbit_time_min(int(o), int(b))) if mode == "date" else f"{int(o) // 233}/{int(o) % 233 // 3}" for o, b in zip(df.orbit, df.blk)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="v2,nb"); ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--cluster", default="date", choices=("date", "cycle_path"))
    ap.add_argument("--pairs", default=None, help="per-pair table of product_validate.py (heights part)")
    ap.add_argument("--seed", type=int, default=20261130); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    name = a.tags.replace(",", "+")                                   # the standard tool names its tables product_v2+nb+v2c+nbc_strip.csv
    def read(f):
        df = pd.read_csv(RES / f, dtype={"orbit": str}); df["orbit"] = df.orbit.str.zfill(6); df["blk"] = df.blk.astype(int)
        df["cl"] = clusters_of(df, a.cluster)
        return df
    std, det = read(f"product_{name}_strip.csv"), read(f"product_{name}_strip_dets.csv")
    groups = sorted(set(std.cl) | set(det.cl)); ng = len(groups)
    gi = {g: i for i, g in enumerate(groups)}
    si, di = std.cl.map(gi).to_numpy(), det.cl.map(gi).to_numpy()
    seen = lambda k: (std[k] > 0.3).to_numpy()
    big, cross, test = (std.km2 >= 1000).to_numpy(), std.cross_block.astype(bool).to_numpy(), std["split"].eq("test").to_numpy()
    ones, ones_d = np.ones(len(std), bool), np.ones(len(det), bool)
    hit = (det["any"] > 0.3).to_numpy()
    spec = [("recall, no gate: all official plumes", seen("nogate_any"), ones, si),
            ("recall, no gate: never-trained blocks", seen("nogate_any"), test, si),
            ("recall, no gate: >= 1000 km2", seen("nogate_any"), big, si),
            ("recall, no gate: inside one block", seen("nogate_any"), ~cross, si),
            ("recall, no gate: crossing a block edge", seen("nogate_any"), cross, si),
            ("recall, gate >= 3: all official plumes", seen("g3_any"), ones, si),
            ("recall, gate >= 3: >= 1000 km2", seen("g3_any"), big, si),
            ("precision, no gate", hit, ones_d, di),
            ("precision, gate >= 3", hit, (det.n_wwnd >= 3).to_numpy(), di),
            ("precision, no gate, never-trained blocks", hit, det["split"].eq("test").to_numpy(), di)]
    S = np.zeros((ng, len(spec))); N = np.zeros((ng, len(spec)))
    for c, (_name, ok, use, idx) in enumerate(spec):
        np.add.at(S[:, c], idx[use], ok[use]); np.add.at(N[:, c], idx[use], 1)
    n_boot = a.resamples
    picks = rng.integers(0, ng, (n_boot, ng))
    s, n = S[picks].sum(1), N[picks].sum(1)                          # (n_boot, k)
    p = 100 * s / n
    top = np.sort(N[:, 0])[::-1]
    L = [f"== 95 % confidence intervals: block bootstrap over clusters ('{a.cluster}'), {n_boot} resamples (product {a.tags})",
         f"   {len(std)} official plumes and {len(det)} detections in {ng} clusters | plumes per cluster: median {np.median(N[:, 0]):.0f}, largest {int(N[:, 0].max())}"
         f" | the 10 largest hold {100 * top[:10].sum() / top.sum():.0f}% of the official plumes, the 50 largest {100 * top[:50].sum() / top.sum():.0f}%",
         f"   {'':44s} {'point':>15s}  {'clustered 95 %':^18s} {'width':>5s}  {'plumes independent 95 %':^20s} {'width':>5s}"]
    for c, (label, _ok, _use, _idx) in enumerate(spec):
        point = 100 * S[:, c].sum() / N[:, c].sum(); lo, hi = np.percentile(p[:, c], [2.5, 97.5])
        se = 100 * np.sqrt(max(point / 100 * (1 - point / 100), 1e-12) / N[:, c].sum())
        L.append(f"   {label:44s} {point:6.1f}% (n {int(N[:, c].sum()):6d})  [{lo:5.1f}, {hi:5.1f}]  {hi - lo:4.1f}  [{point - 1.96 * se:5.1f}, {point + 1.96 * se:5.1f}]  {3.92 * se:4.1f}")
    for gname, rc, pc in (("no gate", 0, 7), ("gate >= 3", 5, 8)):          # F1 of recall and precision drawn from the same resample
        R, P = 100 * s[:, rc] / n[:, rc], 100 * s[:, pc] / n[:, pc]
        f1 = 2 * R * P / (R + P); r0, p0 = 100 * S[:, rc].sum() / N[:, rc].sum(), 100 * S[:, pc].sum() / N[:, pc].sum()
        f1_lo, f1_hi = np.percentile(f1, [2.5, 97.5])
        L.append(f"   F1, {gname:9s} (recall and precision of the same draw)      {2 * r0 * p0 / (r0 + p0):6.1f}%             [{f1_lo:5.1f}, {f1_hi:5.1f}]")
    if a.pairs:
        q = pd.read_csv(a.pairs, dtype={"orbit": str}); q["orbit"] = q.orbit.str.zfill(6); q["blk"] = q.blk.astype(int)
        q["cl"] = clusters_of(q, a.cluster)
        L.append(f"   heights and directions of the matched pairs ({Path(a.pairs).name}; block by block, {len(q)} pairs)")
        for label, sel in (("all matched pairs", np.ones(len(q), bool)), ("one per official plume (its best detection)", q.best_for_plume.astype(bool).to_numpy())):
            u = q[sel]
            for col, names, fn in (("dh", ("median difference (bias), m", "MAD, m", "within +-250 m, %"),
                                    lambda v: (np.median(v), np.median(np.abs(v - np.median(v))), 100 * (np.abs(v) <= 250).mean())),
                                   ("daz", ("direction within 15 deg, %", "direction within 30 deg, %"),
                                    lambda v: (100 * (np.abs(v) <= 15).mean(), 100 * (np.abs(v) <= 30).mean()))):
                v = u[np.isfinite(u[col])]
                order = np.argsort(v.cl.to_numpy()); x = v[col].to_numpy(float)[order]
                cs = v.cl.to_numpy()[order]
                by = np.split(np.arange(len(x)), np.where(cs[1:] != cs[:-1])[0] + 1)                 # the rows of every cluster, in order
                pk = rng.integers(0, len(by), (n_boot, len(by)))
                cl = np.array([fn(x[np.concatenate([by[i] for i in p_])]) for p_ in pk])                # clusters drawn with replacement
                ind = np.array([fn(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)])         # plumes drawn with replacement
                pt = fn(x)
                for k, nm in enumerate(names):
                    f = "{:5.1f}" if "%" in nm else "{:5.0f}"
                    L.append(f"   {label + ': ' + nm:58s} {f.format(pt[k])}  clustered 95 % [{f.format(np.percentile(cl[:, k], 2.5))}, {f.format(np.percentile(cl[:, k], 97.5))}]"
                             f"  independent 95 % [{f.format(np.percentile(ind[:, k], 2.5))}, {f.format(np.percentile(ind[:, k], 97.5))}]  (n {len(x)}, {len(by)} clusters)")
    text = "\n".join(L); print(text, flush=True)
    (Path(a.out) if a.out else RES / f"ci_{name}_{a.cluster}.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
