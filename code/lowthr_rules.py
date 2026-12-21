#!/usr/bin/env python3
"""What different working points would give, all read off the detections rebuilt at the lowest threshold
(lowthr_run.py, whose 0.3 set contains every detection of the higher thresholds): per RULE for keeping a detection,
the official plumes of their own block found (in-block plumes only), the detections kept, how many match an official
plume, and -- with the stratum shares of a blind reading (lowthr_blind_score) and the reading of 2026-11-30 for the
>= 0.5 ones -- the estimated share of the kept detections that is smoke.
usage: python lowthr_rules.py results_auto/lowthr_v2.jsonl OUT.txt"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import det_lib as D  # noqa: E402
from product_validate_strip import grid, iou  # noqa: E402

WIN = (0, 0, 512, 2048)
LAB = ["<20", "20-50", "50-100", "100-200", "200-500", "500-1k", ">1k"]; EDG = [0, 20, 50, 100, 200, 500, 1000, 1e12]
SZ = ["<50", "50-100", "100-500", ">=500"]; SEDG = [0, 50, 100, 500, 1e12]
RULES = [("0.5 (production)", lambda s, a: s >= 0.5),
         ("0.4", lambda s, a: s >= 0.4),
         ("0.3", lambda s, a: s >= 0.3),
         ("0.5, but 0.4 below 100 km2", lambda s, a: s >= 0.5 or (s >= 0.4 and a < 100)),
         ("0.5, but 0.3 below 100 km2", lambda s, a: s >= 0.5 or (s >= 0.3 and a < 100)),
         ("0.5, but 0.3 below 500 km2", lambda s, a: s >= 0.5 or (s >= 0.3 and a < 500)),
         ("0.5; 0.3 below 500 km2; 0.4 from 500 km2", lambda s, a: s >= 0.5 or (s >= 0.3 and a < 500) or s >= 0.4),
         ("0.4, but 0.3 below 500 km2", lambda s, a: s >= 0.4 or (s >= 0.3 and a < 500))]
# smoke shares among the UNMATCHED added detections, by detection size | score band (the reader's, 2026-12-12); of the >= 0.5 unmatched: the reading of 2026-11-30 (library blocks)
READ = {("<50", 0.35): 22 / 24, ("<50", 0.45): 24 / 24, ("50-100", 0.35): 22 / 23, ("50-100", 0.45): 21 / 24,
        ("100-500", 0.35): 22 / 24, ("100-500", 0.45): 22 / 25, (">=500", 0.35): 13 / 25, (">=500", 0.45): 16 / 25}
P50 = 49 / 57          # unmatched, score >= 0.5, library blocks: 49 smoke of 57 decidable
PM = 64 / 68           # matched: 64 of 68 decidable


def area_km2(v):
    v = np.asarray(v, np.float32)
    return float(abs(cv2.contourArea(v))) * 0.075625 if len(v) >= 3 else 0.0


def share(s, a):
    if s >= 0.5:
        return P50
    return READ[(next(x for x in SZ if SEDG[SZ.index(x)] <= a < SEDG[SZ.index(x) + 1]), 0.35 if s < 0.4 else 0.45)]


def main():
    src, out = sys.argv[1], sys.argv[2]
    t0 = time.time()
    idx = {(r["orbit"], int(r["blk"])): r for r in D.load_index(None)}
    low = None
    det = {name: dict(n=0, m=0, smoke=0.0, new=0, new_m=0, new_smoke=0.0, by={}, n_contain_new=0) for name, _ in RULES}
    pl = {name: [] for name, _ in RULES}
    for line in open(src):
        b = json.loads(line)
        r = idx.get((b["orbit"], int(b["blk"])))
        if r is None or not r["plumes"]:
            continue
        if low is None:
            low = min(b["det"].keys(), key=float)
        off = [grid(np.asarray(p["poly"], float), WIN) > 0 for p in r["plumes"]]
        keep = [j for j, p in enumerate(r["plumes"]) if not p.get("cross_block")]
        rows = []
        for d in b["det"][low]:
            if len(d["v"]) < 3:
                continue
            g = grid(np.asarray(d["v"], float), WIN) > 0
            ious = np.array([iou(g, x) for x in off]) if off else np.zeros(0)
            rows.append((d["s"], area_km2(d["v"]), ious, int(d["n"])))
        for name, rule in RULES:
            sel = [x for x in rows if rule(x[0], x[1])]
            best = np.max([x[2] for x in sel], axis=0) if sel else np.zeros(len(off))
            pl[name].extend(best[keep] > 0.3)
            for s, a, ious, nc in sel:
                m = bool(len(ious) and ious.max() > 0.3)
                d_ = det[name]; d_["n"] += 1; d_["m"] += m
                d_["smoke"] += PM if m else share(s, a)
                z = next(x for x in SZ if SEDG[SZ.index(x)] <= a < SEDG[SZ.index(x) + 1])
                c = d_["by"].setdefault(z, [0, 0]); c[0] += 1; c[1] += m
                if s < 0.5:
                    d_["new"] += 1; d_["new_m"] += m; d_["new_smoke"] += PM if m else share(s, a); d_["n_contain_new"] += nc
    L = []
    def say(s=""):
        print(s, flush=True); L.append(s)
    n_in = len(pl[RULES[0][0]])
    say(f"== working points read off the detections rebuilt at {low} ({src}; in-block official plumes n {n_in}; {time.time() - t0:.0f} s)")
    say("   smoke shares used: matched 94% (reading of 11-30); unmatched >= 0.5: 86% of the decidable (11-30); new unmatched: by size x score band (reading of 12-12)")
    say("\n   rule | detections (added vs 0.5) | matching an official plume | estimated smoke among all kept | added: n, matching, estimated smoke | in-block official plumes found")
    for name, _ in RULES:
        d_ = det[name]; f = np.array(pl[name])
        say(f"   {name:42s} | {d_['n']:6d} (+{d_['n'] - det[RULES[0][0]]['n']:5d}) | {d_['m']:6d} ({100 * d_['m'] / max(d_['n'], 1):4.1f}%) | {100 * d_['smoke'] / max(d_['n'], 1):4.1f}%"
            + (f" | +{d_['new']:5d}, {d_['new_m']:5d} ({100 * d_['new_m'] / max(d_['new'], 1):3.0f}%), {100 * d_['new_smoke'] / max(d_['new'], 1):3.0f}% | {int(f.sum()):6d} ({100 * f.mean():4.1f}%)" if d_["new"] else f" | -- | {int(f.sum()):6d} ({100 * f.mean():4.1f}%)"))
    say("\n   detections kept by detection size: n (share matching an official plume)")
    for name, _ in RULES:
        d_ = det[name]
        say(f"   {name:42s} | " + " | ".join(f"{z} {d_['by'][z][0]:6d} ({100 * d_['by'][z][1] / max(d_['by'][z][0], 1):3.0f}%)" for z in SZ if z in d_["by"]))
    say("\n   added detections rescued by the containment rule (whole-plume proposals): " + " | ".join(f"{name.split(' (')[0]}: {det[name]['n_contain_new']}" for name, _ in RULES[1:]))
    Path(out).write_text("\n".join(L) + "\n")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
