#!/usr/bin/env python3
"""Validate the chain v3 product against the official record on every block that has one: official plumes
detected (IoU > 0.3 on the 1.1 km grid), detections matching, and for the matched plumes the height difference
(automatic plume-median W/Wnd above terrain vs the official median) and the direction difference.  Works on a
partial run; repeat with the run finished.

Criterion: block by block.  An official plume that crosses a block edge is rasterised on its own block, so only its
in-block part is the reference and only this block's detections can match it (a sliver match counts as detected; the body
found on the neighbouring block counts as an unmatched detection there).  The whole-plume standard, in which big plumes
score much lower (55 % against 63 % for >= 1000 km2), is product_validate_strip.py.  Each line prints how many plumes of
the set cross an edge / are >= 1000 km2.  The height statistics are per matched pair and are not affected by the choice.

Heights are reported twice: per matched detection x official plume pair (the historical line) and per official plume
with its best-matching detection (a plume counted once when the containment exception to NMS keeps both a piece of it
and its whole extent; those two are also split in the summary).

usage: python product_validate.py --tag v2,v2c [--gate] [--min-score 0.5] [--blocks FILE] [--procs 8] [--plumes out.csv]
"""
import argparse
import glob
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402
import autochain as A  # noqa: E402

COUNTS = ("blocks", "official", "cross", "big", "cross_detected", "big_detected", "detected", "detections", "correct", "unread", "dedup_differs", "twin_pairs")
LISTS = ("dh", "daz", "dh_plume", "daz_plume", "rows")


def grid_of(verts):
    m = np.zeros((512, 2048), np.uint8); cv2.fillPoly(m, [np.round(np.asarray(verts)).astype(np.int32)], 1)
    return m.reshape(A.NROW, A.BAND, A.NCOL, A.BAND).max(axis=(1, 3))


def load_official(orbit, blk, path):
    return A.distinct_official(A.block_official(path, orbit, blk))


def score(job):
    """Counts and height differences of one block (runs in a worker process: parsing the official file is the cost)."""
    orbit, blk, r, path, min_score, gate = job
    n_err = len(A.BLOCK_ERRORS)
    raw = A.block_official(path, orbit, blk)
    offs = A.complete_heights(raw, A.distinct_official(raw))                # one record per digitised plume, told apart on the old mapping (autochain.distinct_official); official heights from the other-band twin where the file has none (autochain.complete_heights, 12-03)
    unread = len(A.BLOCK_ERRORS) - n_err                                   # official files of the block that could not be read or placed (autochain.block_official)
    differs = int(any(A.dedup_differs(raw)))                               # the old mapping's rule and the corrected mask's rule do not give the same set of plumes
    if not offs and not unread:                                            # nothing to score (a block whose files could not be read still counts as unread)
        return None
    c = dict.fromkeys(COUNTS, 0); c.update({k: [] for k in LISTS}); c["blocks"] = 1; c["unread"] = unread; c["dedup_differs"] = differs
    geo = A.Geo(orbit, blk)
    dets = [d for d in r["dets"] if d["s2"] > min_score and (gate < 0 or (d.get("n_wwnd") or 0) >= gate)]
    grids = [grid_of(r["polygons"][d["rank"] - 1]) for d in dets]
    iou = np.array([[A.grid_iou(g, o["g"]) for o in offs] for g in grids]).reshape(len(dets), len(offs))      # detections x official plumes
    cross = np.array([bool(np.any(o["poly"][:, 2] != blk)) for o in offs])            # the polygon leaves the block: scored on its in-block part here
    big = np.array([float(o.get("km2_official") or 0) >= 1000 for o in offs])
    seen = (iou > 0.3).any(0) if len(dets) else np.zeros(len(offs), bool)
    c.update(official=len(offs), cross=int(cross.sum()), big=int(big.sum()), detected=int(seen.sum()), detections=len(dets),
             cross_detected=int((seen & cross).sum()), big_detected=int((seen & big).sum()), correct=int((iou > 0.3).sum()))
    off_med = [float(np.median(o["res"][o["res"][:, 10] > -1000, 10] - o["res"][o["res"][:, 10] > -1000, 8])) if (o["res"][:, 10] > -1000).any() else None for o in offs]   # official median W/Wnd above terrain
    off_az = [geo.azimuth(o["direc"][0][3:5], o["direc"][-1][3:5]) if len(o["direc"]) >= 2 else None for o in offs]
    def diff(d, i):                                                                       # height and direction difference of a detection against official plume i
        area = float(offs[i].get("km2_official") or 0) or (d.get("area_km2") or 0.0)       # size = official area (whole plume)
        dh = d["wwnd_median"] - off_med[i] if (d.get("wwnd_median") is not None and off_med[i] is not None) else None
        daz = abs((d["az_axis"] - off_az[i] + 180) % 360 - 180) if (d.get("az_axis") is not None and off_az[i] is not None) else None
        return area, dh, daz
    best_det = iou.argmax(0) if len(dets) else np.zeros(0, int)                          # the best-matching detection of every official plume
    for j, (d, g) in enumerate(zip(dets, grids)):                                         # every matched detection x official plume pair
        i = int(iou[j].argmax()) if len(offs) else -1
        if i < 0 or iou[j, i] <= 0.3:
            continue
        area, dh, daz = diff(d, i)
        if dh is not None:
            c["dh"].append((dh, area))
        if daz is not None:
            c["daz"].append(daz)
        c["rows"].append(dict(orbit=orbit, blk=blk, file=Path(offs[i]["file"]).name, plume=i, iou=round(float(iou[j, i]), 3), km2_official=area, cross=bool(cross[i]), rank=d["rank"], score=d["s2"],
                              nms=d.get("nms"), part_of=bool(d.get("part_of")), gate=bool(d.get("gate")), area_km2=d.get("area_km2"), n_wwnd=d.get("n_wwnd"), n_points=d.get("n_points"),
                              h_auto=d.get("wwnd_median"), h_official=off_med[i], dh=dh, daz=daz, best_for_plume=bool(best_det[i] == j), height_twin=offs[i]["height_twin"]))
        if dh is not None and offs[i]["height_twin"]:
            c["twin_pairs"] += 1
    for i in np.where(seen)[0]:                                                           # one sample per official plume: its best-matching detection
        d = dets[int(best_det[i])]
        area, dh, daz = diff(d, int(i))
        if dh is not None:
            c["dh_plume"].append((dh, area, d.get("nms") or "", bool(d.get("part_of"))))
        if daz is not None:
            c["daz_plume"].append(daz)
    return (orbit, blk), c


def safe(job):
    """score() never raises: an exception inside a worker would otherwise end the result loop silently (StopIteration)."""
    try:
        return score(job), None
    except Exception as e:
        return None, f"{job[0]} block {job[1]}: {repr(e)[:140]}"


def blank():
    return {**dict.fromkeys(COUNTS, 0), **{k: [] for k in LISTS}}


def add(s, c):
    for k in COUNTS:
        s[k] += c[k]
    for k in LISTS:
        s[k] += c[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="lib"); ap.add_argument("--gate", type=int, default=-1, help="gate: keep detections with at least this many W/Wnd points (-1 = no gate)")
    ap.add_argument("--min-score", type=float, default=0.5); ap.add_argument("--by-size", action="store_true", help="height bias / MAD by plume size class")
    ap.add_argument("--blocks", default=None, help="restrict to the blocks of a file ('orbit blk' per line), e.g. the ones re-run with the containment exception")
    ap.add_argument("--procs", type=int, default=1, help="worker processes for parsing the official files (8: the whole library in ~25 min instead of 3 h)")
    ap.add_argument("--plumes", default=None, help="CSV with one row per matched detection x official plume pair")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    paths = {}
    for month, odir, orbit, blk, kind, path in json.load(open(A.OUT / "library_index.json")):
        paths.setdefault((orbit, int(blk)), path)
    month_of = {}
    for l in open(str(PATHS.CHAIN_HOME / "det/blocks.jsonl")):
        try:
            r = json.loads(l); month_of[(r["orbit"], int(r["blk"]))] = r["month"]
        except Exception:
            pass
    only = {(l.split()[0], int(l.split()[1])) for l in open(a.blocks) if l.strip()} if a.blocks else None
    rows = {}
    for t in a.tag.split(","):                                 # a later tag's rows replace an earlier one's for the same block
        for f in sorted(glob.glob(str(A.OUT / f"product_{t}_p*.jsonl"))):
            for l in open(f):
                if l.strip():
                    try:
                        r = json.loads(l)
                    except ValueError:
                        continue                             # a part still being written
                    if "error" not in r and (r["orbit"], int(r["blk"])) in paths and (only is None or (r["orbit"], int(r["blk"])) in only):
                        rows[(r["orbit"], int(r["blk"]))] = r
    stats, tot, t0, n = {}, blank(), time.time(), 0
    jobs = [(o, b, r, paths[(o, b)], a.min_score, a.gate) for (o, b), r in sorted(rows.items())]
    nerr = 0
    if a.procs > 1:
        pool = mp.get_context("fork").Pool(a.procs); results = pool.imap_unordered(safe, jobs, chunksize=8)
    else:
        results = map(safe, jobs)
    for res, err in results:
        if err is not None:
            nerr += 1
            if nerr <= 5:
                print("error", err, flush=True)
            continue
        if res is None:
            continue
        (o, b), c = res
        m = month_of.get((o, b), "?")
        add(stats.setdefault(m, blank()), c); add(tot, c)
        n += 1
        if n % 1000 == 0:
            print(f"[{n}/{len(jobs)}] {time.time() - t0:.0f} s", flush=True)
    print(f"scored {n} blocks with an official record of {len(jobs)} product blocks ({nerr} errors; no official plumes in the rest)", flush=True)
    if a.procs > 1:
        pool.close(); pool.join()
    def line(name, s, by_size=False):
        pairs = np.array(s["dh"]).reshape(-1, 2) if len(s["dh"]) else np.zeros((0, 2))
        dh, daz = pairs[:, 0] if len(pairs) else np.zeros(0), np.array(s["daz"])
        P, R = s["correct"] / max(s["detections"], 1), s["detected"] / max(s["official"], 1)
        h = f"heights n {len(dh)}: bias {np.median(dh):+.0f} MAD {np.median(np.abs(dh - np.median(dh))):.0f} m, within 250 m {100 * (np.abs(dh) <= 250).mean():.0f}%" if len(dh) else "heights n 0"
        if by_size and len(pairs):
            h += " | by official area: " + " | ".join(f"{lab}: n {len(q)}, {np.median(q[:, 0]):+.0f}/{np.median(np.abs(q[:, 0] - np.median(q[:, 0]))):.0f} m" for lab, q in
                                     (("<=100 km2", pairs[pairs[:, 1] <= 100]), ("100-500", pairs[(pairs[:, 1] > 100) & (pairs[:, 1] <= 500)]), (">500", pairs[pairs[:, 1] > 500])) if len(q))
        z = f"direction within 15/30 deg {100 * (daz <= 15).mean():.0f}/{100 * (daz <= 30).mean():.0f}%" if len(daz) else ""
        print(f"{name:18s} blocks {s['blocks']:5d} | official {s['official']:5d}, detected {s['detected']:5d} ({100 * R:3.0f}%) | detections {s['detections']:5d}, matching {s['correct']:5d} ({100 * P:3.0f}%) | {h} | {z}", flush=True)
    for m in sorted(stats):
        line(m, stats[m])
    line("ALL", tot, a.by_size)
    if len(tot["dh_plume"]):
        q = np.array(tot["dh_plume"], object).reshape(-1, 4)
        dh_all = q[:, 0].astype(float)
        say = f"per official plume (its best-matching detection), n {len(q)}: bias {np.median(dh_all):+.0f} MAD {np.median(np.abs(dh_all - np.median(dh_all))):.0f} m, within 250 m {100 * (np.abs(dh_all) <= 250).mean():.0f}%"
        for lab, sel in (("best match = a whole rescued by the containment exception", q[:, 2] == "containment"),
                         ("best match = a piece of such a whole", q[:, 3].astype(bool)),
                         ("best match = any other detection", (q[:, 2] != "containment") & ~q[:, 3].astype(bool))):
            v = dh_all[np.array(sel, bool)]
            if len(v):
                say += f"\n   {lab:56s} n {len(v):5d}: bias {np.median(v):+.0f} MAD {np.median(np.abs(v - np.median(v))):.0f} m, within 250 m {100 * (np.abs(v) <= 250).mean():.0f}%"
        print(say)
    print(f"criterion: block by block -- {tot['cross']} official plumes cross a block edge (in-block part detected in {tot['cross_detected']}, {100 * tot['cross_detected'] / max(tot['cross'], 1):.0f}%) and {tot['big']} are >= 1000 km2 "
          f"(in-block part detected in {tot['big_detected']}, {100 * tot['big_detected'] / max(tot['big'], 1):.0f}%); the whole-plume standard is product_validate_strip.py | {len(jobs)} blocks, {time.time() - t0:.0f} s")
    if tot["unread"]:
        print(f"WARNING: {tot['unread']} official files of blocks with a product run could not be read or placed and are missing from these counts")
    print(f"blocks in which the two rules for 'the same digitising' differ (old mapping against corrected mask, autochain.distinct_official): {tot['dedup_differs']}")
    print(f"matched pairs whose official heights come from the other-band twin of the same digitising (autochain.complete_heights; the column height_twin of the pairs table names the file): {tot['twin_pairs']}")
    if a.plumes and tot["rows"]:
        pd.DataFrame(tot["rows"]).to_csv(a.plumes, index=False); print("wrote", a.plumes, len(tot["rows"]), "matched pairs")
    if a.out:
        json.dump(dict(by_month={m: {k: (v if not isinstance(v, list) else None) for k, v in s.items()} for m, s in stats.items()}), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
