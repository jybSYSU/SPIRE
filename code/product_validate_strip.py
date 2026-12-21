#!/usr/bin/env python3
"""The standard validation of the product against the official record, in whole-plume terms.

An official plume is filed under one block (B) but its polygon may continue into B +- 1 with block-local lines.
The block-by-block validation (product_validate.py) rasterises that polygon on B's canvas, so only the part
inside B is the reference and only detections made on B's image can match it: a sliver match counts as
'detected', and the body that the detector found on B +- 1 counts as an unmatched detection there.  Here every
label plume is compared with the detections of every block its polygon touches, in the file block's frame (rows
line + 512 * (block - 1) at 275 m; samples with the cross-track stagger of the other block applied, see
autochain.block_shifts), IoU > 0.3 on the 1.1 km grid.  12-03: neighbouring blocks do NOT share the cross-track
samples (their grids are staggered by about 64 samples); until then the detections of the other blocks and the
part of the polygon lying there were left in their own block's grid, which slanted every polygon edge crossing
the block boundary and misplaced those detections by 17.6 km against the rest of the plume.
Per plume both scores are kept so the old numbers can be reproduced:
  clip = the in-block part of the polygon vs the file block's detections (product_validate.py's criterion)
  own  = the whole polygon vs the file block's detections
  any  = the whole polygon vs the detections of every block it touches       <-- the standard
  union= oracle merge of every detection touching the plume (upper bound of stitching fragments)

References: label index (det/blocks.jsonl: the distinct official polygons with cross_block / frac_in / split);
detections: product_<tag>_p*.jsonl of one or more tags (comma-separated, e.g. v2,nb: the library blocks and
their never-digitised neighbours).  Heights are not scored here (product_validate.py does that per block).

usage: python product_validate_strip.py --tags v2,nb --out results_auto/product_v2nb_strip.csv
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import autochain as A  # noqa: E402
import det_lib as D  # noqa: E402

H = 512                                                  # rows of a block at 275 m
GATES = dict(nogate=-1, g2=2, g3=3, g5=5)
SIZES = [0, 50, 100, 200, 500, 1000, 2000, 1e9]
LABELS = ["<50", "50-100", "100-200", "200-500", "500-1k", "1-2k", ">2k"]


def load_product(tag):
    """{(orbit, blk): row} of the product parts of one or more comma-separated tags (a later tag wins)."""
    rows = {}
    for t in str(tag).split(","):
        for f in sorted(glob.glob(str(A.OUT / f"product_{t}_p*.jsonl"))):
            for l in open(f):
                if l.strip():
                    try:
                        r = json.loads(l)
                    except ValueError:
                        continue                                   # a part still being written: its last line can be cut
                    if "error" not in r:
                        rows[(r["orbit"], int(r["blk"]))] = r
    return rows


def dets_of(rows, orbit, blk, min_score):
    """[(blk, rank, score, n_wwnd, verts (n, 2) at 275 m in the block frame)] of a block above the score."""
    r = rows.get((orbit, blk))
    if r is None:
        return []
    out = []
    for d in r["dets"]:
        if d["s2"] <= min_score or d["rank"] - 1 >= len(r["polygons"]):
            continue
        v = r["polygons"][d["rank"] - 1]
        if v is not None and len(v) >= 3:
            out.append((blk, d["rank"], d["s2"], d.get("n_wwnd") or 0, np.asarray(v, float)))
    return out


def grid(pts, win):
    """Rasterise polygon vertices (orbit frame, 275 m) in the window win = (r0, c0, r1, c1) (r0, c0 multiples of 4)
    and reduce to the 1.1 km grid."""
    r0, c0, r1, c1 = win
    m = np.zeros((r1 - r0, c1 - c0), np.uint8)
    cv2.fillPoly(m, [np.round(pts - [c0, r0]).astype(np.int32)], 1)
    return m.reshape(m.shape[0] // 4, 4, m.shape[1] // 4, 4).max(axis=(1, 3))


def iou(a, b):
    u = int((a | b).sum())
    return int((a & b).sum()) / u if u else 0.0


def snap(v, up=False):
    return int(np.ceil(v / 4) * 4) if up else int(np.floor(v / 4) * 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", "--tag", dest="tags", default="v2", help="product tags, comma-separated (e.g. v2,nb)")
    ap.add_argument("--min-score", type=float, default=0.5)
    ap.add_argument("--out", default=None, help="CSV of the per-plume scores (default results_auto/product_<tags>_strip.csv)")
    ap.add_argument("--report", default=None)
    a = ap.parse_args()
    name = a.tags.replace(",", "+")
    rows = load_product(a.tags)
    labels = [r for r in D.load_index(None) if r["plumes"]]
    print(f"product rows {len(rows)} blocks (tags {a.tags}); label blocks {len(labels)}", flush=True)
    det_cache = {}
    def dets(orbit, blk):
        if (orbit, blk) not in det_cache:
            det_cache[(orbit, blk)] = dets_of(rows, orbit, blk, a.min_score)
            if len(det_cache) > 4000:
                for k in list(det_cache)[:2000]:
                    del det_cache[k]
        return det_cache[(orbit, blk)]
    out_rows, matched = [], {}                             # (orbit, blk, rank) -> best IoU with any plume (own block / any block)
    t0 = time.time()
    for n, r in enumerate(labels, 1):
        orbit, b = r["orbit"], r["blk"]
        own = dets(orbit, b)
        for j, p in enumerate(r["plumes"]):
            poly = np.asarray(p["poly"], float)
            line_o = poly[:, 1] + H * (b - 1)
            rmin, rmax = float(line_o.min()), float(line_o.max())
            blocks = sorted(set(int(rmin // H) + 1 + k for k in range(int(rmax // H) - int(rmin // H) + 1)))
            if len(blocks) == 1:
                near = own
            else:                                   # a detection of another block lies in that block's grid: bring it into the file block's frame
                near = own + [d[:4] + (d[4] + [A.stag(orbit, d[0], b), 0.0],) for bb in blocks if bb != b for d in dets(orbit, bb)]
            cmin, cmax = float(poly[:, 0].min()), float(poly[:, 0].max())
            pr0, pr1, pc0, pc1 = rmin, rmax, cmin, cmax          # the plume's own bounding box
            for d in near:
                v = d[4]; dr0, dr1 = H * (d[0] - 1) + float(v[:, 1].min()), H * (d[0] - 1) + float(v[:, 1].max())
                if dr1 < pr0 - 8 or dr0 > pr1 + 8 or v[:, 0].max() < pc0 - 8 or v[:, 0].min() > pc1 + 8:
                    continue                                   # cannot touch the plume's bounding box
                # the window must hold the whole of every detection that touches the plume.  Until 11-30 only the columns were
                # extended: a detection reaching beyond the plume's bounding box along track was cut off there and its IoU
                # overstated (O044383-B048 plume 3: 0.53 against 0.21 on the full block).
                rmin, rmax = min(rmin, dr0), max(rmax, dr1)
                cmin, cmax = min(cmin, float(v[:, 0].min())), max(cmax, float(v[:, 0].max()))
            win = (snap(rmin - 8), max(snap(cmin - 8), 0), snap(rmax + 8, True), min(snap(cmax + 8, True), 2048))
            if win[2] - win[0] < 8 or win[3] - win[1] < 8:
                continue
            g = grid(np.stack([poly[:, 0], line_o], 1), win)                       # the whole polygon, in orbit coordinates
            rb0, rb1 = H * (b - 1) - win[0], H * b - win[0]                       # rows (275 m) of the file block inside the window
            g_clip = g.copy()                                                    # the same polygon cut at the block edges: product_validate.py's reference
            if rb0 > 0:
                g_clip[:rb0 // 4] = 0
            if rb1 < win[2] - win[0]:
                g_clip[max(rb1 // 4, 0):] = 0
            best = {k: 0.0 for k in [f"{gname}_{scope}" for gname in GATES for scope in ("clip", "own", "any", "union")]}
            U = {gname: None for gname in GATES}
            for d in near:
                v = d[4]; gd = grid(np.stack([v[:, 0], H * (d[0] - 1) + v[:, 1]], 1), win)
                val = iou(g, gd)
                key = (orbit, d[0], d[1])
                mm = matched.setdefault(key, {"blk_file": b, "blk_det": d[0], "own": 0.0, "any": 0.0, "score": d[2], "n_wwnd": d[3], "split": r["split"]})
                if d[0] == b:
                    mm["own"] = max(mm["own"], val)
                mm["any"] = max(mm["any"], val)
                for gname, gate in GATES.items():
                    if gate >= 0 and d[3] < gate:
                        continue
                    if d[0] == b:
                        best[f"{gname}_own"] = max(best[f"{gname}_own"], val); best[f"{gname}_clip"] = max(best[f"{gname}_clip"], iou(g_clip, gd))
                    best[f"{gname}_any"] = max(best[f"{gname}_any"], val)
                    if val > 0:                                  # touches the plume: oracle merge of the fragments across the edge
                        U[gname] = gd.copy() if U[gname] is None else (U[gname] | gd)
            for gname in GATES:
                best[f"{gname}_union"] = iou(g, U[gname]) if U[gname] is not None else 0.0
            out_rows.append(dict(orbit=orbit, blk=b, j=j, split=r["split"], month=r["month"], km2=float(p.get("km2_official") or p["km2_full"]), km2_in=p["km2"],
                                 km2_full=p["km2_full"], frac_in=p["frac_in"], cross_block=bool(p["cross_block"]), extent_px=p["extent_px"],
                                 n_blocks=len(blocks), n_missing=sum((orbit, bb) not in rows for bb in blocks), **best))
        if n % 4000 == 0:
            print(f"[{n}/{len(labels)}] {len(out_rows)} plumes, {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(out_rows)
    det = pd.DataFrame([dict(orbit=k[0], blk=k[1], rank=k[2], **v) for k, v in matched.items()])
    dest = a.out or str(A.OUT / f"product_{name}_strip.csv"); df.to_csv(dest, index=False)
    det.to_csv(dest.replace(".csv", "_dets.csv"), index=False)
    print("wrote", dest, len(df), "plumes;", len(det), "detections", f"{time.time() - t0:.0f} s", flush=True)
    report(df, det, a.report or dest.replace(".csv", ".txt"), a.tags)


def report(df, det, dest, tags):
    out = []
    def say(s=""):
        print(s, flush=True); out.append(s)
    pct = lambda m: f"{100 * m.mean():3.0f}%" if len(m) else "  -  "
    big = df.km2 >= 1000
    say(f"== STANDARD VALIDATION: product ({tags}) vs the official record, WHOLE plume x every block it touches (IoU > 0.3 on the 1.1 km grid)")
    say(f"   {len(df)} official plumes in {df.groupby(['orbit', 'blk']).ngroups} blocks with a record | {int((df.n_missing > 0).sum())} plumes touch a block without a product run")
    say("   gate      | detections | matching | precision | recall: all | inside one block | crossing an edge | >= 1000 km2 | F1")
    for gname, gate in GATES.items():
        dd = det if gate < 0 else det[det.n_wwnd >= gate]
        da = df[f"{gname}_any"] > 0.3; ca = int((dd["any"] > 0.3).sum()); P = ca / max(len(dd), 1)
        say(f"   {gname:9s} | {len(dd):6d} | {ca:6d} | {100 * P:3.0f}% | {pct(da)} | {pct(da[~df.cross_block])} (n {int((~df.cross_block).sum())}) | "
            f"{pct(da[df.cross_block])} (n {int(df.cross_block.sum())}) | {pct(da[big])} (n {int(big.sum())}) | {2 * P * da.mean() / max(P + da.mean(), 1e-9):.3f}")
    say("   (gate = minimum number of wind-corrected stereo heights of a detection; 'matching' = IoU > 0.3 with a whole official polygon;"
        " precision is a lower bound: many unmatched detections are plumes nobody digitised)")
    say("\n== the same detections under the old block-by-block criterion (for reading earlier reports)")
    for gname in ("nogate", "g3"):
        say(f"   {gname:6s}: in-block part x file block {pct(df[f'{gname}_clip'] > 0.3)} | whole polygon x file block {pct(df[f'{gname}_own'] > 0.3)} | whole x any touched block {pct(df[f'{gname}_any'] > 0.3)}"
            f"   | >= 1000 km2: {pct((df[f'{gname}_clip'] > 0.3)[big])} / {pct((df[f'{gname}_own'] > 0.3)[big])} / {pct((df[f'{gname}_any'] > 0.3)[big])}")
    say("\n== recall by official area (no gate): in-block part x file block -> whole x any touched block | of which crossing an edge (whole x any)")
    for lab in LABELS:
        d = df[df.km2.map(lambda k: True) & (pd.cut(df.km2, SIZES, labels=LABELS) == lab)]
        if len(d):
            q = d[d.cross_block]
            say(f"      {lab:8s} n {len(d):6d} | {pct(d.nogate_clip > 0.3)} -> {pct(d.nogate_any > 0.3)} | n {len(q):5d}: {pct(q.nogate_any > 0.3) if len(q) else '-'}")
    x = df[df.cross_block]
    say("\n== plumes crossing a block edge: were all the blocks they touch run?  (no gate)")
    for lab, m in (("every touched block has a product run", x.n_missing == 0), ("a touched block has no product run", x.n_missing > 0)):
        d = x[m]
        say(f"   {lab:38s} n {len(d):5d} | whole x any {pct(d.nogate_any > 0.3)} | >= 1000 km2 (n {int((d.km2 >= 1000).sum())}): {pct((d.nogate_any > 0.3)[d.km2 >= 1000])}")
    say("   by in-block share of the file block: n | in-block part x file block -> whole x any")
    for lab, d in x.groupby(pd.cut(x.frac_in, [-0.01, 0.1, 0.25, 0.5, 0.75, 1.01], labels=["<10%", "10-25%", "25-50%", "50-75%", ">75%"]), observed=True):
        say(f"      in-block {lab:7s} n {len(d):5d} | {pct(d.nogate_clip > 0.3)} -> {pct(d.nogate_any > 0.3)}")
    for gname in ("nogate", "g3"):
        du = df[f"{gname}_union"] > 0.3
        say(f"\n   oracle merge of all touching detections ({gname}): {pct(du)} | crossing an edge {pct(du[df.cross_block])} | >= 1000 km2 {pct(du[big])}"
            "   (what stitching the existing fragments could at most add)")
    say("\n== by block split (never trained on / model selection / trained on), no gate: whole x any | >= 1000 km2")
    for s, d in df.groupby("split"):
        say(f"      {s:5s} n {len(d):6d} | {pct(d.nogate_any > 0.3)} | n {int((d.km2 >= 1000).sum()):4d}: {pct((d.nogate_any > 0.3)[d.km2 >= 1000])}")
    Path(dest).write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
