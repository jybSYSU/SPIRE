#!/usr/bin/env python3
"""Heights of the merged product (v2, nb, v2c, nbc), read from the per-pair tables of product_validate.py:
  --old-plumes  the pairs scored on product v2 (before the containment exception and the azimuth fix)
  --new-plumes  the pairs scored on the merged product
and from the product rows themselves (which detection changed its transport azimuth).

A. the azimuth fix: detections whose stored azimuth changed between the old row (v2 / nb) and the re-run row
   (v2c / nbc) -- direction error against the official line and height difference, before and after.
B. the containment exception: the rescued whole-plume detections (nms = 'containment') and their pieces.
C. the held-out sets of the earlier reports: the 125 library validation blocks and the 26 cases.

usage: python merged_heights.py --new-plumes results_auto/plumes_v2nbv2cnbc.csv
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import autochain as A  # noqa: E402


def load_rows(tags):
    """{(orbit, blk): row} of one or more comma-separated product tags (a later tag wins)."""
    rows = {}
    for tag in str(tags).split(","):
      for f in sorted(glob.glob(str(A.OUT / f"product_{tag}_p*.jsonl"))):
          for l in open(f):
              if l.strip():
                  try:
                      r = json.loads(l)
                  except ValueError:
                      continue
                  if "error" not in r:
                      rows[(r["orbit"], int(r["blk"]))] = r
      return rows


def fold(a, b):
    return np.abs((np.asarray(a, float) - np.asarray(b, float) + 180) % 360 - 180)


def stats(dh, daz):
    dh = np.asarray(dh, float); dh = dh[np.isfinite(dh)]; daz = np.asarray(daz, float); daz = daz[np.isfinite(daz)]
    if not len(dh):
        return "n 0"
    return (f"n {len(dh):5d}: bias {np.median(dh):+5.0f} MAD {np.median(np.abs(dh - np.median(dh))):4.0f} m, within 250 m {100 * (np.abs(dh) <= 250).mean():3.0f}%"
            + (f" | direction within 15/30 deg {100 * (daz <= 15).mean():3.0f}/{100 * (daz <= 30).mean():3.0f}%" if len(daz) else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-plumes", default=str(A.OUT / "plumes_v2.csv")); ap.add_argument("--new-plumes", required=True)
    ap.add_argument("--old-tags", default="v2,nb"); ap.add_argument("--new-tags", default="v2c,nbc"); ap.add_argument("--tol", type=float, default=1.0, help="degrees: the stored azimuth changed by more than this")
    ap.add_argument("--out", default=None, help="CSV of the azimuth-corrected pairs")
    ap.add_argument("--strip-csv", default=str(A.OUT / "product_v2+nb+v2c+nbc_strip.csv"), help="the standard evaluation's table (detection of the held-out sets)")
    ap.add_argument("--sets", default="libv2,cases", help="held-out sets to report (part C)")
    a = ap.parse_args()
    old_p = pd.read_csv(a.old_plumes, dtype={"orbit": str}); old_p["orbit"] = old_p.orbit.str.zfill(6)
    new_p = pd.read_csv(a.new_plumes, dtype={"orbit": str}); new_p["orbit"] = new_p.orbit.str.zfill(6)
    for df in (old_p, new_p):
        df["blk"] = df.blk.astype(int); df["plume"] = df.plume.astype(int); df["rank"] = df["rank"].astype(int)
    key = ["orbit", "blk", "plume", "rank"]
    both = old_p[key + ["dh", "daz", "n_wwnd", "h_auto"]].merge(new_p[key + ["dh", "daz", "n_wwnd", "h_auto", "nms", "part_of"]], on=key, suffixes=("_old", "_new"), how="inner")
    old_rows, new_rows = load_rows(a.old_tags), load_rows(a.new_tags)
    az_new = {}
    for (o, b), r in new_rows.items():
        for d in r["dets"]:
            if "error" not in d:
                az_new[(o, b, int(d["rank"]))] = d.get("az_axis")
    az_old = {}
    for (o, b), r in old_rows.items():
        for d in r["dets"]:
            if "error" not in d:
                az_old[(o, b, int(d["rank"]))] = d.get("az_axis")
    both["d_az"] = [fold(az_new.get(k, np.nan), az_old.get(k, np.nan)) if az_new.get(k) is not None and az_old.get(k) is not None else np.nan for k in zip(both.orbit, both.blk, both["rank"])]
    both["moved"] = both.d_az > a.tol
    L = [f"== heights of the merged product against the v2 rows: {len(both)} matched detection x official plume pairs scored in both tables"]
    L.append(f"   all pairs scored in both:        old {stats(both.dh_old, both.daz_old)}")
    L.append(f"   {'':32s} new {stats(both.dh_new, both.daz_new)}")
    mv = both[both.moved]
    L.append(f"A. the azimuth fix: {len(mv)} matched pairs whose transport azimuth moved by more than {a.tol:.0f} deg (median move {mv.d_az.median():.0f} deg)")
    L.append(f"   azimuth moved ({len(mv):5d} pairs):   old {stats(mv.dh_old, mv.daz_old)}")
    L.append(f"   {'':32s} new {stats(mv.dh_new, mv.daz_new)}")
    better = int((mv.dh_new.abs() < mv.dh_old.abs()).sum()); worse = int((mv.dh_new.abs() > mv.dh_old.abs()).sum())
    L.append(f"   height error smaller in {better}, larger in {worse}, equal in {int((mv.dh_new.abs() == mv.dh_old.abs()).sum())} | W/Wnd points median {mv.n_wwnd_old.median():.0f} -> {mv.n_wwnd_new.median():.0f} | moved > 30 deg in {int((mv.d_az > 30).sum())}")
    big = mv[mv.d_az > 30]
    if len(big):
        L.append(f"   moved > 30 deg ({len(big)}): old {stats(big.dh_old, big.daz_old)}")
        L.append(f"   {'':32s} new {stats(big.dh_new, big.daz_new)}")
    rs = new_p[new_p.nms.fillna("") == "containment"]
    L.append(f"B. the containment exception: whole plumes rescued (nms = 'containment'): {len(rs)} matched pairs | gate (>= 3 W/Wnd points) {100 * rs.gate.astype(bool).mean():.0f}% | heights {stats(rs.dh, rs.daz)}"
             f" | >= 1000 km2 official plumes: n {int((rs.km2_official >= 1000).sum())}, {stats(rs[rs.km2_official >= 1000].dh, rs[rs.km2_official >= 1000].daz)}")
    pc = new_p[new_p.part_of.astype(bool)]
    if len(pc):
        L.append(f"   their pieces (part_of set): n {len(pc)} | heights {stats(pc.dh, pc.daz)}")
    nb_moved = sum(1 for k, v in az_new.items() if k in az_old and az_old[k] is not None and v is not None and fold(v, az_old[k]) > a.tol)
    n_lib = len(set((o, b) for o, b in zip(mv.orbit, mv.blk)))
    L.append(f"   detections whose azimuth moved, all product rows: {nb_moved} (matched to an official plume: {len(mv)} pairs in {n_lib} blocks)")
    res = new_p[~new_p.nms.fillna("").eq("containment") & ~new_p.part_of.astype(bool)]
    L.append(f"   ordinary detections (neither rescued whole nor piece): n {len(res)} | heights {stats(res.dh, res.daz)}")
    def keys_of(name):
        if name == "libv2":
            return {(json.loads(l)["orbit"], int(json.loads(l)["blk"])) for l in open(A.OUT / "libv2_val_v2.jsonl") if l.strip()}
        return {(r["orbit"], int(r["blk"])) for r in json.load(open(A.OUT / "batch_auto2.json"))}
    std = pd.read_csv(a.strip_csv, dtype={"orbit": str}); std["orbit"] = std.orbit.str.zfill(6); std["blk"] = std.blk.astype(int); std["j"] = std.j.astype(int)
    for name in a.sets.split(","):
        keys = keys_of(name)
        q = new_p[[k in keys for k in zip(new_p.orbit, new_p.blk)]].drop_duplicates(["orbit", "blk", "plume", "rank"])
        sq = std[[k in keys for k in zip(std.orbit, std.blk)]]
        per = sq.groupby(["orbit", "blk", "j"]).agg(any_=("nogate_any", "max"), g3=("g3_any", "max"), big=("km2", "first"))
        seen, g3 = per.any_ > 0.3, per.g3 > 0.3
        best = q.sort_values("iou", ascending=False).drop_duplicates(["orbit", "blk", "plume"])
        L.append(f"C. {'125 library validation blocks' if name == 'libv2' else '26 cases'}: {len(keys)} blocks, {len(per)} official plumes ({int((per.big >= 1000).sum())} >= 1000 km2) | whole x any, score > 0.5: {int(seen.sum())} ({100 * seen.mean():.0f}%); gate >= 3: {int(g3.sum())} ({100 * g3.mean():.0f}%)"
                 f" | heights, all matched pairs (n {len(q)}): bias {np.median(q.dh.dropna()):+.0f} MAD {np.median(np.abs(q.dh.dropna() - np.median(q.dh.dropna()))):.0f} m, within 250 m {100 * (q.dh.dropna().abs() <= 250).mean():.0f}%"
                 f" | one per official plume (best detection): {stats(best.dh, best.daz)}")
    text = "\n".join(L); print(text, flush=True)
    Path(a.out or str(a.new_plumes).replace(".csv", "_merged_heights.txt")).write_text(text + "\n")
    if a.out:
        mv.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
