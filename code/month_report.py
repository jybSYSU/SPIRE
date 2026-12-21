#!/usr/bin/env python3
"""One month without a manual reference (the July 2021 pilot and its v1.1 rerun): the summary of Section 3.3 of the
manuscript, from the product rows alone.

Input: the product files of one run (any paths; a block's last row without error is kept).  Output: a CSV with one row
per detection (the columns of product_report.py), a JSON and a text with
  blocks: expected (if --expected is given), rows, block-level errors, detection-level errors;
  detections by number of wind-corrected points (0, 1-2, >= 3 = the height gate), gate rate;
  median and quartiles of the wind-corrected median height: of the detections with at least one point, and of the gated;
  by fire association (origin_fire): n, share, gate rate, median gated height;
  by score band (0.5 and above against the added ones): n, gate rate, median gated height.  The band follows the rule of the
  operating point, not the stored score: with --fixed-product (the rows of the same blocks at the fixed threshold 0.5, e.g.
  the earlier run of the pilot) a detection that reads 0.500 and is not among those rows has a score below 0.5 and is one of
  the added detections (scores are stored rounded to three decimals).
The heights are the per-detection medians rounded to metres, as in the CSV of 2026-12-05.

usage: python month_report.py --product a.jsonl [b.jsonl ...] --month 2021-07 --expected 4404 --out-prefix results/.../v11_2021_07 [--fixed-product c.jsonl]
"""
import argparse
import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def vkey(v):
    return None if v is None else tuple(sorted((round(float(x), 1), round(float(y), 1)) for x, y in v))


def below_half(rows, fixed_rows):
    """(orbit, blk, rank) of the detections of `rows` whose score is below 0.5 although they read 0.500: not among the rows of
    `fixed_rows` (the same blocks at the fixed threshold 0.5, which holds every detection with a score of 0.5 or more)."""
    out = set()
    for key, r in rows.items():
        read = [(int(d["rank"]), vkey(r["polygons"][i]) if i < len(r.get("polygons") or []) else None) for i, d in enumerate(r.get("dets") or []) if round(float(d["s2"]), 3) == 0.5]
        if not read:
            continue
        f = fixed_rows.get(key)
        have = Counter((vkey(f["polygons"][i]) if i < len(f.get("polygons") or []) else None) for i, d in enumerate(f.get("dets") or []) if round(float(d["s2"]), 3) == 0.5) if f is not None else Counter()
        for rk, k in read:
            if have[k] > 0:
                have[k] -= 1
            else:
                out.add((key[0], key[1], rk))
    return out


def load(paths):
    rows = {}
    n_lines = 0
    for pat in paths:
        for p in sorted(glob.glob(pat)):
            for l in open(p):
                if l.strip():
                    n_lines += 1
                    r = json.loads(l)
                    rows[(str(r["orbit"]).zfill(6), int(r["blk"]))] = r          # the last row of a block wins
    return rows, n_lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--product", nargs="+", required=True)
    ap.add_argument("--month", default="2021-07")
    ap.add_argument("--expected", type=int, default=0, help="blocks the run should have")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--fixed-product", nargs="+", default=None, help="product rows of the same blocks made at the fixed threshold 0.5 (the operating point of SPIRE 1.0): a detection that reads 0.500 and is not among them has a score below 0.5 and counts as added")
    a = ap.parse_args()
    rows, n_lines = load(a.product)
    blocks = [r for r in rows.values() if "error" not in r]
    block_errors = len(rows) - len(blocks)
    half = below_half(rows, load(a.fixed_product)[0]) if a.fixed_product else set()
    recs = []
    for r in blocks:
        for d in r["dets"]:
            recs.append(dict(orbit=str(r["orbit"]).zfill(6), blk=r["blk"], utc=r["utc"], month=a.month, rank=d["rank"], score=d["s2"], area_km2=d["area_km2"],
                             added=bool(float(d["s2"]) < 0.5 or (str(r["orbit"]).zfill(6), int(r["blk"]), int(d["rank"])) in half),
                             area_polygon_km2=d.get("area_polygon_km2"), gate=bool(d.get("gate")), status=d.get("status") or ("error" if "error" in d else None),
                             error_stage=d.get("error_stage"), error=d.get("error"), origin_fire=d.get("origin_fire"), az_axis=d.get("az_axis"),
                             n_grid_points=d.get("n_grid_points"), n_points=d.get("n_points"), n_wwnd=d.get("n_wwnd"), n_nownd=d.get("n_nownd"),
                             wwnd_median_m=None if d.get("wwnd_median") is None else round(d["wwnd_median"]),
                             nownd_median_m=None if d.get("nownd_median") is None else round(d["nownd_median"]),
                             origin_vertex_lon=d.get("source_lon"), origin_vertex_lat=d.get("source_lat"), nms=d.get("nms"),
                             holds=(";".join(str(x) for x in d["contains"]) if d.get("contains") else None),
                             part_of=(";".join(str(x) for x in d["part_of"]) if d.get("part_of") else None), minx_file=d.get("file"),
                             poly=r["polygons"][d["rank"] - 1]))
    df = pd.DataFrame(recs)
    det_errors = int((df.status == "error").sum()) if len(df) else 0
    nw = df.n_wwnd.fillna(0).astype(int).to_numpy() if len(df) else np.zeros(0, int)
    n = len(df)
    ge05 = (~df.added).to_numpy() if n else np.zeros(0, bool)                  # the band of the operating point's rule
    out = dict(score_boundary=dict(fixed_product=a.fixed_product, reads_0p500=int((df.score == 0.5).sum()) if n else 0, reads_0p500_added=int(len(half))) if a.fixed_product else None, month=a.month, product=a.product, blocks_expected=a.expected or None, product_lines=n_lines, blocks_with_row=len(rows), blocks_run=len(blocks),
               block_errors=block_errors, blocks_with_detections=int(sum(r.get("n_det", 0) > 0 for r in blocks)),
               blocks_without_fire=int(sum(r.get("n_fires", 0) == 0 for r in blocks)),
               detections=n, detection_errors=det_errors, detections_ge05=int(ge05.sum()), detections_03_05=int((~ge05).sum()) if n else 0,
               wind_corrected_points=int(nw.sum()), zero_wind_points=int(df.n_nownd.fillna(0).sum()) if n else 0,
               with_zero_points=int((nw == 0).sum()), with_1_2_points=int(((nw >= 1) & (nw <= 2)).sum()), gated=int((nw >= 3).sum()),
               gate_rate_pct=round(100 * (nw >= 3).mean(), 1) if n else None,
               score_median=float(df.score.median()) if n else None, area_km2_median=float(df.area_km2.median()) if n else None)

    def heights(sel, name):
        x = df[sel] if n else df
        v = x.wwnd_median_m.dropna()
        q1, q2, q3 = (v.quantile([0.25, 0.5, 0.75]).tolist() if len(v) else [None] * 3)
        out[name] = dict(n=int(len(v)), median_m=q2, q1_m=q1, q3_m=q3)

    heights(nw >= 1, "height_any_valid_point")
    heights(nw >= 3, "height_gated")
    strat = {}
    for k in ("inside", "near", "none"):
        sel = (df.origin_fire == k).to_numpy() if n else np.zeros(0, bool)
        g = sel & (nw >= 3)
        v = df[g].wwnd_median_m.dropna() if n else pd.Series(dtype=float)
        strat[k] = dict(n=int(sel.sum()), share_pct=round(100 * sel.sum() / n, 1) if n else None, gated=int(g.sum()),
                        gate_rate_pct=round(100 * g.sum() / sel.sum(), 1) if sel.sum() else None,
                        median_gated_m=float(v.median()) if len(v) else None)
    out["by_fire_association"] = strat
    out["origin_fire_values"] = dict(Counter(df.origin_fire.fillna("nan").tolist())) if n else {}
    out["status"] = dict(Counter(df.status.fillna("nan").tolist())) if n else {}
    out["gated_by_score_band"] = {"ge05": dict(n=int(ge05.sum()), gated=int((ge05 & (nw >= 3)).sum())),
                                  "03_05": dict(n=int((~ge05).sum()), gated=int(((~ge05) & (nw >= 3)).sum()))} if n else {}
    out["by_score_band"] = {b: dict(n=int((ge05 if b == "ge05" else ~ge05).sum()),
                                    median_gated_m=(float(df[(ge05 if b == "ge05" else ~ge05) & (nw >= 3)].wwnd_median_m.dropna().median()) or None))
                            for b in ("ge05", "03_05")} if n else {}
    pre = Path(a.out_prefix)
    pre.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["poly"]).to_csv(f"{pre}_plumes.csv", index=False)
    json.dump(out, open(f"{pre}_summary.json", "w"), indent=1)
    L = [f"month {a.month}: blocks with a row {out['blocks_with_row']}" + (f" of {a.expected} expected" if a.expected else "") + f"; block-level errors {block_errors}; lines {n_lines}",
         f"detections {n} (above 0.5: {out['detections_ge05']}, 0.3-0.5: {out['detections_03_05']}" + (f"; {len(half)} of the {out['score_boundary']['reads_0p500']} that read 0.500 have a score below 0.5 and count as added" if a.fixed_product else "") + f"); detection-level errors {det_errors}; wind-corrected points {out['wind_corrected_points']}, zero-wind points {out['zero_wind_points']}",
         f"points per detection: none {out['with_zero_points']} ({100 * out['with_zero_points'] / max(n, 1):.1f}%), 1-2 {out['with_1_2_points']} ({100 * out['with_1_2_points'] / max(n, 1):.1f}%), >= 3 (gated) {out['gated']} ({out['gate_rate_pct']}%)",
         f"height (wind-corrected median of the detection), detections with a point: n {out['height_any_valid_point']['n']}, median {out['height_any_valid_point']['median_m']}, IQR {out['height_any_valid_point']['q1_m']}-{out['height_any_valid_point']['q3_m']}; gated: n {out['height_gated']['n']}, median {out['height_gated']['median_m']}, IQR {out['height_gated']['q1_m']}-{out['height_gated']['q3_m']}"]
    for k, v in strat.items():
        L.append(f"fire {k}: n {v['n']} ({v['share_pct']}%), gated {v['gated']} ({v['gate_rate_pct']}%), median gated height {v['median_gated_m']}")
    for b, v in out["by_score_band"].items():
        L.append(f"score band {b}: n {v['n']}, gated {out['gated_by_score_band'][b]['gated']} ({100 * out['gated_by_score_band'][b]['gated'] / max(v['n'], 1):.1f}%), median gated height {v['median_gated_m']}")
    Path(f"{pre}_summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print("wrote", f"{pre}_plumes.csv", f"{pre}_summary.json", f"{pre}_summary.txt")


if __name__ == "__main__":
    main()
