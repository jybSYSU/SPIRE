#!/usr/bin/env python3
"""Collect the chain v3 product rows (results_auto/product_<tag>_p*.jsonl) into one CSV of plumes, a GeoJSON of
the polygons, and a summary by month: blocks run, detections, gate pass rate, heights.

--tag takes several comma-separated tags (e.g. v2,v2c): a block's row of a later tag replaces its row of an earlier
one -- v2c = the blocks re-run with the containment exception to NMS (auto_rcnn.py --only-extra), v2 = the rest.
Columns on the exception: nms ('containment' for a whole-plume proposal it rescued), holds / part_of (the ranks of
the pieces a whole holds / of the wholes a piece belongs to).  Failed detections remain in the CSV with gate=False,
status and error fields; --gate restricts the output to usable height products.

usage: python product_report.py --tag v2,v2c [--gate] [--out results_auto/product_v2+v2c.csv] [--geojson]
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
import det_lib as D  # noqa: E402

COLS = ["orbit", "blk", "utc", "month", "rank", "score", "area_km2", "area_polygon_km2", "gate", "status", "error_stage", "error", "origin_fire", "az_axis", "n_grid_points", "n_points", "n_wwnd", "n_nownd",
        "wwnd_median_m", "nownd_median_m", "origin_vertex_lon", "origin_vertex_lat", "nms", "holds", "part_of", "minx_file"]   # origin vertex = polygon end the direction line starts from (not a fire location)


def load(tag, gate=None, tau=None):
    month = {(r["orbit"], r["blk"]): r["month"] for r in D.load_index(None)}
    rows, blocks, errs = [], {}, 0
    for t in str(tag).split(","):                               # a later tag's rows replace an earlier one's for the same block
        for f in sorted(glob.glob(str(A.OUT / f"product_{t}_p*.jsonl"))):
            for l in open(f):
                if not l.strip():
                    continue
                try:
                    r = json.loads(l)
                except ValueError:
                    continue                                     # a part still being written
                if "error" in r:
                    errs += 1; continue
                r["_tag"] = t
                blocks[(r["orbit"], r["blk"])] = r
    for (o, b), r in blocks.items():
        for d in r["dets"]:
            if (gate and not d.get("gate")) or (tau and d["s2"] <= tau):
                continue
            rows.append(dict(orbit=o, blk=b, utc=r["utc"], month=month.get((o, b)), rank=d["rank"], score=d["s2"], area_km2=d["area_km2"], area_polygon_km2=d.get("area_polygon_km2"),
                             gate=bool(d.get("gate")), status=d.get("status") or ("error" if "error" in d else None), error_stage=d.get("error_stage"), error=d.get("error"),
                             origin_fire=d.get("origin_fire"), az_axis=d.get("az_axis"), n_grid_points=d.get("n_grid_points"), n_points=d.get("n_points"), n_wwnd=d.get("n_wwnd"), n_nownd=d.get("n_nownd"),
                             wwnd_median_m=None if d.get("wwnd_median") is None else round(d["wwnd_median"]), nownd_median_m=None if d.get("nownd_median") is None else round(d["nownd_median"]),
                             origin_vertex_lon=d.get("source_lon"), origin_vertex_lat=d.get("source_lat"), nms=d.get("nms"),
                             holds=(";".join(str(x) for x in d["contains"]) if d.get("contains") else None), part_of=(";".join(str(x) for x in d["part_of"]) if d.get("part_of") else None),
                             tag=r["_tag"], minx_file=d.get("file"), poly=r["polygons"][d["rank"] - 1]))
    return pd.DataFrame(rows), blocks, errs


def to_geojson(df, dest):
    """Polygons in lon/lat (block geometry via autochain.Geo; one Geo per block)."""
    feats, geos = [], {}
    for _, r in df.iterrows():
        key = (str(r["orbit"]), int(r["blk"]))
        if key not in geos:
            geos[key] = A.Geo(*key)
        lon, lat, _h = geos[key].at(np.asarray(r["poly"], float)[:, 0], np.asarray(r["poly"], float)[:, 1])
        ring = [[float(x), float(y)] for x, y in zip(np.append(lon, lon[0]), np.append(lat, lat[0]))]
        feats.append(dict(type="Feature", geometry=dict(type="Polygon", coordinates=[ring]),
                          properties={k: (None if (isinstance(r[k], float) and np.isnan(r[k])) else (r[k] if not isinstance(r[k], (np.integer, np.floating)) else r[k].item()))
                                      for k in COLS if k not in ("minx_file",)}))
    json.dump(dict(type="FeatureCollection", features=feats), open(dest, "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="lib"); ap.add_argument("--gate", action="store_true"); ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--out", default=None); ap.add_argument("--geojson", action="store_true")
    a = ap.parse_args()
    df, blocks, errs = load(a.tag, a.gate, a.tau)
    secs = np.array([r["secs"] for r in blocks.values() if r.get("secs")])
    n_det = sum(r["n_det"] for r in blocks.values()); n_gate = sum(r.get("n_gate", 0) for r in blocks.values())
    by_tag = pd.Series([r["_tag"] for r in blocks.values()]).value_counts().to_dict()
    print("blocks per tag (a later tag replaces an earlier one's block):", by_tag)
    if "nms" in df:
        e = df[df.nms == "containment"]
        print(f"whole-plume proposals rescued by the containment exception: {len(e)} detections | score median {e.score.median() if len(e) else float('nan'):.2f} | area median {e.area_km2.median() if len(e) else float('nan'):.0f} km2 | "
              f"gate {100 * e.gate.mean() if len(e) else float('nan'):.0f}% | pieces belonging to one: {int(df.part_of.notna().sum())}")
    print(f"blocks run {len(blocks)} ({errs} error rows) | {np.median(secs):.0f} s per block median, {secs.sum() / 3600:.1f} h total | detections {n_det}, gate pass {n_gate} ({100 * n_gate / max(n_det, 1):.0f}%)")
    if df.empty:
        print("no plumes"); return
    df["ob"] = df["orbit"].astype(str) + "-" + df["blk"].astype(str)          # a block = (orbit, blk)
    all_blocks = pd.Series([r["month"] for r in D.load_index(None)]).value_counts()   # every library block of the month, zero detections included
    by = df.groupby("month").agg(blocks=("ob", "nunique"), plumes=("score", "size"), gate=("gate", "mean"), score=("score", "median"), area=("area_km2", "median"), h=("wwnd_median_m", "median"))
    by.insert(0, "lib_blocks", [int(all_blocks.get(m, 0)) for m in by.index])
    by["gate"] = (100 * by["gate"]).round(0); by["score"] = by["score"].round(2); by["area"] = by["area"].round(0); by["h"] = by["h"].round(0)
    print(by.to_string())
    g = df[df["gate"] == True] if "gate" in df else df
    print(f"\nheights of gate-passing plumes with wind-corrected points ({g['wwnd_median_m'].notna().sum()}): median {g['wwnd_median_m'].median():.0f} m, "
          f"p10 {g['wwnd_median_m'].quantile(0.1):.0f}, p90 {g['wwnd_median_m'].quantile(0.9):.0f}; origin_fire inside {100 * (g['origin_fire'] == 'inside').mean():.0f}%")
    out = a.out or str(A.OUT / f"product_{a.tag.replace(',', '+')}.csv")
    df.drop(columns=["poly", "ob"]).to_csv(out, index=False); print("wrote", out, len(df), "plumes")
    if a.geojson:
        to_geojson(df, out.replace(".csv", ".geojson")); print("wrote", out.replace(".csv", ".geojson"))


if __name__ == "__main__":
    main()
