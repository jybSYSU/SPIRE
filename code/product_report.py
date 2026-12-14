#!/usr/bin/env python3
"""Collect the chain v3 product rows (results_auto/product_<tag>_p*.jsonl) into one CSV of plumes, a GeoJSON of
the polygons, and a summary by month: blocks run, detections, gate pass rate, heights.

--tag takes several comma-separated tags (e.g. v2,v2c): a block's row of a later tag replaces its row of an earlier
one -- v2c = the blocks re-run with the containment exception to NMS (auto_rcnn.py --only-extra), v2 = the rest.
Columns on the exception: nms ('containment' for a whole-plume proposal it rescued), holds / part_of (the ranks of
the pieces a whole holds / of the wholes a piece belongs to).

usage: python product_report.py --tag v2,v2c [--gate] [--out results_auto/product_v2+v2c.csv] [--geojson]
New products can bypass the library index: --product-jsonl rows.jsonl --candidate-blocks candidate_blocks.csv.gz.
Their month comes from each block's UTC time; the executable candidate blocks are the monthly denominator.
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

COLS = ["orbit", "blk", "utc", "month", "rank", "score", "area_km2", "gate", "origin_fire", "az_axis", "n_points", "n_wwnd", "n_nownd",
        "wwnd_median_m", "nownd_median_m", "origin_vertex_lon", "origin_vertex_lat", "nms", "holds", "part_of", "minx_file"]   # origin vertex = polygon end the direction line starts from (not a fire location)


def read_candidates(path):
    candidates = pd.read_csv(path)
    required = {"orbit", "block", "period", "executable"}
    missing = required.difference(candidates.columns)
    if missing:
        raise ValueError(f"candidate blocks lack columns: {sorted(missing)}")
    if candidates["executable"].dtype == object:
        candidates["executable"] = candidates["executable"].astype(str).str.lower().eq("true")
    candidates = candidates[candidates["executable"]].copy()
    candidates["key"] = list(zip(candidates["orbit"].astype(str).str.zfill(6), candidates["block"].astype(int)))
    if candidates["key"].duplicated().any():
        raise ValueError("candidate blocks contain duplicate orbit/block keys")
    return candidates


def load(tag, gate=None, tau=None, product_jsonl=None, candidates=None):
    modern = product_jsonl is not None or candidates is not None
    month = {} if modern else {(str(r["orbit"]), int(r["blk"])): r["month"] for r in D.load_index(None)}
    wanted = None if candidates is None else set(candidates["key"])
    rows, blocks, errs = [], {}, 0
    sources = [(t, f) for t in str(tag).split(",") for f in sorted(glob.glob(str(A.OUT / f"product_{t}_p*.jsonl")))]
    if product_jsonl is not None:
        sources = [(Path(f).stem, f) for f in product_jsonl]
    for t, f in sources:
        for l in open(f):
            if not l.strip():
                continue
            try:
                r = json.loads(l)
            except ValueError:
                continue                                         # a part still being written
            key = (str(r["orbit"]).zfill(6), int(r["blk"]))
            if wanted is not None and key not in wanted:
                continue
            if "error" in r:
                errs += 1
                if not modern:
                    continue
            r["_tag"] = t
            if modern:
                timestamp = pd.to_datetime(r.get("utc"), format="%Y-%m-%d %H:%M", errors="coerce")
                if pd.isna(timestamp):
                    raise ValueError(f"invalid or missing UTC for {key}: {r.get('utc')!r}")
                r["_month"] = timestamp.strftime("%Y-%m")
            else:
                r["_month"] = month.get(key)
            r["_n_det_errors"] = sum("error" in d for d in r.get("dets", []))
            blocks[key] = r                                    # a later row of the same block replaces an earlier one
    if candidates is not None:
        expected_month = candidates.set_index("key")["period"].astype(str).to_dict()
        mismatches = [(key, r["_month"], expected_month[key]) for key, r in blocks.items() if r["_month"] != expected_month[key]]
        if mismatches:
            raise ValueError(f"UTC/candidate month mismatch: {mismatches[:5]}")
        errs = sum("error" in r for r in blocks.values())
    for (o, b), r in blocks.items():
        for d in r.get("dets", []):
            if "error" in d or (gate and not d.get("gate")) or (tau and d["s2"] <= tau):
                continue
            rows.append(dict(orbit=o, blk=b, utc=r["utc"], month=r["_month"], rank=d["rank"], score=d["s2"], area_km2=d["area_km2"], gate=d.get("gate"),
                             origin_fire=d.get("origin_fire"), az_axis=d.get("az_axis"), n_points=d.get("n_points"), n_wwnd=d.get("n_wwnd"), n_nownd=d.get("n_nownd"),
                             wwnd_median_m=None if d.get("wwnd_median") is None else round(d["wwnd_median"]), nownd_median_m=None if d.get("nownd_median") is None else round(d["nownd_median"]),
                             origin_vertex_lon=d.get("source_lon"), origin_vertex_lat=d.get("source_lat"), nms=d.get("nms"),
                             holds=(";".join(str(x) for x in d["contains"]) if d.get("contains") else None), part_of=(";".join(str(x) for x in d["part_of"]) if d.get("part_of") else None),
                             tag=r["_tag"], minx_file=d.get("file"), poly=r["polygons"][d["rank"] - 1]))
    return pd.DataFrame(rows), blocks, errs


def modern_monthly(df, blocks, candidates):
    br = pd.DataFrame([dict(month=r["_month"], detections=r.get("n_det", 0), gate_pass=r.get("n_gate", 0),
                            detection_errors=r["_n_det_errors"], block_errors=int("error" in r),
                            wind_corrected_points=sum(d.get("n_wwnd") or 0 for d in r.get("dets", [])),
                            zero_wind_points=sum(d.get("n_nownd") or 0 for d in r.get("dets", [])),
                            fireless=int(r.get("n_fires", 0) == 0)) for r in blocks.values()])
    months = sorted(set(candidates["period"].astype(str)) | set(br.get("month", [])))
    by = pd.DataFrame(index=pd.Index(months, name="month"))
    by["candidate_blocks"] = candidates["period"].astype(str).value_counts()
    if not br.empty:
        by = by.join(br.groupby("month").agg(blocks_run=("detections", "size"), detections=("detections", "sum"),
                                             gate_pass=("gate_pass", "sum"), detection_errors=("detection_errors", "sum"),
                                             block_errors=("block_errors", "sum"), wind_corrected_points=("wind_corrected_points", "sum"),
                                             zero_wind_points=("zero_wind_points", "sum"), fireless_blocks=("fireless", "sum")))
    if not df.empty:
        by = by.join(df.groupby("month").agg(blocks_with_detections=("ob", "nunique"), valid_detections=("score", "size"),
                                            score_median=("score", "median"), area_km2_median=("area_km2", "median"),
                                            wwnd_median_m=("wwnd_median_m", lambda s: s.dropna().median() if s.notna().any() else np.nan)))
    for col in ("candidate_blocks", "blocks_run", "detections", "gate_pass", "detection_errors", "block_errors",
                "blocks_with_detections", "valid_detections", "wind_corrected_points", "zero_wind_points", "fireless_blocks"):
        if col not in by:
            by[col] = 0
        by[col] = by[col].fillna(0).astype(int)
    by["gate_rate"] = (100 * by["gate_pass"] / by["detections"].replace(0, np.nan)).fillna(0).round(0)
    for col in ("score_median", "area_km2_median", "wwnd_median_m"):
        if col in by:
            by[col] = pd.to_numeric(by[col], errors="coerce").round(2 if col == "score_median" else 0)
    return by.reset_index()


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
    ap.add_argument("--product-jsonl", action="append", help="explicit product JSONL; repeat for several files; a later row replaces an earlier row of the same block")
    ap.add_argument("--candidate-blocks", type=Path, help="candidate_blocks.csv.gz: executable blocks define the monthly denominator")
    ap.add_argument("--monthly-out", type=Path, help="monthly CSV for --product-jsonl/--candidate-blocks (default: <out stem>_monthly.csv)")
    ap.add_argument("--out", default=None); ap.add_argument("--geojson", action="store_true")
    a = ap.parse_args()
    candidates = read_candidates(a.candidate_blocks) if a.candidate_blocks else None
    product_jsonl = [f for value in (a.product_jsonl or []) for f in value.split(",")] if a.product_jsonl is not None else None
    df, blocks, errs = load(a.tag, a.gate, a.tau, product_jsonl=product_jsonl, candidates=candidates)
    secs = np.array([r["secs"] for r in blocks.values() if r.get("secs")])
    n_det = sum(r["n_det"] for r in blocks.values()); n_gate = sum(r.get("n_gate", 0) for r in blocks.values())
    by_tag = pd.Series([r["_tag"] for r in blocks.values()]).value_counts().to_dict()
    print("blocks per tag (a later tag replaces an earlier one's block):", by_tag)
    if "nms" in df:
        e = df[df.nms == "containment"]
        print(f"whole-plume proposals rescued by the containment exception: {len(e)} detections | score median {e.score.median() if len(e) else float('nan'):.2f} | area median {e.area_km2.median() if len(e) else float('nan'):.0f} km2 | "
              f"gate {100 * e.gate.mean() if len(e) else float('nan'):.0f}% | pieces belonging to one: {int(df.part_of.notna().sum())}")
    print(f"blocks run {len(blocks)} ({errs} error rows) | {np.median(secs):.0f} s per block median, {secs.sum() / 3600:.1f} h total | detections {n_det}, gate pass {n_gate} ({100 * n_gate / max(n_det, 1):.0f}%)")
    modern = product_jsonl is not None or candidates is not None
    out = Path(a.out) if a.out else A.OUT / f"product_{a.tag.replace(',', '+')}.csv"
    if df.empty:
        print("no plumes")
        if not modern:
            return
    else:
        df["ob"] = df["orbit"].astype(str) + "-" + df["blk"].astype(str)       # a block = (orbit, blk)
    if modern:
        by = modern_monthly(df, blocks, candidates if candidates is not None else pd.DataFrame(columns=["period"]))
        print(by.to_string(index=False))
        monthly_out = a.monthly_out or out.with_name(f"{out.stem}_monthly.csv")
        monthly_out.parent.mkdir(parents=True, exist_ok=True)
        by.to_csv(monthly_out, index=False)
        print("wrote", monthly_out, "months", len(by), "complete", bool(candidates is not None and len(blocks) == len(candidates) and not errs and not by["detection_errors"].sum()))
    else:
        all_blocks = pd.Series([r["month"] for r in D.load_index(None)]).value_counts()   # every library block of the month, zero detections included
        by = df.groupby("month").agg(blocks=("ob", "nunique"), plumes=("score", "size"), gate=("gate", "mean"), score=("score", "median"), area=("area_km2", "median"), h=("wwnd_median_m", "median"))
        by.insert(0, "lib_blocks", [int(all_blocks.get(m, 0)) for m in by.index])
        by["gate"] = (100 * by["gate"]).round(0); by["score"] = by["score"].round(2); by["area"] = by["area"].round(0); by["h"] = by["h"].round(0)
        print(by.to_string())
    g = df[df["gate"] == True] if "gate" in df else df
    print(f"\nheights of gate-passing plumes with wind-corrected points ({g['wwnd_median_m'].notna().sum()}): median {g['wwnd_median_m'].median():.0f} m, "
          f"p10 {g['wwnd_median_m'].quantile(0.1):.0f}, p90 {g['wwnd_median_m'].quantile(0.9):.0f}; origin_fire inside {100 * (g['origin_fire'] == 'inside').mean():.0f}%")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["poly", "ob"], errors="ignore").to_csv(out, index=False); print("wrote", out, len(df), "plumes")
    if a.geojson and df.empty:
        raise ValueError("cannot make a GeoJSON from an empty product")
    if a.geojson:
        to_geojson(df, out.replace(".csv", ".geojson")); print("wrote", out.replace(".csv", ".geojson"))


if __name__ == "__main__":
    main()
