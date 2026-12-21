#!/usr/bin/env python3
"""Reconcile high-score production detections with lowthr_v2 and the earlier fixed-threshold product.

Scores are compared after their serialization rounding. Polygons are unordered closed vertex sets because the
orientation stage may rotate their first vertex. Containment links are reported separately: a newly retained
low-score whole can legitimately add a link to an unchanged high-score piece.

usage: python product_reconcile.py --tag areav1,areav1nb [--allow-partial] [--out reconcile.json]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths as PATHS  # noqa: E402
import argparse
import json
from collections import Counter
from pathlib import Path

OUT = PATHS.OUT


def key_score(s):
    return int(round(float(s) * 1000))


def verts_key(v):
    return tuple(sorted((round(float(x), 1), round(float(y), 1)) for x, y in v))


def snapshots(row, mode):
    out = []
    if mode == "lowthr":
        dets = row["det"]["0.5"]
        for rank, d in enumerate(dets, 1):
            out.append(dict(score=key_score(d["s"]), verts=verts_key(d["v"]), containment=bool(d["n"]),
                            contains=tuple(d["c"]), part_of=tuple(d["p"]), rank=rank))
    else:
        for d in row.get("dets", []):
            if mode == "new" and d["s2"] + 0.00051 <= 0.5:
                continue
            poly = row["polygons"][d["rank"] - 1]
            out.append(dict(score=key_score(d["s2"]), verts=verts_key(poly), containment=d.get("nms") == "containment",
                            contains=tuple(d.get("contains", [])), part_of=tuple(d.get("part_of", [])), rank=d["rank"]))
    return out


def identity(d, with_score=False):
    return json.dumps(([d["score"]] if with_score else []) + [d["verts"], d["containment"]], separators=(",", ":"))


def compare(new, old):
    reference = {(d["verts"], d["containment"]) for d in old}
    new = [d for d in new if d["score"] > 500 or (d["verts"], d["containment"]) in reference]
    a, b = Counter(map(identity, new)), Counter(map(identity, old))
    scores = {}
    for d in new:
        scores.setdefault((d["verts"], d["containment"]), []).append(d["score"])
    score_mismatches = []
    for d in old:
        key = (d["verts"], d["containment"])
        if key in scores and min(abs(d["score"] - s) for s in scores[key]) > 1:
            score_mismatches.append(identity(d, True))
    return dict(missing=list((b - a).elements()), added=list((a - b).elements()), score_mismatches=score_mismatches,
                links_differ=[(x["contains"], x["part_of"]) for x, y in zip(new, old) if x["verts"] == y["verts"] and (x["contains"], x["part_of"]) != (y["contains"], y["part_of"])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="areav1,areav1nb")
    ap.add_argument("--old-tags", default="v2,nb,v2c,nbc")
    ap.add_argument("--lowthr", default=str(OUT / "lowthr_v2.jsonl"))
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--out", default=str(OUT / "product_areav1_reconcile.json"))
    a = ap.parse_args()
    lowthr = {}
    for line in open(a.lowthr):
        if line.strip():
            r = json.loads(line); lowthr[(r["orbit"], int(r["blk"]))] = r
    new_paths = [p for tag in a.tag.split(",") for p in sorted(OUT.glob(f"product_{tag}_p*.jsonl"))]
    new_keys = set()
    new_rows = {}
    for path in new_paths:
        for line in open(path):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            key = (r["orbit"], int(r["blk"]))
            new_keys.add(key); new_rows[key] = r
    old_rows, old_keys = {}, set()
    for tag in a.old_tags.split(","):
        for path in sorted(OUT.glob(f"product_{tag}_p*.jsonl")):
            for line in open(path):
                if not line.strip():
                    continue
                r = json.loads(line); key = (r["orbit"], int(r["blk"]))
                old_keys.add(key)
                if key in new_keys and "error" not in r:
                    old_rows[key] = r
    result = dict(new_rows=len(new_rows), lowthr_reference=0, old_reference=0,
                  lowthr_mismatched_blocks=0, old_mismatched_blocks=0, missing_lowthr=0, missing_old=0,
                  lowthr_high_missing=0, lowthr_high_added=0, old_high_missing=0, old_high_added=0,
                  containment_link_changes=0, examples=[])
    for key in sorted(new_keys):
        r = new_rows[key]
        if "error" in r:
            continue
        new = snapshots(r, "new")
        refs = []
        if key in lowthr:
            refs.append(("lowthr", lowthr[key], "lowthr"))
        if key in old_rows:
            refs.append(("old", old_rows[key], "old"))
        for name, ref, mode in refs:
            cmp = compare(new, snapshots(ref, mode))
            result[f"{name}_reference"] += 1
            result[f"{name}_high_missing"] += len(cmp["missing"])
            result[f"{name}_high_added"] += len(cmp["added"])
            result[f"{name}_score_mismatches"] = result.get(f"{name}_score_mismatches", 0) + len(cmp["score_mismatches"])
            result["containment_link_changes"] += len(cmp["links_differ"])
            if cmp["missing"] or cmp["added"] or cmp["score_mismatches"]:
                result[f"{name}_mismatched_blocks"] += 1
                if len(result["examples"]) < 50:
                    result["examples"].append(dict(orbit=key[0], blk=key[1], reference=name, **cmp))
    result["missing_lowthr"] = len(set(lowthr) - new_keys)
    result["missing_old"] = len(old_keys - new_keys)
    result["high_score_exact"] = not any(result.get(k, 0) for k in ("lowthr_high_missing", "lowthr_high_added", "old_high_missing", "old_high_added", "lowthr_score_mismatches", "old_score_mismatches"))
    Path(a.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    if not result["high_score_exact"] or (not a.allow_partial and result["missing_lowthr"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
