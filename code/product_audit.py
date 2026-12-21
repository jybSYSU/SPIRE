#!/usr/bin/env python3
"""Audit product shards for coverage, duplicate cases, errors, area thresholds and height status.

usage: python product_audit.py --tag areav1 --parts 4 [--blocks neighbour_blocks.txt]
       python product_audit.py --tag areav1 --parts 4 --allow-partial --out audit.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths as PATHS  # noqa: E402
import argparse
import json
from collections import Counter
from pathlib import Path

import det_lib as D

OUT = PATHS.OUT
STATUSES = {"ok", "below_gate", "no_grid_points", "no_retrieved_points", "error"}


def read_blocks(path):
    if path:
        return [(line.split()[0], int(line.split()[1])) for line in open(path) if line.strip()]
    return [(r["orbit"], int(r["blk"])) for r in D.load_index(None)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--parts", type=int, default=4)
    ap.add_argument("--blocks", default=None)
    ap.add_argument("--gate", type=int, default=3)
    ap.add_argument("--area-tau", default="0.3/0.5")
    ap.add_argument("--area-cut", type=float, default=500.0)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    expected = read_blocks(a.blocks)
    if len(expected) != len(set(expected)):
        raise SystemExit("the expected block list itself has duplicates")
    area_tau = tuple(float(x) for x in a.area_tau.split("/"))
    part_expected = [{key for key in expected[i::a.parts]} for i in range(a.parts)]
    seen, malformed, duplicates, wrong_part, block_errors, det_errors = {}, [], [], [], [], []
    status, stages, per_part = Counter(), Counter(), {}
    n_det = n_gate = 0
    for i in range(a.parts):
        path = OUT / f"product_{a.tag}_p{i}.jsonl"
        rows = 0
        if path.exists():
            for lineno, line in enumerate(open(path), 1):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    key = (r["orbit"], int(r["blk"]))
                except (ValueError, KeyError, TypeError) as e:
                    malformed.append(dict(part=i, line=lineno, error=repr(e)))
                    continue
                rows += 1
                if key in seen:
                    duplicates.append(dict(orbit=key[0], blk=key[1], parts=[seen[key], i]))
                else:
                    seen[key] = i
                if key not in part_expected[i]:
                    wrong_part.append(dict(orbit=key[0], blk=key[1], part=i))
                if "error" in r:
                    block_errors.append(dict(orbit=key[0], blk=key[1], error=r["error"]))
                    continue
                dets = r.get("dets", [])
                polygons = r.get("polygons", [])
                if len(polygons) != len(dets) or r.get("n_det") != len(dets):
                    malformed.append(dict(orbit=key[0], blk=key[1], error="detection/polygon/count mismatch"))
                if r.get("n_det_ok") != sum("error" not in d for d in dets) or r.get("n_gate") != sum(bool(d.get("gate")) for d in dets):
                    malformed.append(dict(orbit=key[0], blk=key[1], error="block summary counts mismatch"))
                if r.get("area_tau") != list(area_tau) or r.get("area_cut_km2") != a.area_cut:
                    malformed.append(dict(orbit=key[0], blk=key[1], error="area-threshold configuration mismatch"))
                n_det += len(dets)
                n_gate += sum(bool(d.get("gate")) for d in dets)
                for rank, d in enumerate(dets, 1):
                    st = d.get("status")
                    status[st] += 1
                    nw = d.get("n_wwnd") or 0
                    gate = bool(d.get("gate"))
                    reason = None
                    if d.get("rank") != rank or st not in STATUSES:
                        reason = "rank/status invalid"
                    elif st == "error":
                        det_errors.append(dict(orbit=key[0], blk=key[1], rank=rank, error_stage=d.get("error_stage"), error=d.get("error")))
                        stages[d.get("error_stage")] += 1
                        if gate:
                            reason = "error detection passed gate"
                    else:
                        expected_status = "ok" if nw >= a.gate else ("no_grid_points" if not d.get("n_grid_points") else "no_retrieved_points" if not d.get("n_points") else "below_gate")
                        if st != expected_status or gate != (nw >= a.gate):
                            reason = f"status/gate mismatch, expected {expected_status}"
                    area = d.get("area_polygon_km2")
                    score = d["s2"] + 0.00051
                    valid_area = area is not None and any(D.area_score_ok(score, area + delta, area_tau, a.area_cut) for delta in (0.0, -0.051, 0.051))
                    if not valid_area:
                        reason = "area threshold invalid"
                    if reason:
                        malformed.append(dict(orbit=key[0], blk=key[1], rank=rank, error=reason))
        per_part[str(i)] = dict(rows=rows, expected=len(part_expected[i]))
    missing = sorted(set(expected) - set(seen))
    unexpected = sorted(set(seen) - set(expected))
    report = dict(tag=a.tag, expected_blocks=len(expected), rows=len(seen), complete=not missing and not unexpected and not malformed and not duplicates and not wrong_part and not block_errors and not det_errors,
                  expected_by_part={str(i): len(p) for i, p in enumerate(part_expected)}, per_part=per_part,
                  missing_blocks=len(missing), unexpected_blocks=len(unexpected), duplicate_rows=len(duplicates), wrong_part_rows=len(wrong_part),
                  malformed_records=len(malformed), block_errors=len(block_errors), detections=n_det, gate_pass=n_gate,
                  detection_errors=len(det_errors), status=dict(status), error_stages=dict(stages),
                  examples=dict(missing=[list(x) for x in missing[:20]], unexpected=[list(x) for x in unexpected[:20]], duplicates=duplicates[:20],
                                wrong_part=wrong_part[:20], malformed=malformed[:20], block_errors=block_errors[:20], detection_errors=det_errors[:20]))
    dest = Path(a.out) if a.out else OUT / f"product_{a.tag}_audit.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "examples"}, indent=2), flush=True)
    print("examples:", json.dumps(report["examples"], ensure_ascii=False), flush=True)
    print("wrote", dest, flush=True)
    if not a.allow_partial and not report["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
