#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths as PATHS  # noqa: E402
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

import det_lib as D
from lowthr_run import Tiles


def polygon_area(v):
    return abs(cv2.contourArea(np.asarray(v, np.float32))) * 0.075625 if len(v) >= 3 else 0.0


def snapshot(dets):
    return [dict(s=round(float(d["score"]), 4), v=np.round(d["verts"].astype(float), 1).tolist(),
                 n=int(d.get("nms") == "containment"), c=[int(r) for r in d.get("contains", [])],
                 p=[int(r) for r in d.get("part_of", [])]) for d in dets]


def geometry_key(d):
    return d["s"], json.dumps(d["v"], separators=(",", ":")), d["n"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", required=True)
    ap.add_argument("--model", default=str(PATHS.WEIGHTS / "det_rcnn_best_v2.pt"))
    ap.add_argument("--lowthr", default=str(PATHS.OUT / "lowthr_v2.jsonl"))
    ap.add_argument("--out", default=str(PATHS.OUT / "area_threshold_check.json"))
    a = ap.parse_args()
    blocks = [(o, int(b)) for o, b in (line.split()[:2] for line in open(a.blocks) if line.strip())]
    wanted = set(blocks)
    old = {}
    for line in open(a.lowthr):
        r = json.loads(line)
        key = (r["orbit"], int(r["blk"]))
        if key in wanted:
            old[key] = r["det"]
    model, ck = D.load_checkpoint(a.model, torch.device("cuda"))
    model.eval()
    tiles = Tiles(model, 0.3)
    reports = []
    for n, (orbit, blk) in enumerate(blocks, 1):
        key = (orbit, blk)
        img = np.ascontiguousarray(D.image_of(orbit, blk))
        tiles.reset()
        base = snapshot(D.detect_block(tiles, img, None, score_thr=0.5, contain=(0.8, 1.5)))
        tiles.reset()
        area = snapshot(D.detect_block(tiles, img, None, score_thr=0.3, contain=(0.8, 1.5),
                                       area_tau=(0.3, 0.5), area_cut=500.0))
        expected_base = old.get(key, {}).get("0.5", [])
        low = old.get(key, {}).get("0.3", [])
        naive = [d for d in low if D.area_score_ok(d["s"], polygon_area(d["v"]), (0.3, 0.5))]
        base_keys = {geometry_key(d) for d in base}
        area_high = {geometry_key(d) for d in area if d["s"] > 0.5}
        area_keys = {geometry_key(d) for d in area}
        naive_keys = {geometry_key(d) for d in naive}
        valid = all(D.area_score_ok(d["s"], polygon_area(d["v"]), (0.3, 0.5)) for d in area)
        rec = dict(orbit=orbit, blk=blk, n_base=len(base), n_area=len(area),
                   base_exact=base == expected_base, area_rule_valid=valid,
                   high_missing=sorted(base_keys - area_high), high_added=sorted(area_high - base_keys),
                   post_nms_missing=sorted(naive_keys - area_keys), pre_nms_added=sorted(area_keys - naive_keys),
                   area_detections=area)
        reports.append(rec)
        print(f"[{n}/{len(blocks)}] O{orbit}-B{blk:03d}: base {len(base)} exact {rec['base_exact']} | area {len(area)} valid {valid} | "
              f"high -{len(rec['high_missing'])} +{len(rec['high_added'])} | pre-NMS vs post-NMS +{len(rec['pre_nms_added'])} -{len(rec['post_nms_missing'])}", flush=True)
    summary = dict(blocks=len(reports), base_exact=all(r["base_exact"] for r in reports),
                   area_rule_valid=all(r["area_rule_valid"] for r in reports),
                   n_base=sum(r["n_base"] for r in reports), n_area=sum(r["n_area"] for r in reports),
                   high_missing=sum(len(r["high_missing"]) for r in reports), high_added=sum(len(r["high_added"]) for r in reports),
                   post_nms_missing=sum(len(r["post_nms_missing"]) for r in reports),
                   pre_nms_added=sum(len(r["pre_nms_added"]) for r in reports), checkpoint_iteration=ck.get("it"))
    out = dict(summary=summary, blocks=reports)
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if not summary["base_exact"] or not summary["area_rule_valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
