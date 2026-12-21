#!/usr/bin/env python3
"""What the precise fire-selection rule (v1.1; no 3-degree prefilter) changed in the blocks that were run again.

Two products of the same blocks are compared row by row: the archived one (old tags) and the rerun (new tags; a later tag
wins).  Detections are matched by their outline (unordered closed vertex set, as product_reconcile.py does), so that a
detection whose source fire, direction or heights changed is still recognised.

usage: python fire_rule_changes.py --old areav1,areav1nb --new v11fx,v11fxnb --out results_auto/fire_rule_changes.json [--report results_auto/fire_rule_changes.txt]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import autochain as A  # noqa: E402


def verts_key(v):
    return tuple(sorted((round(float(x), 1), round(float(y), 1)) for x, y in v))


def load(tags, only=None):
    rows = {}
    for t in tags.split(","):
        for p in sorted((A.OUT).glob(f"product_{t}_p*.jsonl")):
            for l in open(p):
                if l.strip():
                    r = json.loads(l)
                    if "error" not in r and (only is None or (r["orbit"], int(r["blk"])) in only):
                        rows[(r["orbit"], int(r["blk"]))] = r
    return rows


def km(lon1, lat1, lon2, lat2):
    return 111.32 * np.hypot((lon1 - lon2) * np.cos(np.radians(0.5 * (lat1 + lat2))), lat1 - lat2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="areav1,areav1nb")
    ap.add_argument("--new", default="v11fx,v11fxnb")
    ap.add_argument("--out", default=str(A.OUT / "fire_rule_changes.json"))
    ap.add_argument("--report", default=str(A.OUT / "fire_rule_changes.txt"))
    a = ap.parse_args()
    KEYS = ["blocks", "blocks_without_archived_row", "blocks_fires_changed", "blocks_no_fire_before", "fires_old", "fires_new", "dets_old", "dets_new",
            "matched_ge05", "matched_lo", "added_ge05", "added_lo", "removed_ge05", "removed_lo", "gate_kept", "gate_gained", "gate_lost",
            "source_fire_moved_gt1km", "axis_turned_gt15deg"]
    new = load(a.new)
    old = load(a.old, only=set(new))
    c = Counter({k: 0 for k in KEYS})
    trans = Counter()
    dh, daz, moved = [], [], []
    per_block = []
    for key, rn in sorted(new.items()):
        ro = old.get(key)
        if ro is None:
            c["blocks_without_archived_row"] += 1
            continue
        c["blocks"] += 1
        c["blocks_fires_changed"] += bool(rn["n_fires"] != ro["n_fires"])
        c["blocks_no_fire_before"] += ro["n_fires"] == 0
        c["fires_old"] += ro["n_fires"]; c["fires_new"] += rn["n_fires"]
        do = {(verts_key(ro["polygons"][d["rank"] - 1]), d["rank"]): d for d in ro["dets"]}
        dn = {(verts_key(rn["polygons"][d["rank"] - 1]), d["rank"]): d for d in rn["dets"]}
        # the same outline keeps its rank unless the detection list changed; match on the outline first, then on the rank
        by_verts_old, by_verts_new = {}, {}
        for (v, rk), d in do.items():
            by_verts_old.setdefault(v, []).append((rk, d))
        for (v, rk), d in dn.items():
            by_verts_new.setdefault(v, []).append((rk, d))
        b = dict(orbit=key[0], blk=key[1], n_old=len(do), n_new=len(dn), fires_old=ro["n_fires"], fires_new=rn["n_fires"])
        for v, lst in by_verts_new.items():
            if v in by_verts_old:
                (rko, xo), (rkn, xn) = by_verts_old[v][0], lst[0]
                hi = xn["s2"] >= 0.5
                c[f"matched_{'ge05' if hi else 'lo'}"] += 1
                trans[f"{xo.get('status')} -> {xn.get('status')}"] += 1
                go, gn = (xo.get("n_wwnd") or 0) >= 3, (xn.get("n_wwnd") or 0) >= 3
                c["gate_kept"] += bool(go and gn); c["gate_gained"] += bool((not go) and gn); c["gate_lost"] += bool(go and (not gn))
                if xo.get("source_lon") is not None and xn.get("source_lon") is not None:
                    m = km(xo["source_lon"], xo["source_lat"], xn["source_lon"], xn["source_lat"])
                    moved.append(m); c["source_fire_moved_gt1km"] += bool(m > 1.0)
                if xo.get("az_axis") is not None and xn.get("az_axis") is not None:
                    z = abs((xn["az_axis"] - xo["az_axis"] + 180) % 360 - 180)
                    daz.append(z); c["axis_turned_gt15deg"] += bool(z > 15)
                if xo.get("status") == "ok" and xn.get("status") == "ok" and xo.get("wwnd_median") and xn.get("wwnd_median"):
                    dh.append(abs(xn["wwnd_median"] - xo["wwnd_median"]))
                b["same"] = b.get("same", 0) + 1
            else:
                hi = lst[0][1]["s2"] >= 0.5
                c[f"added_{'ge05' if hi else 'lo'}"] += 1; b["added"] = b.get("added", 0) + 1
        for v, lst in by_verts_old.items():
            if v not in by_verts_new:
                hi = lst[0][1]["s2"] >= 0.5
                c[f"removed_{'ge05' if hi else 'lo'}"] += 1; b["removed"] = b.get("removed", 0) + 1
        c["dets_old"] += len(do); c["dets_new"] += len(dn)
        per_block.append(b)
    res = dict(old=a.old, new=a.new, counts={k: int(v) for k, v in c.items()}, status_transitions={" | ".join(k.split(" -> ")): v for k, v in trans.most_common()},
               source_fire_moved_km=dict(n=len(moved), median=round(float(np.median(moved)), 2), p90=round(float(np.percentile(moved, 90)), 2)) if moved else None,
               axis_turn_deg=dict(n=len(daz), median=round(float(np.median(daz)), 1), p90=round(float(np.percentile(daz, 90)), 1)) if daz else None,
               height_change_m=dict(n=len(dh), median=round(float(np.median(dh)), 1), within_100m_pct=round(100 * (np.array(dh) <= 100).mean(), 1), within_250m_pct=round(100 * (np.array(dh) <= 250).mean(), 1)) if dh else None,
               per_block=per_block)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    k = res["counts"]
    L = [f"fire rule change ({a.old} -> {a.new}): blocks compared {k['blocks']} (without an archived row: {k['blocks_without_archived_row']})",
         f"fires: {k['fires_old']:,} -> {k['fires_new']:,}; blocks whose fire list changed {k['blocks_fires_changed']}; blocks without any fire before {k['blocks_no_fire_before']}",
         f"detections: {k['dets_old']:,} -> {k['dets_new']:,}; same outline {k['matched_ge05']} above 0.5 and {k['matched_lo']} below; added {k['added_ge05']} above 0.5 and {k['added_lo']} below; removed {k['removed_ge05']} above 0.5 and {k['removed_lo']} below",
         "status of the same outlines, old -> new: " + "; ".join(f"{s}: {v}" for s, v in res["status_transitions"].items()),
         f"height gate of the same outlines: kept {k['gate_kept']}, gained {k['gate_gained']}, lost {k['gate_lost']}",
         f"source fire moved by more than 1 km: {k['source_fire_moved_gt1km']} of {len(moved)}; polygon axis turned by more than 15 deg: {k['axis_turned_gt15deg']} of {len(daz)}",
         f"wind-corrected median height of the same outlines ok on both sides: {len(dh)}; median absolute change {res['height_change_m']['median'] if dh else '-'} m; within 100 m {res['height_change_m']['within_100m_pct'] if dh else '-'} %"]
    Path(a.report).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
