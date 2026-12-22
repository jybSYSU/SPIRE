#!/usr/bin/env python3
"""Cheap pre-filter for the across-the-track comparison (2026-12-22).

calipso_compare.py opens one CALIOP granule per event, which is slow on a network disk when thousands of blocks were
run.  Most blocks hold no height point within 5 km of the lidar track.  This tool keeps the events that can have one,
using only the product rows and the per-point tables on the local disk: for every detection with wind-corrected
points it computes the distance of the points to the line through the middle of the crossing, with the inclination of
the CALIPSO orbit (the track makes the angle asin(cos i / cos lat) with the meridian; both pass directions are tried).
The margin (15 km by default) is generous on purpose; the exact comparison is run on what is left.

usage: python calipso_x_prefilter.py --events calipso_crossings_lib0811_all.csv --tags areav1,areav1nb,v11fx,v11fxnb,calx08
"""
import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402

INCL = math.radians(98.2)                      # CALIPSO


def track_line(lat, lon, lat0, lon0):
    """(x, y) in km east and north of the crossing's middle, and the two unit directions of the track there."""
    x = (np.asarray(lon, float) - lon0) * 111.32 * math.cos(math.radians(lat0))
    y = (np.asarray(lat, float) - lat0) * 111.32
    a = math.asin(max(-1.0, min(1.0, math.cos(INCL) / math.cos(math.radians(lat0)))))
    return x, y, ((math.sin(a), math.cos(a)), (-math.sin(a), math.cos(a)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", required=True); ap.add_argument("--tags", required=True)
    ap.add_argument("--margin", type=float, default=15.0, help="km: keep an event when a point lies within this distance of the track line")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = {}
    for t in a.tags.split(","):
        for f in sorted(glob.glob(str(PATHS.OUT / f"product_{t}_p*.jsonl"))):
            for l in open(f):
                if l.strip():
                    try:
                        r = json.loads(l)
                    except ValueError:
                        continue
                    if "error" not in r:
                        rows[(r["orbit"], int(r["blk"]))] = r
    E = pd.read_csv(a.events, dtype={"orbit": str})
    keep, npts, nblocks = [], 0, 0
    for i, e in E.iterrows():
        r = rows.get((e.orbit, int(e.blk)))
        if r is None:
            continue
        best = None
        for d in r.get("dets", []):
            if "error" in d or not d.get("n_wwnd") or not d.get("file"):
                continue
            try:
                q = pd.read_csv(str(d["file"]).replace("-SPNB01.txt", "_points.csv"), usecols=["lon", "lat", "h_wwnd_agl_m"]).dropna(subset=["h_wwnd_agl_m"])
            except (OSError, ValueError):
                continue
            if not len(q):
                continue
            npts += len(q)
            x, y, dirs = track_line(q.lat, q.lon, e.lat, e.lon)
            dist = np.minimum(np.abs(x * dirs[0][1] - y * dirs[0][0]), np.abs(x * dirs[1][1] - y * dirs[1][0]))
            m = float(dist.min())
            best = m if best is None else min(best, m)
        if best is not None:
            nblocks += 1
            if best <= a.margin:
                keep.append(i)
    F = E.loc[keep].reset_index(drop=True)
    F.to_csv(a.out, index=False)
    print(f"{len(E)} events; {nblocks} blocks hold wind-corrected points ({npts} points); {len(F)} blocks have a point within {a.margin:g} km of the track line -> {a.out}")


if __name__ == "__main__":
    main()
