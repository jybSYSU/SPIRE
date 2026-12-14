#!/usr/bin/env python3
"""Re-run the stereo height stage of an existing product with the terrain-fixed writer.

The 2026-11-28 review found the automatic MINX writer inserted an extra ``-99`` between the
azimuth and terrain columns, so the stereo replica read terrain = -99 m for every point.  The
writer is fixed (see ``test_minx_file_writer.py``); this script regenerates the wind-corrected
heights of an already-produced tag without re-running the (expensive, GPU) detector.  It reads
each detection's old MINX input file for its polygon and direction line, re-runs only
``A.run_plume`` with the fixed writer, and writes a new product JSONL with the same row shape
but updated heights.

usage:
  python rerun_heights_tf.py --tags v2,v2c,nb,nbc --part 0/8 --tag tf [--limit N] [--resume]
"""
import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as P  # noqa: E402
import autochain as A  # noqa: E402
import compare_plume_files as CMP  # noqa: E402

OUT = A.OUT


def detection_jobs(tags):
    """Yield (orbit, blk, det_index, rec, old_file) for every detection of every product tag.

    Later tags replace an earlier tag's block (product_report semantics), so each detection is
    emitted once; the tag of origin is kept in ``rec['_src_tag']`` for provenance.
    """
    rows = []  # (orbit, blk, tag, row)
    seen = {}
    for t in tags:
        for f in sorted(OUT.glob(f"product_{t}_p*.jsonl")):
            for line in open(f):
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                key = (r["orbit"], int(r["blk"]))
                seen[key] = len(rows)
                rows.append((r["orbit"], int(r["blk"]), t, r))
    for orbit, blk, t, r in rows:
        for n, d in enumerate(r.get("dets", []), 1):
            if not d.get("file"):
                continue
            rec = dict(d)
            rec["_orbit"] = orbit
            rec["_blk"] = blk
            rec["_n"] = n
            rec["_src_tag"] = t
            yield orbit, blk, n, rec, d["file"]


def rerun_one(orbit, blk, n, rec, old_file, tag):
    h, poly, direc, _res = CMP.parse(old_file)
    verts = poly[:, [3, 4]].astype(float)
    dline = direc[1, [3, 4]].astype(float) if len(direc) >= 2 else None
    geo = A.Geo(orbit, blk)
    az = rec.get("az_axis")
    with contextlib.redirect_stdout(io.StringIO()):
        out, f = A.run_plume(orbit, blk, verts, dline, geo, f"O{orbit}-B{blk:03d}_{tag}/p{n:02d}", tag=tag)
    S = A.summarize_plume(out, az)
    rec.update(n_points=S["n_points"], n_wwnd=S["n_wwnd"], n_nownd=S["n_nownd"],
               wwnd_median=S["wwnd_median"], nownd_median=S["nownd_median"],
               wwnd_p10=S["wwnd_p10"], wwnd_p90=S["wwnd_p90"],
               nownd_p10=S["nownd_p10"], nownd_p90=S["nownd_p90"],
               wind_median=S["wind_median"], file=str(f),
               gate=bool((S["n_wwnd"] or 0) >= 3))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="v2,v2c,nb,nbc", help="comma-separated source product tags")
    ap.add_argument("--tag", default="tf", help="new tag for the re-run output")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    tags = [t for t in a.tags.split(",") if t]
    i, nparts = (int(x) for x in a.part.split("/"))
    outp = OUT / f"product_{a.tag}_p{i}.jsonl"
    done = set()
    if outp.exists() and a.resume:
        done = {(json.loads(l)["_orbit"], json.loads(l)["_blk"], json.loads(l)["_n"], json.loads(l)["_src_tag"]) for l in open(outp) if l.strip()}
    elif not outp.exists():
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text("")

    jobs = [j for j in detection_jobs(tags)]
    jobs = jobs[i::nparts]
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"{len(jobs)} detections to re-run (part {i}/{nparts}), output {outp.name}", flush=True)

    for k, (orbit, blk, n, rec, old_file) in enumerate(jobs, 1):
        key = (orbit, blk, n, rec.get("_src_tag"))
        if key in done:
            continue
        t0 = time.time()
        try:
            new = rerun_one(orbit, blk, n, rec, old_file, a.tag)
            status = f"wwnd {new.get('n_wwnd')} med {new.get('wwnd_median')}"
        except Exception as e:
            new = dict(rec)
            new["error"] = repr(e)[:200]
            status = f"ERROR {new['error']}"
        with open(outp, "a") as fh:
            fh.write(json.dumps(new, default=float) + "\n")
        if k % 50 == 0 or k == len(jobs):
            print(f"[{k}/{len(jobs)}] O{orbit}-B{blk:03d} p{n:02d}: {status} | {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
