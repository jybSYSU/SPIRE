#!/usr/bin/env python3
"""Replace the rows of blocks whose height stage raised an exception by their re-run rows (after the shards have exited).

The re-run of 12-14/15 (autochain / minxrep fixes for empty grids, block windows reaching block 0, one-line point sets)
wrote complete rows for the five blocks to small staging files (*retry*.jsonl).  The staged row replaces the shard's row
of the same block one for one, atomically (temp file in the same directory, then os.replace), so that the shard file never
holds a cut line.  Nothing is merged while a process has the shard file open.

usage: python product_merge_repair.py --retry product_areav1retry_p0.jsonl --shard areav1 --part 2 [--apply]
Checks before a row is replaced (all must hold; the tool lists what it found in either case):
  * the shard holds exactly one row for the block, and it has at least one detection with status 'error';
  * the staged row has none, and the same detection set: ranks, scores (3 decimals), closed polygons, containment links;
  * the detections that were not in error keep their status.
The replaced line is appended to direction_error_original_rows.jsonl (if not already there) and the untouched shard
file is copied to repair_backup_<shard>_<date>.jsonl once (a name outside the product_<tag>_p*.jsonl pattern).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths as PATHS  # noqa: E402
import argparse
import datetime as dt
import json
import os
import shutil
from pathlib import Path

OUT = PATHS.OUT
BACKUP = OUT / "direction_error_original_rows.jsonl"


def key(r):
    return (str(r["orbit"]), int(r["blk"]))


def poly_key(v):
    return tuple(sorted((round(float(x), 1), round(float(y), 1)) for x, y in v))


def signatures(row):
    out = []
    for d in row.get("dets") or []:
        out.append((d["rank"], round(float(d["s2"]), 3), round(float(d["s1"]), 3), bool(d.get("nms") == "containment"),
                    tuple(d.get("contains") or []), tuple(d.get("part_of") or [])))
    return out


def open_by(pid, target):
    try:
        fds = os.listdir(f"/proc/{pid}/fd")
    except OSError:
        return False
    for fd in fds:
        try:
            if os.readlink(f"/proc/{pid}/fd/{fd}") == str(target):
                return True
        except OSError:
            pass
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retry", required=True, help="staging file with the re-run rows")
    ap.add_argument("--shard", required=True, help="tag of the shard file, e.g. areav1 or areav1nb")
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--only", default=None, help="comma-separated blocks 'orbit-blk' to take from the staging file (default: all its rows)")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    shard = OUT / f"product_{a.shard}_p{a.part}.jsonl"
    retry = Path(a.retry) if "/" in a.retry else OUT / a.retry
    staged = {}
    for line in open(retry):
        if line.strip():
            r = json.loads(line)
            staged[key(r)] = line.rstrip("\n")
    if a.only:
        want = set(a.only.split(","))
        staged = {k: v for k, v in staged.items() if f"{k[0]}-{k[1]}" in want or f"O{k[0]}-B{k[1]:03d}" in want}
    lines = open(shard).read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    holders = [pid for pid in os.listdir("/proc") if pid.isdigit() and open_by(pid, shard)]
    # the shard process opens the file only while it appends a row, so look for it by command line as well
    runners = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
        except OSError:
            continue
        if b"auto_rcnn.py" in cmd and f"--tag {a.shard}".encode() in cmd and f"--part {a.part}/".encode() in cmd:
            runners.append(pid)
    print(f"shard {shard.name}: {len(lines)} rows; staged rows to merge: {sorted(staged)}; "
          f"shard processes still running: {runners or 'none'}; other holders: {holders or 'none'}")
    backup_have = set()
    if BACKUP.exists():
        for line in open(BACKUP):
            if line.strip():
                r = json.loads(line)
                backup_have.add((key(r), r.get("secs")))
    ok = True
    replaced = 0
    for k, newline in staged.items():
        hits = [i for i, l in enumerate(lines) if l.strip() and key(json.loads(l)) == k]
        new = json.loads(newline)
        if len(hits) != 1:
            print(f"  {k}: REFUSED, the shard holds {len(hits)} rows for it")
            ok = False
            continue
        old = json.loads(lines[hits[0]])
        old_err = [(d["rank"], d.get("error_stage"), d.get("error")) for d in old.get("dets") or [] if d.get("status") == "error"]
        new_err = [(d["rank"], d.get("error")) for d in new.get("dets") or [] if d.get("status") == "error"]
        same_set = signatures(old) == signatures(new)
        same_polys = [poly_key(v) for v in old.get("polygons") or []] == [poly_key(v) for v in new.get("polygons") or []]
        old_status = {d["rank"]: d.get("status") for d in old.get("dets") or [] if d.get("status") != "error"}
        new_status = {d["rank"]: d.get("status") for d in new.get("dets") or []}
        kept = all(new_status.get(rk) == s for rk, s in old_status.items())
        new_now = {d["rank"]: (d.get("status"), d.get("n_wwnd"), d.get("n_grid_points")) for d in new.get("dets") or [] if d["rank"] in {e[0] for e in old_err}}
        good = bool(old_err) and not new_err and same_set and same_polys and kept
        print(f"  {k}: old errors {old_err}; staged status of those ranks {new_now}; detection set identical {same_set}, "
              f"polygons identical {same_polys}, other detections keep their status {kept}; gate {old.get('n_gate')} -> {new.get('n_gate')}; "
              f"{'OK' if good else 'REFUSED'}")
        if not good:
            ok = False
            continue
        if (k, old.get("secs")) not in backup_have:
            print(f"     (the old row is not in {BACKUP.name} yet; it is appended when applied)")
        if a.apply:
            with open(BACKUP, "a") as fh:
                if (k, old.get("secs")) not in backup_have:
                    fh.write(lines[hits[0]] + "\n")
            lines[hits[0]] = newline
            replaced += 1
    if not a.apply:
        print("dry run: nothing written (use --apply once the shard process has exited)")
        return
    if not ok:
        raise SystemExit("nothing written: at least one staged row was refused")
    if holders or runners:
        raise SystemExit(f"nothing written: the shard is still being written (running {runners}, holding it open {holders})")
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    # the copy must NOT match product_<tag>_p*.jsonl: every product tool globs that pattern (2026-12-20: the two copies of the
    # close-out were counted a second time by the census of areav1_gate_audit.py until they were moved away)
    copy = shard.with_name(f"repair_backup_{shard.stem}_{stamp}.jsonl")
    if not copy.exists():
        shutil.copy2(shard, copy)
    tmp = shard.with_name(shard.name + ".tmp")
    with open(tmp, "w") as fh:
        fh.write("\n".join(lines) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, shard)
    print(f"applied: {replaced} row(s) replaced in {shard.name}; untouched copy at {copy.name}")


if __name__ == "__main__":
    main()
