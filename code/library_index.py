#!/usr/bin/env python3
"""Index of the official MINX smoke-plume library: one row per digitised file,
  [month directory, orbit directory, orbit, block, kind, path]
e.g. ["Global-2008_Apr", "044077", "044077", 48, "SPWB01", "<library>/Global-2008_Apr/044077/Plumes_O044077-B048-SPWB01.txt"]
written to results_auto/library_index.json, where the scoring modes and the evaluation tools read it.

usage: python library_index.py [--lib <directory holding Global-<year>_<month>/<orbit>/Plumes_*.txt>]
       (default <project>/data/minx_original/all)
"""
import argparse
import json
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import autochain as A  # noqa: E402


def build(lib):
    rows = []
    for f in sorted(Path(lib).glob("Global-*/*/Plumes_O*-*-SP*.txt")):
        m = re.fullmatch(r"Plumes_O(\d{6})-B(\d+)-(SP\w+)", f.stem)
        if m:
            rows.append([f.parts[-3], f.parts[-2], m.group(1), int(m.group(2)), m.group(3), str(f)])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=str(A.PROJ / "data/minx_original/all")); ap.add_argument("--out", default=str(A.OUT / "library_index.json"))
    a = ap.parse_args()
    rows = build(a.lib)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(a.out, "w"))
    orbits, blocks = {r[2] for r in rows}, {(r[2], r[3]) for r in rows}
    print(f"{len(rows):,} digitised plume files in {len(orbits):,} orbits, {len(blocks):,} blocks -> {a.out}")


if __name__ == "__main__":
    main()
