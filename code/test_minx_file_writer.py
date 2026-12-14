#!/usr/bin/env python3
"""Terrain-column round-trip regression test for the MINX input writer.

Guards the fix documented on 2026-11-28: the automatic writer used to insert an extra
``-99`` between the azimuth (Dg) and terrain (Terr Elev) columns, which shifted the real
terrain into the NoWnd slot and gave the stereo replica terrain = -99 m for every point.

Run with the project interpreter from the code directory:
    python test_minx_file_writer.py
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import autochain as A
import compare_plume_files as CMP


class _FakeGeo:
    """Stands in for the AGP geo object; terrain is a known constant so any column shift is visible."""

    def at(self, s, l):
        s = np.asarray(s, float)
        l = np.asarray(l, float)
        return s * 0.01, l * 0.01, np.full_like(s, 1234.0)


def main():
    A.path_of = lambda orbit: 174  # isolate from the real L1B2 layout; only the RESULTS table matters here

    verts = np.array([[100, 200], [120, 200], [120, 220], [100, 220]], float)
    dline = np.array([100, 240], float)
    pts = np.array([[100, 200], [110, 210], [120, 220]], int)

    fd, tmp = tempfile.mkstemp(suffix=".txt")
    os.close(fd)
    path = Path(tmp)
    try:
        A.write_minx_file(path, 53750, 87, verts, dline, pts, _FakeGeo())
        _, _, _, res = CMP.parse(str(path))

        assert res.shape[1] == len(CMP.COLS) == 15, f"expected 15 columns, got {res.shape[1]}"
        assert CMP.COLS[8] == "terr", f"column 8 must be terr, got {CMP.COLS[8]}"
        assert np.allclose(res[:, 8], 1234.0), "terrain must be written into column 8 (Terr Elev)"
        assert np.allclose(res[:, 9], -9999.0), "NoWnd must be the missing value -9999"
        assert np.allclose(res[:, 10], -9999.0), "W/Wnd must be the missing value -9999"
        assert np.allclose(res[:, 11], -9999.0), "Fltrd must be the missing value -9999"
        assert np.allclose(res[:, 12:15], -99.9), "winds must be the missing value -99.9"

        # every RESULTS row must tokenise to exactly 15 fields (no extra -99, no short rows);
        # the POLYGON / DIRECTION tables legitimately carry 6 fields (pt, lon, lat, blk, samp, line).
        in_results = False
        for line in path.read_text(encoding="latin-1").splitlines():
            if line.startswith("RESULTS"):
                in_results = True
                continue
            if in_results:
                t = line.split()
                if t and t[0].isdigit():
                    assert len(t) == 15, f"RESULTS row has {len(t)} fields, expected 15:\n{line}"

        print("PASS: writer writes 15 columns; terrain in column 8; NoWnd/W/Wnd/Fltrd = -9999; winds = -99.9")
        return 0
    finally:
        os.unlink(tmp)


if __name__ == "__main__":
    sys.exit(main())
