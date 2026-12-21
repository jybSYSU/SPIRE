#!/usr/bin/env python3
"""Where and when MISR looked: Terra's 233 paths x 180 blocks, to find the MISR block that overpasses a place at a
given time (for example a CALIPSO profile).

  block position   the centre line of every block of every path, read once from the AGP
                   (results_auto/agp_centres.npz; `--table` builds it, about 25 minutes on a busy NAS)
  block time       firepoints.orbit_time_min(orbit, blk) - 0.5 min = the middle of the block (16,415 product rows
                   2008-2018 agree within the rounding of their stored minute)
  path of an orbit (16 * orbit - 57) % 233 + 1 (holds on every library orbit)

A block is 141 km along the track and 563 km across it (512 lines x 2048 samples at 275 m); MISR's 360 km swath is
the middle of it.  overpass(t, lat, lon) returns the orbit, path and block that look down at (lat, lon) from Terra's
descending (day) node nearest in time, the moment the spacecraft passed that latitude, the position across the swath
(km and sample index, measured along the block's row, which is not perpendicular to the ground track) and whether the
point lies within the swath.  A path's ground track repeats every 16 days and the real track wanders a few km inside
its control box: positions are good to a few km.

usage: python terra_blocks.py --table | --check-candidates | --check-official | --check-time | --check-fires 2020,2022
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402
import firepoints as F  # noqa: E402

A = PATHS.OUT
KM = 111.32
HALF_SWATH = 181.0                                # half the width of MISR's swath, km
BLOCK_KM = 512 * 0.275                             # length of a block along the track, km
V_KM_MIN = 140.8 / F.ORBIT_C                      # along-track speed: one block per ORBIT_C minutes
_T = {}


def table():
    """(latitude, longitude) of the centre row of every block of every path: (233, 180, 512).  Twelve paths have no
    AGP file locally (83-88, 209-214); each gets the nearest path there is, shifted in longitude by the offset
    between that path and its next neighbour (good to some tens of km at high latitudes: enough to tell the block)."""
    if "lat" not in _T:
        z = np.load(A / "agp_centres.npz"); LA, LO = z["lat"].astype(float), z["lon"].astype(float)
        have = np.where(np.isfinite(LA[:, 90, 256]))[0]
        for p in np.where(~np.isfinite(LA[:, 90, 256]))[0]:
            h = min(have, key=lambda x: abs(x - p))                              # the nearest path there is ...
            h2 = min([x for x in have if abs(x - p) > abs(h - p)], key=lambda x: abs(x - h))   # ... and its next neighbour away from p
            step = float(np.median(LO[h] - LO[h2]))
            LA[p], LO[p] = LA[h], LO[h] + step
        _T["lat"], _T["lon"] = LA, LO
    return _T["lat"], _T["lon"]


def path_of(orbit):
    return (16 * int(orbit) - 57) % 233 + 1


def block_of_lat(lat, p):
    """Where the centre line of path p crosses lat going south, as a float on the table's index: the integer i is the
    centre row of official block i + 1 (block i + 1 spans i + 0.5 .. i + 1.5).  At equal latitude only."""
    la = table()[0][p - 1, :, 256]
    i0, i1 = int(np.argmax(la)), int(np.argmin(la))            # the descending branch runs from the highest to the lowest block
    if not la[i1] <= lat <= la[i0]:
        return None
    return float(np.interp(lat, la[i0:i1 + 1][::-1], np.arange(i0, i1 + 1)[::-1]))


# Minutes to add to the block-time model at a given date.  The 16-day repeat cycle is not exactly 233 x 98.884 minutes
# over the whole mission: the official file headers put the block centres this much later than orbit_time_min
# (spread within a year +-0.3 min).  From 2021 Terra's orbit was lowered and the passes come ever earlier: those
# months come from MODIS fire times on Terra (results_auto/terra_time_drift.csv; the spread within a month is a few
# minutes, and from late 2022, when the orbit changed for good, the model is only approximate).
OFFSET = {2008: -0.08, 2009: -0.14, 2010: -0.62, 2011: -0.71, 2017: -0.06, 2018: 1.09, 2019: -0.2, 2020: 0.0}
DRIFT = {"2021-01": -0.72, "2021-02": -1.04, "2021-03": -1.43, "2021-04": -1.75, "2021-05": -2.14, "2021-06": -2.61, "2021-07": -3.22, "2021-08": -3.64, "2021-09": -4.03,
         "2021-10": -4.62, "2021-11": -5.34, "2021-12": -6.10, "2022-01": -6.87, "2022-02": -7.56, "2022-03": -8.52, "2022-04": -9.34, "2022-05": -10.17, "2022-06": -11.35,
         "2022-07": -12.47, "2022-08": -13.35, "2022-09": -14.13, "2022-10": -15.29, "2022-11": -16.4, "2022-12": -18.25}


def clock(t_min):
    """Minutes to add to the modelled block time at t_min (a number or an array): OFFSET by year, then a straight line
    from mid-month to mid-month through DRIFT."""
    def one(t):
        d = (dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(minutes=float(t))).date()
        mid = lambda k: dt.date(int(k[:4]), int(k[5:]), 15)
        if d < mid("2021-01"):
            return OFFSET.get(d.year, OFFSET[2020])
        if d >= mid("2022-12"):
            return DRIFT["2022-12"] - max(0.0, (d - mid("2022-12")).days / 30.0)     # after the last month measured: the trend of the months before, about -1 min a month
        for k0, k1 in zip(sorted(DRIFT), sorted(DRIFT)[1:]):
            if mid(k0) <= d < mid(k1):
                return DRIFT[k0] + (DRIFT[k1] - DRIFT[k0]) * (d - mid(k0)).days / (mid(k1) - mid(k0)).days
        return DRIFT["2022-12"]
    t = np.asarray(t_min, float)
    return np.array([one(x) for x in t.ravel()]).reshape(t.shape) if t.ndim else one(float(t_min))


def locate(orbit, lat, lon, path=None):
    """Where (lat, lon) falls in Terra's pass of this orbit: the path, the block (block i + 1 spans i .. i + 1), the
    distance across the swath and the sample and line of the block's 275 m grid.  A point is placed on the flight line
    at the foot of its row, not at its own latitude: the rows are tilted to the perpendicular of the flight line, and a
    point far off the track lies up to a third of a block away from its equal-latitude spot (check_official: lines
    of official points reproduced to a line or two across the whole swath)."""
    lat, lon = float(lat), float(lon)
    path = path_of(orbit) if path is None else int(path)
    b = block_of_lat(lat, path)
    if b is None:
        return None
    LA, LO = table()[0][path - 1], table()[1][path - 1]            # the centre row (AGP line 64) of every block of the path
    for _ in range(2):
        i = int(np.clip(np.floor(b), 0, 178)); f = b - i
        dlon = (LO[i + 1, 256] - LO[i, 256] + 180) % 360 - 180
        lat0, lon0 = LA[i, 256] + f * (LA[i + 1, 256] - LA[i, 256]), LO[i, 256] + f * dlon      # the flight line at the fractional index
        k = KM * np.cos(np.radians(lat0))
        ux, uy = dlon * k, (LA[i + 1, 256] - LA[i, 256]) * KM                                    # flight direction there
        n = float(np.hypot(ux, uy)); ux, uy = ux / n, uy / n
        nx, ny = ((LO[i, 257] - LO[i, 255] + 180) % 360 - 180) / 2 * k, (LA[i, 257] - LA[i, 255]) / 2 * KM   # the row through it, per AGP sample
        spacing = float(np.hypot(nx, ny)); nx, ny = nx / spacing, ny / spacing
        x, y = ((lon - lon0 + 180) % 360 - 180) * k, (lat - lat0) * KM                           # the point, km east and north of the flight line
        b = b + ((x * -ny + y * nx) / (ux * -ny + uy * nx)) / BLOCK_KM                            # to the foot of the point's row
    cross = float(x * nx + y * ny)                                                                # from the foot to the point, along the row
    b = b + 0.5                                                                                   # table index -> block number: block i + 1 spans i .. i + 1
    return dict(orbit=orbit, path=path, blk=int(np.floor(b)) + 1, blk_f=float(b), lat=float(lat0), lon=float(lon0), cross_km=cross,
                along_km=float((b % 1.0 - 0.5) * BLOCK_KM), samp=int(round(1024 + 4 * cross / spacing)), line=int(round((b % 1.0) * 512)), spacing_km=spacing,
                in_swath=bool(abs(cross) <= HALF_SWATH))


def overpass(t_min, lat, lon, path_map=None):
    """The descending-node pass of Terra nearest in time over (lat, lon), with the time the spacecraft passed the foot
    of the point's row; None where Terra's day node does not reach.  Position from locate(); the time of block b is
    firepoints.orbit_time_min(orbit, b) - 0.5 min (the middle of the block, as the official file headers have it),
    shifted by clock()."""
    t_min = float(t_min)
    b = block_of_lat(float(lat), 122)
    if b is None:
        return None
    o = None
    for _ in range(4):                                                    # the orbit follows from the time, the block from the orbit
        orbit = int(round((t_min + 0.5 - float(clock(t_min)) - F.ORBIT_A - F.ORBIT_C * b) / F.ORBIT_P))
        o = locate(orbit, lat, lon, path=path_map.get(orbit) if path_map else None)
        if o is None:
            return None
        b = o["blk_f"]
    o["t_terra"] = F.ORBIT_A + F.ORBIT_P * orbit + F.ORBIT_C * b - 0.5 + float(clock(t_min))
    o["gap_min"] = float(t_min - o["t_terra"])
    o["in_block"] = o["in_swath"]                                         # a block only has data inside the swath
    return o


def utc(t_min):
    return (dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(minutes=float(t_min))).strftime("%Y-%m-%d %H:%M")


def minutes(s):
    return dt.datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc).timestamp() / 60


def build_table():
    from pyhdf.SD import SD, SDC
    import time
    import autochain as Q
    t0 = time.time()
    LAT = np.full((233, 180, 512), np.nan, np.float32); LON = np.full((233, 180, 512), np.nan, np.float32)
    for p in range(1, 234):
        f = Q.NAS / "agp" / f"MISR_AM1_AGP_P{p:03d}_F01_24.hdf"
        if not f.exists():
            print("missing", f, flush=True); continue
        sd = SD(str(f), SDC.READ)
        for name, dst in (("GeoLatitude", LAT), ("GeoLongitude", LON)):
            s = sd.select(name); v = s.get(start=(0, 64, 0), count=(180, 1, 512)); s.endaccess()
            dst[p - 1] = np.asarray(v, float)[:, 0, :]
        sd.end()
        if p % 20 == 0:
            print(f"path {p}: {time.time() - t0:.0f} s", flush=True)
    np.savez(A / "agp_centres.npz", lat=LAT, lon=LON)
    print(f"done: AGP centre lines of {int(np.isfinite(LAT[:, 90, 256]).sum())} paths in {time.time() - t0:.0f} s", flush=True)


def check_candidates():
    import pandas as pd
    c = pd.read_csv(str(PATHS.PROJECT / "results/review_20261128/calipso_candidates_50km.csv"), dtype=str).drop_duplicates(["calipso_granule", "profile_index_0based"])
    import calipso_compare as K
    ok = 0; gaps = []
    for r in c.itertuples():
        d = K.read(r.calipso_granule, int(r.profile_index_0based), 0)
        t = d["utc"][0]                                                     # yymmdd.fraction of the day
        tm = dt.datetime(2000 + int(t // 10000), int(t // 100 % 100), int(t) % 100, tzinfo=dt.timezone.utc).timestamp() / 60 + (t % 1) * 1440
        o = overpass(tm, d["lat"][0], d["lon"][0])
        want = r.official_file[8:14]
        good = o is not None and f"{o['orbit']:06d}" == want
        ok += good; gaps.append((float(r.cal_minus_misr_min), o["gap_min"] if o else np.nan))
        print(f"{r.official_file:30s} O{want}-B{r.official_file[16:19]} -> predicted orbit {o['orbit'] if o else None} path {o['path'] if o else None} block {o['blk'] if o else None}"
              f" | cross {o['cross_km'] if o else float('nan'):+6.1f} km, sample {o['samp'] if o else None}, in swath: {o['in_swath'] if o else None} | gap {o['gap_min'] if o else float('nan'):+5.1f} min, table {float(r.cal_minus_misr_min):5.1f} | {'ok' if good else 'WRONG'}")
    g = np.array(gaps)
    print(f"orbit predicted correctly for {ok} of {len(c)} | gap: median difference (model - table) {np.median(g[:, 1] - g[:, 0]):+.2f} min, spread p5-p95 {np.percentile(g[:, 1] - g[:, 0], 5):+.2f} .. {np.percentile(g[:, 1] - g[:, 0], 95):+.2f}")


def check_official(n=300, per=8):
    """The geometry against the library: official MINX points carry their block, sample and line.  For a spread of
    official files, the model places their points; the differences are reported by distance across the swath."""
    import pandas as pd
    import compare_plume_files as C
    lib = json.load(open(A / "library_index.json"))
    files = sorted({x[5] for x in lib}); files = [files[k] for k in sorted(np.random.default_rng(1).choice(len(files), n, replace=False))]
    rows = []
    for f in files:
        name = Path(f).name; orbit, blk = int(name[8:14]), int(name[16:19])
        res = C.parse(f)[3]
        if not len(res):
            continue
        t = F.orbit_time_min(orbit, blk)
        for r in res[np.random.default_rng(orbit).choice(len(res), min(per, len(res)), replace=False)]:
            o = overpass(t, r[2], r[1])
            if o is not None:
                rows.append((o["orbit"] == orbit, o["blk"] == blk, o["blk_f"] + 0.5 - blk, o["cross_km"], (o["samp"] - r[4]) * 0.275, (o["line"] - r[5]) * 0.275, abs(o["cross_km"])))
    d = pd.DataFrame(rows, columns=["orbit_ok", "blk_ok", "dblk", "cross", "dsamp", "dline", "across"])
    q = lambda v: f"median {np.median(v):+6.2f}, p5 {np.percentile(v, 5):+6.2f}, p95 {np.percentile(v, 95):+6.2f}"
    print(f"== {len(files)} official files, {len(d)} points: orbit right {100 * d.orbit_ok.mean():.1f}%, block right {100 * d.blk_ok.mean():.1f}% | cross-track {q(d.cross)} km")
    print(f"   block minus the file's block (block units): {q(d.dblk)} | sample minus the file's sample (km): {q(d.dsamp)} | line minus the file's line (km): {q(d.dline)}")
    for lo, hi in ((0, 60), (60, 120), (120, 200), (200, 400)):
        e = d[(d.across >= lo) & (d.across < hi)]
        if len(e):
            print(f"   {lo:3d}-{hi:3d} km off the track: n {len(e):4d} | block right {100 * e.blk_ok.mean():5.1f}% | dblk {q(e.dblk)} | dsamp km {q(e.dsamp)} | dline km {q(e.dline)}")


def check_time():
    import glob
    res = {}
    for f in sorted(glob.glob(str(A / "product_v2_p*.jsonl"))):
        for l in open(f):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            if "error" in r or not r.get("utc"):
                continue
            res.setdefault(r["utc"][:4], []).append(minutes(r["utc"]) - F.orbit_time_min(r["orbit"], r["blk"]))
    print("block centre time minus orbit_time_min, by year (product rows):")
    for y in sorted(res):
        v = np.array(res[y]); print(f"   {y}: n {len(v):5d}  median {np.median(v):+.2f} min, p1 {np.percentile(v, 1):+.2f}, p99 {np.percentile(v, 99):+.2f}")
    print("Terra active fires 2019-2022: fire time minus the predicted pass over the fire (minutes).  The time of a MODIS pixel is that of its scan line, so the spread also holds the geolocation error of the fires.")
    for year in (2019, 2020, 2021, 2022):
        df = F.load_for_dates([f"{year}-{m:02d}-{d:02d}" for m, d in ((1, 9), (4, 17), (7, 23), (10, 5))], "MODIS")
        df = df[(df.satellite == "Terra") & df.latitude.between(-80, 80)] if len(df) else df
        out = []
        for r in df.sample(min(len(df), 400), random_state=1).itertuples():
            t = dt.datetime.strptime(f"{r.acq_date} {r.acq_time}", "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc).timestamp() / 60
            o = overpass(t, r.latitude, r.longitude)
            if o is not None and o["in_swath"]:
                out.append(o["gap_min"])
        out = np.array(out)
        if len(out):
            print(f"   {year}: n {len(out):4d}  median {np.median(out):+.2f} min, p5 {np.percentile(out, 5):+.2f}, p95 {np.percentile(out, 95):+.2f}")


def check_fires(years):
    """The model against MODIS fire times of Terra (their minute is that of the scan line): per month the median
    difference between the fire time and the predicted pass over its latitude (the drift of Terra's orbit), and the
    position of the fires across the predicted track (a wrong path number would push them to one side)."""
    import pandas as pd
    epoch = dt.date(1970, 1, 1)
    for year in years:
        df = pd.read_csv(F.FIRE / "MODIS" / f"{year}.csv", usecols=F.COLS)
        df = df[(df.satellite == "Terra") & df.latitude.between(-58, 58) & (df.confidence.astype(str) != "l") & df.longitude.between(-180, 180)]
        df = df.sample(min(len(df), 40000), random_state=1)
        rows = []
        for r in df.itertuples():
            try:
                t = (dt.date.fromisoformat(str(r.acq_date)) - epoch).days * 1440.0 + int(str(r.acq_time).zfill(4)[:2]) * 60 + int(str(r.acq_time).zfill(4)[2:])
            except ValueError:
                continue
            o = overpass(t, r.latitude, r.longitude)
            if o is not None:
                rows.append((str(r.acq_date)[:7], o["gap_min"], o["cross_km"]))
        d = pd.DataFrame(rows, columns=["month", "gap", "cross"])
        g = d.groupby("month").agg(n=("gap", "size"), gap=("gap", "median"), p5=("gap", lambda v: np.percentile(v, 5)), p95=("gap", lambda v: np.percentile(v, 95)),
                                   in_swath=("cross", lambda v: 100 * (v.abs() <= 1165).mean()), c1=("cross", lambda v: np.percentile(v, 1)), c99=("cross", lambda v: np.percentile(v, 99)))
        print(f"== {year}: {len(d)} Terra fires (|lat| < 58) | gap = fire time minus the predicted pass (min) | MODIS sees +-1165 km around the track")
        for m, r in g.iterrows():
            print(f"   {m}: n {int(r.n):5d} | gap median {r.gap:+6.2f} (p5 {r.p5:+6.2f}, p95 {r.p95:+6.2f}) | within the swath of the predicted track {r.in_swath:5.1f}% | cross p1 {r.c1:+7.0f}, p99 {r.c99:+7.0f} km", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", action="store_true"); ap.add_argument("--check-candidates", action="store_true"); ap.add_argument("--check-time", action="store_true")
    ap.add_argument("--check-official", action="store_true", help="the geometry against block, sample and line of official points")
    ap.add_argument("--check-fires", default=None, help="comma-separated years: the model against Terra's MODIS fire times, per month")
    a = ap.parse_args()
    if a.check_fires:
        check_fires([int(y) for y in a.check_fires.split(",")])
    if a.table:
        build_table()
    if a.check_candidates:
        check_candidates()
    if a.check_time:
        check_time()
    if a.check_official:
        check_official()


if __name__ == "__main__":
    main()
