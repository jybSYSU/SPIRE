#!/usr/bin/env python3
"""CALIPSO smoke runs that MISR could have seen: which Terra block looked down on them, how close in time, and
whether that block is already in the automatic product or would have to be run (or its orbit downloaded).

Input is the layer table of calipso_scan.py (results_auto/calipso_smoke_layers_<year>.csv.gz).  A smoke run is a
stretch of consecutive profiles whose strongest layer is classified smoke (polluted continental/smoke or elevated
smoke) with a top that changes by less than --top-step from profile to profile.  Every profile of a run is placed
by terra_blocks.overpass(): the Terra orbit, path and block over it on the descending node nearest in time, the
cross-track distance and the time gap.  An event is one run inside one block; it counts when at least --min-profiles
of its profiles lie within the block (141 km wide) and within --gap minutes of the Terra overpass.

Where the block stands:
  digitised      in the official library and in the product (product v2 rows)
  neighbour      next to a digitised block, already run (product nb rows)
  library orbit  the orbit is in the library but this block was never run: its L1B2 is local, the chain can run now
                 (listed only when the block really has L1B2 data, from the file's block table)
  download       orbit not in the library

usage: python calipso_collocations.py [--years 2017,2018] [--min-load 0.3] [--gap 20] [--events calipso_events.csv]
"""
import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402
import terra_blocks as T  # noqa: E402
from product_validate_strip import load_product  # noqa: E402

A = PATHS.OUT
SUB = {3: "polluted continental/smoke", 6: "elevated smoke"}


def t_of(utc):
    """Minutes since the epoch of CALIPSO's yymmdd.fraction-of-day time."""
    return np.array([dt.datetime(2000 + int(u // 10000), int(u // 100 % 100), int(u) % 100, tzinfo=dt.timezone.utc).timestamp() / 60 + (u % 1) * 1440 for u in utc])


def l1b2_blocks(orbit):
    """Block numbers that have L1B2 data in the orbit's AN-camera file."""
    import minxrep as M
    from pyhdf.HDF import HDF
    from pyhdf import hdfext as C
    from pyhdf.VS import VS
    try:
        hdf = HDF(str(M.l1b2(f"{int(orbit):06d}", "AN")), C.DFACC_READ); vs = VS(hdf)
        vd = vs.attach("PerBlockMetadataCommon"); recs = np.array(vd.read(vd.inquire()[0]), float)
        vd.detach(); vs.end(); hdf.close()
        return set(recs[:, 0].astype(int).tolist())
    except Exception:
        return set()


def runs(df, step):
    """Smoke runs of every granule: consecutive profiles with one strong smoke layer each and a continuous top."""
    d = df.sort_values(["granule", "profile"]).copy()
    d["t"] = t_of(d.utc)
    new = (d.granule != d.granule.shift()) | (d.profile != d.profile.shift() + 1) | (d.top - d.top.shift()).abs().gt(step)
    d["run"] = new.cumsum()
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="2017,2018"); ap.add_argument("--min-load", type=float, default=0.3, help="largest optical-depth proxy of the run")
    ap.add_argument("--gap", type=float, default=20.0, help="minutes between the two overpasses"); ap.add_argument("--min-profiles", type=int, default=3, help="profiles of the run inside the block and the time window")
    ap.add_argument("--top-step", type=float, default=1.5, help="km: a jump of the layer top starts a new run")
    ap.add_argument("--events", default=str(A / "calipso_events.csv")); ap.add_argument("--other-loads", default="0.1,0.5,1.0", help="also count events for these loads")
    ap.add_argument("--report-only", action="store_true", help="read the event table of an earlier run instead of placing the profiles again (about 3 minutes per year)")
    a = ap.parse_args()

    if a.report_only:
        print(report(pd.read_csv(a.events), a), flush=True); return
    df = pd.concat([pd.read_csv(A / f"calipso_smoke_layers_{y}.csv.gz") for y in a.years.split(",")], ignore_index=True)
    smoke = df[df["sub"].isin([3, 6])]
    strong = smoke.sort_values("load").drop_duplicates(["granule", "profile"], keep="last")       # the strongest smoke layer of a profile
    d = runs(strong, a.top_step)
    g = d.groupby("run").agg(granule=("granule", "first"), p0=("profile", "min"), p1=("profile", "max"), n=("profile", "size"), load=("load", "max"), top=("top", "median"), base=("base", "median"),
                              sub=("sub", lambda s: s.mode()[0]), kind=("kind", lambda s: "strat" if (s == "strat").mean() > 0.5 else "aer"), lat=("lat", "median"), lon=("lon", "median"), t=("t", "median"))
    print(f"{len(df):,} aerosol layers in {d.granule.nunique():,} daytime granules | {len(smoke):,} smoke layers | {len(g):,} smoke runs (at least one profile; top step {a.top_step} km)", flush=True)

    lib_blocks = set(load_product("v2"))
    nb_blocks = set(load_product("nb")) - lib_blocks
    lib_orbits = {x[2] for x in __import__("json").load(open(A / "library_index.json"))}
    checked = {}

    def place(r):
        """Terra orbit, block, cross-track distance and gap of every profile of a run; then its event."""
        q = d[d.run == r.name]
        o = [T.overpass(t, la, lo) for t, la, lo in zip(q.t, q.lat, q.lon)]
        if any(x is None for x in o):
            return None
        key = [(x["orbit"], x["blk"]) for x in o]
        best, n_in = None, 0
        for k in set(key):                                           # the block holding most of the run's profiles inside the block and the window
            m = sum(1 for x, kk in zip(o, key) if kk == k and x["in_block"] and abs(x["gap_min"]) <= a.gap)
            if m > n_in:
                best, n_in = k, m
        if best is None or n_in < a.min_profiles:
            return None
        inside = [x for x, kk in zip(o, key) if kk == best and x["in_block"] and abs(x["gap_min"]) <= a.gap]
        orbit, blk = best; k6 = f"{orbit:06d}"                                  # product keys carry the orbit as six characters
        if (k6, blk) in lib_blocks:
            where = "digitised"
        elif (k6, blk) in nb_blocks:
            where = "neighbour"
        elif f"{orbit:06d}" in lib_orbits:
            if orbit not in checked:
                checked[orbit] = l1b2_blocks(orbit)
            where = "library orbit" if blk in checked[orbit] else "no L1B2 data"
        else:
            where = "download"
        return dict(granule=r.granule, profile=int(q.profile.mean()), orbit=orbit, path=T.path_of(orbit), blk=blk, where=where, n_profiles=len(inside), n_run=int(r.n), load=float(r.load),
                    top=float(r.top), base=float(r.base), cen=float(np.median(q.cen)), sub=SUB.get(int(r["sub"]), "?"), kind=r.kind, lat=float(np.mean([x["lat"] for x in inside])),
                    lon=float(np.mean([x["lon"] for x in inside])), cross_km=float(np.median([x["cross_km"] for x in inside])), gap_min=float(np.mean([x["gap_min"] for x in inside])),
                    terra_utc=T.utc(np.mean([x["t_terra"] for x in inside])), cal_utc=T.utc(r.t))

    ev = pd.DataFrame([e for e in (place(r) for _k, r in g.iterrows()) if e is not None])
    ev.to_csv(a.events, index=False)
    print(report(ev, a), flush=True)


CLASSES = ("digitised", "neighbour", "library orbit", "no L1B2 data", "download")


def report(ev, a):
    """Events by load threshold and class, and a table per class at the main threshold."""
    if not len(ev):
        return "no events"
    ev = ev.assign(year=ev.granule.str[35:39], month=ev.granule.str[40:42])
    L = [f"== CALIPSO smoke runs against Terra's blocks ({a.years}) | event: >= {a.min_profiles} profiles of the run at least 5 km inside one Terra block, |gap| <= {a.gap:g} min",
         f"   {len(ev):,} events (any load)"]
    for load in sorted({a.min_load, *[float(x) for x in a.other_loads.split(",")]}):
        e = ev[ev.load >= load]
        L.append(f"   load >= {load:3.1f}: {len(e):5d} events in {e.orbit.nunique():4d} Terra orbits, {len(set(zip(e.orbit, e.blk))):5d} blocks | "
                 + "; ".join(f"{w} {int((e['where'] == w).sum())} ev / {e[e['where'] == w].orbit.nunique()} orb / {len(set(zip(e[e['where'] == w].orbit, e[e['where'] == w].blk)))} blk" for w in CLASSES))
    e = ev[ev.load >= a.min_load]
    L.append(f"   by class at load >= {a.min_load}: events | orbits | blocks to run (not run yet) | profiles per event | layer top (km above sea level) | elevated smoke | latitude median | months")
    for w in CLASSES:
        q = e[e["where"] == w]
        if len(q):
            L.append(f"      {w:14s} {len(q):5d} | {q.orbit.nunique():4d} | {len(set(zip(q.orbit, q.blk))):5d} | {q.n_profiles.median():4.0f} | {q.top.median():4.2f} (base {q.base.median():4.2f}) | {100 * q['sub'].eq('elevated smoke').mean():3.0f}% | {q.lat.median():5.0f} | {q.month.min()}..{q.month.max()}")
    L.append(f"   all classes at load >= {a.min_load}: gap median {e.gap_min.median():+.0f} min (p10 {e.gap_min.quantile(0.1):+.0f}, p90 {e.gap_min.quantile(0.9):+.0f}) | cross-track median {e.cross_km.abs().median():.0f} km"
             f" | {100 * e.lat.abs().lt(60).mean():.0f}% below 60 deg | {100 * e.kind.eq('strat').mean():.0f}% stratospheric | load median {e.load.median():.2f}")
    L.append("   by month: " + ", ".join(f"{y}-{m}: {n}" for (y, m), n in e.groupby(["year", "month"]).size().items()))
    L.append("   by latitude band (abs): " + ", ".join(f"{iv.left:.0f}-{iv.right:.0f}: {n}" for iv, n in e.groupby(pd.cut(e.lat.abs(), [0, 45, 55, 60, 65, 70, 75, 90]), observed=True).size().items()))
    text = "\n".join(L); Path(a.events).with_suffix(".txt").write_text(text + "\n")
    return text


if __name__ == "__main__":
    main()
