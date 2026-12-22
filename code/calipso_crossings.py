#!/usr/bin/env python3
"""Every CALIPSO profile of a period, placed on the blocks of a product: the crossing table that calipso_compare.py
--events and calipso_blind.py take as their candidate list (2026-12-22).

calipso_collocations.py selects blocks by the lidar's smoke runs.  This tool selects them by geometry alone: a block
of the product that the CALIPSO ground track crosses within --gap minutes of the Terra overpass, whatever the lidar
saw there.  The blocks are then a sample of places, not of smoke.  Only the day-side granules (ZD) are read, as in
the other tools; a block is one event, with the profile in the middle of its crossing as the candidate profile.

usage: python calipso_crossings.py --tags v2,nb,v2c,nbc --from 2017-06-01 --to 2017-09-01 --out calipso_crossings_2017.csv
       python calipso_crossings.py --rows "product_v11_p*.jsonl" --from 2021-07-01 --to 2021-08-01 --out calipso_crossings_2021_07.csv
"""
import argparse
import datetime as dt
import glob
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from pyhdf.SD import SD, SDC

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import calipso_compare as K  # noqa: E402
import terra_blocks as T  # noqa: E402
from product_validate_strip import load_product  # noqa: E402

BLOCKS, GAP = set(), 20.0


def minutes(u):
    """Minutes since the epoch of CALIPSO's yymmdd.fraction-of-day time (array)."""
    return np.array([dt.datetime(2000 + int(x // 10000), int(x // 100 % 100), int(x) % 100, tzinfo=dt.timezone.utc).timestamp() / 60 + (x % 1) * 1440
                     for x in np.atleast_1d(u)])


def one(gran):
    """(granule, profile index in the file, orbit, block, gap, cross-track km, lat, lon) of the profiles that cross a block of the product."""
    m = re.search(r"\.(\d{4})-\d\d-\d\dT", gran)
    sd = SD(str(K.CAL / m.group(1) / "Apr" / gran), SDC.READ)
    lat, lon, utc = (np.array(sd.select(n)[:, 1], float) for n in ("Latitude", "Longitude", "Profile_UTC_Time"))
    sd.end()
    t = minutes(utc[utc > 0]); idx = np.where(utc > 0)[0]
    out = []
    for j, tt in zip(idx, t):
        o = T.overpass(tt, lat[j], lon[j])
        if o is None or not o["in_swath"] or abs(o["gap_min"]) > GAP:
            continue
        if (f"{o['orbit']:06d}", o["blk"]) in BLOCKS:
            out.append((gran, int(j), o["orbit"], o["blk"], o["gap_min"], o["cross_km"], lat[j], lon[j]))
    return out


def granules(a, b):
    """Names of the day-side granules with a start time in [a, b)."""
    out = []
    for y in range(a.year, b.year + 1):
        d = K.CAL / str(y) / "Apr"
        if d.is_dir():
            out += [p.name for p in d.iterdir() if p.name.endswith("ZD.hdf") and (m := re.search(r"\.(\d{4}-\d\d-\d\d)T", p.name))
                    and a <= dt.datetime.strptime(m.group(1), "%Y-%m-%d") < b]
    return sorted(out)


def main():
    global BLOCKS, GAP
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default=None, help="product tags of results_auto (comma separated, a later tag wins)")
    ap.add_argument("--rows", default=None, help="product rows: a glob of JSONL files (instead of --tags)")
    ap.add_argument("--from", dest="a", required=True); ap.add_argument("--to", dest="b", required=True)
    ap.add_argument("--gap", type=float, default=20.0, help="minutes between the two overpasses")
    ap.add_argument("--min-profiles", type=int, default=3, help="profiles of the crossing inside the block")
    ap.add_argument("--procs", type=int, default=6); ap.add_argument("--out", required=True)
    ap.add_argument("--orbits", default=None, help="one orbit per line: every block (1-180) of these orbits is a candidate (instead of --tags/--rows)")
    ap.add_argument("--l1b2", action="store_true", help="with --orbits: keep the blocks that have L1B2 data")
    ap.add_argument("--exclude-tags", default=None, help="with --orbits: product tags whose blocks are left out of the block list (already run)")
    ap.add_argument("--cal-dir", default=None, help="root of the CALIOP granules (default: the one of calipso_compare.py)")
    ap.add_argument("--blocks-out", default=None, help="with --orbits: write 'orbit blk' of the blocks to run here")
    a = ap.parse_args()
    if a.cal_dir:
        K.CAL = Path(a.cal_dir)
    if a.orbits:
        orbs = sorted({l.split()[0].zfill(6) for l in open(a.orbits) if l.strip()})
        rows = {(o, b): None for o in orbs for b in range(1, 181)}
    elif a.rows:
        rows = {}
        for f in sorted(glob.glob(a.rows)):
            for l in open(f):
                if l.strip():
                    try:
                        r = json.loads(l)
                    except ValueError:
                        continue
                    if "error" not in r:
                        rows[(r["orbit"], int(r["blk"]))] = r
    else:
        rows = load_product(a.tags)
    BLOCKS, GAP = set(rows), a.gap
    gr = granules(dt.datetime.strptime(a.a, "%Y-%m-%d"), dt.datetime.strptime(a.b, "%Y-%m-%d"))
    print(f"{len(BLOCKS):,} candidate blocks ({'all blocks of the given orbits' if a.orbits else 'of the product'}); "
          f"{len(gr):,} day-side granules from {a.a} to {a.b}; gap {a.gap:g} min", flush=True)
    hits = []
    with Pool(a.procs) as pool:
        for k, h in enumerate(pool.imap_unordered(one, gr, chunksize=4)):
            hits += h
            if (k + 1) % 100 == 0:
                print(f"  {k + 1}/{len(gr)} granules, {len(hits):,} profiles on a block", flush=True)
    df = pd.DataFrame(hits, columns=["granule", "profile", "orbit", "blk", "gap_min", "cross_km", "lat", "lon"])
    ev = []
    for (orbit, blk), g in df.groupby(["orbit", "blk"]):
        if len(g) < a.min_profiles:
            continue
        top = g.granule.value_counts().index[0]
        gg = g[g.granule == top]
        ev.append(dict(granule=top, profile=int(round(gg.profile.median())), orbit=f"{orbit:06d}", blk=int(blk), where="crossing", n_profiles=len(g),
                       lat=float(gg.lat.mean()), lon=float(gg.lon.mean()), cross_km=float(gg.cross_km.median()), gap_min=float(g.gap_min.mean()), load=np.nan))
    ev = pd.DataFrame(ev, columns=["granule", "profile", "orbit", "blk", "where", "n_profiles", "lat", "lon", "cross_km", "gap_min", "load"])
    ev = ev.sort_values(["orbit", "blk"]).reset_index(drop=True)
    if a.orbits:
        n0 = len(ev)
        if a.l1b2:
            import calipso_collocations as CC
            with Pool(a.procs) as pool:
                have = dict(zip(sorted(set(ev.orbit)), pool.map(CC.l1b2_blocks, [int(o) for o in sorted(set(ev.orbit))], chunksize=8)))
            ev = ev[[b in have[o] for o, b in zip(ev.orbit, ev.blk)]].reset_index(drop=True)
            print(f"   with L1B2 data: {len(ev):,} of {n0:,}")
        if a.exclude_tags:
            done = set(load_product(a.exclude_tags))
            ev = ev[[(o, int(b)) not in done for o, b in zip(ev.orbit, ev.blk)]].reset_index(drop=True)
            print(f"   not already in the products {a.exclude_tags}: {len(ev):,}")
        if a.blocks_out:
            Path(a.blocks_out).write_text("".join(f"{o} {b}\n" for o, b in zip(ev.orbit, ev.blk)))
    ev.to_csv(a.out, index=False)
    n = len(ev)
    print(f"{len(df):,} profiles on {n:,} blocks -> {a.out}")
    if n:
        print(f"   profiles per block: median {ev.n_profiles.median():.0f} (min {ev.n_profiles.min()}, max {ev.n_profiles.max()}); "
              f"gap min: median {ev.gap_min.median():+.1f} (min {ev.gap_min.min():+.1f}, max {ev.gap_min.max():+.1f}); "
              f"latitude: {ev.lat.min():.1f} to {ev.lat.max():.1f}")


if __name__ == "__main__":
    main()
