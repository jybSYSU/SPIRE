#!/usr/bin/env python3
"""Every aerosol layer CALIOP reported along its daytime tracks, as one compact table (for the collocation search
with MISR; the raw granules are then never needed again).

One row per aerosol layer of the 5 km aerosol profile product (release 4.51, paths.CALIPSO/<year>/Apr/*ZD.hdf):
granule, profile, position, time, altitude of top, base and extinction centroid, subtype, a proxy of the layer's
optical depth (extinction integrated over its bins) and the largest extinction in it.  Layers are the runs of aerosol
bins in Atmospheric_Volume_Description (calipso_compare.layers); the 399 bins run top-down.

usage: python calipso_scan.py --years 2017,2018 [--procs 4] [--min-load 0.01]
"""
import argparse
import glob
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from pyhdf.SD import SD, SDC

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402
import calipso_compare as K  # noqa: E402
import terra_blocks as T  # noqa: E402

CAL = PATHS.CALIPSO
A = PATHS.OUT
MIN_LOAD = 0.01


def one(path):
    """Rows of one granule (a list of tuples; None when the file cannot be read)."""
    try:
        sd = SD(path, SDC.READ)
        g = lambda n: np.array(sd.select(n)[:])                      # the whole array (np.array(sds) does not read it)
        lat, lon, utc = (g(n)[:, 1] for n in ("Latitude", "Longitude", "Profile_UTC_Time"))
        avd, ext = g("Atmospheric_Volume_Description")[:, :, 0], g("Extinction_Coefficient_532")
        surf = g("Surface_Elevation_Statistics")[:, 2]
        sd.end()
    except Exception as e:
        return [("ERROR", path, str(e))]
    out = []
    for i in range(len(lat)):
        if not utc[i] > 0:
            continue
        for l in K.layers(avd[i], ext[i]):
            if l["kind"] in ("aer", "strat") and l["load"] >= MIN_LOAD:
                out.append((Path(path).name, i, lat[i], lon[i], utc[i], l["kind"], l["sub"], l["top"], l["base"], l["cen"], l["load"], l["emax"], surf[i]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="2017,2018"); ap.add_argument("--procs", type=int, default=4); ap.add_argument("--min-load", type=float, default=0.01)
    ap.add_argument("--limit", type=int, default=0, help="granules per year (a test)")
    a = ap.parse_args()
    global MIN_LOAD
    MIN_LOAD = a.min_load
    for year in a.years.split(","):
        files = sorted(glob.glob(str(CAL / year / "Apr" / "*ZD.hdf")))
        if a.limit:
            files = files[:a.limit]
        dest = A / f"calipso_smoke_layers_{year}.csv.gz"
        t0, n, bad, chunks = time.time(), 0, 0, []
        with Pool(a.procs) as pool:
            for rows in pool.imap_unordered(one, files, chunksize=8):
                n += 1
                if rows and rows[0][0] == "ERROR":
                    bad += 1; print("unreadable:", rows[0][1], rows[0][2][:80], flush=True); continue
                chunks += rows
                if n % 250 == 0:
                    print(f"{year}: {n}/{len(files)} granules, {sum(map(len, chunks)) if False else len(chunks)} layers, {time.time() - t0:.0f} s", flush=True)
        df = pd.DataFrame(chunks, columns=["granule", "profile", "lat", "lon", "utc", "kind", "sub", "top", "base", "cen", "load", "emax", "surface"])
        df["year"] = year
        df.sort_values(["granule", "profile", "base"], inplace=True)
        df.to_csv(dest, index=False)
        smoke = df[df["sub"].isin([3, 6])]
        print(f"{year}: {n} daytime granules ({bad} unreadable), {len(df)} aerosol layers with optical-depth proxy >= {MIN_LOAD}, of which {len(smoke)} classified smoke"
              f" (polluted continental/smoke or elevated smoke) -> {dest.name}  [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
