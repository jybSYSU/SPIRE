#!/usr/bin/env python3
"""Whole overpasses: every smoke run CALIOP saw along the CALIPSO tracks that cross orbits already in the product,
against the automatic detections of those orbits (digitised blocks and their neighbours alike), and the official
points where there are any.  No Terra orbit model is needed: the orbit of each granule comes from the candidate
table of 2026-11-28, and the time gap is taken from the product rows.

Per overpass:
  smoke runs     >= --min-profiles consecutive profiles whose strongest layer is classified smoke (polluted
                 continental/smoke or elevated smoke) with a top that changes < --top-step, and an optical-depth
                 proxy >= --min-load somewhere in the run
  for each run   is the automatic chain on the track there (a point with a wind-corrected height within --max-dist
                 km of the track, over the run's profiles), and are the official points; heights against the dominant
                 layer of the nearest profile
  also           the automatic points on the track where the lidar saw no aerosol layer at all

The 18 overpasses are the only ones where a digitised plume came within 50 km of CALIPSO, so they are a biased
sample of places; the chain's detections in them are still blind to the lidar.

usage: python calipso_orbits.py [--tags v2,nb,v2c] [--min-load 0.3]
"""
import argparse
import datetime as dt
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyhdf.SD import SD, SDC

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402
import calipso_compare as K  # noqa: E402
import compare_plume_files as C  # noqa: E402
import terra_blocks as T  # noqa: E402
from product_validate_strip import load_product  # noqa: E402

A = PATHS.OUT
SUB = {3: "polluted continental/smoke", 6: "elevated smoke"}


def minutes(u):
    """Minutes since the epoch of CALIPSO's yymmdd.fraction-of-day time (array)."""
    return np.array([dt.datetime(2000 + int(x // 10000), int(x // 100 % 100), int(x) % 100, tzinfo=dt.timezone.utc).timestamp() / 60 + (x % 1) * 1440 for x in np.atleast_1d(u)])


def read_all(gran, cache=True):
    """Every profile of a daytime granule: position, time and layers.  Decoded once into results_auto/calipso_gran/
    (a granule costs 5-60 s to read on a busy network disk; its decoded layers are 2 MB)."""
    f = A / "calipso_gran" / (Path(gran).stem + ".pkl")
    if cache and f.exists():
        d = pickle.load(open(f, "rb"))
    else:
        m = K.re.search(r"\.(\d{4})-\d\d-\d\dT", gran)
        sd = SD(str(K.CAL / m.group(1) / "Apr" / gran), SDC.READ)
        g = lambda n: np.array(sd.select(n)[:])
        lat, lon, utc = (g(n)[:, 1] for n in ("Latitude", "Longitude", "Profile_UTC_Time"))
        avd, ext = g("Atmospheric_Volume_Description")[:, :, 0], g("Extinction_Coefficient_532")
        sd.end()
        ok = utc > 0
        lat, lon, utc, avd, ext = lat[ok], lon[ok], utc[ok], avd[ok], ext[ok]
        d = dict(lat=lat, lon=lon, utc=utc, lat0=float(np.median(lat)), lay=[K.layers(v, e) for v, e in zip(avd, ext)], t=minutes(utc))
        if cache:
            f.parent.mkdir(parents=True, exist_ok=True)
            pickle.dump(d, open(f.with_suffix(".tmp"), "wb")); f.with_suffix(".tmp").replace(f)
    d["x"], d["y"] = K.xy(K.wrap(d["lon"]), d["lat"], d["lat0"])
    d["s"] = np.concatenate([[0], np.cumsum(np.hypot(np.diff(d["x"]), np.diff(d["y"])))])
    return d


def smoke_runs(d, min_load, top_step):
    """[(first, last)] profile index of the smoke runs."""
    best, top = [], []
    for ls in d["lay"]:
        a = [l for l in ls if l["kind"] in ("aer", "strat") and l["sub"] in (3, 6)]
        best.append(max(a, key=lambda l: l["load"])["load"] if a else 0.0); top.append(max(a, key=lambda l: l["load"])["top"] if a else np.nan)
    best, top = np.array(best), np.array(top)
    on = best > 0
    new = ~on | np.r_[True, np.diff(top) < -top_step] | np.r_[True, np.diff(top) > top_step]     # a new run where the top jumps either way
    run = np.cumsum(new)
    out = []
    for r in np.unique(run[on]):
        idx = np.where(run == r)[0]
        if len(idx) >= 3 and best[idx].max() >= min_load:
            out.append((int(idx[0]), int(idx[-1])))
    return out


def median(h):
    return float(np.median(h)) if len(h) else np.nan


def inside_share(m, sel, jj, lays):
    """Share of the selected points whose wind-corrected height lies in the dominant aerosol layer of their nearest profile."""
    if not sel.any():
        return np.nan
    k = 0
    for h, j in zip(m.wwnd.to_numpy()[sel], jj[sel]):
        L = K.pick(lays[j], h / 1000, "dominant")
        k += bool(L and 1000 * (L["base"] - 0.05) <= h <= 1000 * (L["top"] + 0.05))
    return k / int(sel.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="v2,nb,v2c"); ap.add_argument("--min-load", type=float, default=0.3); ap.add_argument("--max-dist", type=float, default=5.0)
    ap.add_argument("--min-profiles", type=int, default=3, help="profiles of the lidar run over which the chain must be on the track")
    ap.add_argument("--top-step", type=float, default=1.5); ap.add_argument("--out", default=str(A / "calipso_orbits.csv"))
    a = ap.parse_args()
    cand = pd.read_csv(K.CAND, dtype=str).drop_duplicates(["calipso_granule"])
    lib = json.load(open(A / "library_index.json"))
    rows = load_product(a.tags)
    out = []
    for r in cand.itertuples():
        orbit = r.official_file[8:14]
        d = read_all(r.calipso_granule)
        files = [("official", p) for _m, _o, ob, _b, _k, p in lib if int(ob) == int(orbit)]
        files += [("automatic", x["file"]) for (o, _b), q in rows.items() if o == orbit for x in q["dets"] if "error" not in x and x.get("file")]
        m = K.misr_points(sorted(set(files)))
        off, aut = m[m.src == "official"], m[m.src == "automatic"]
        pa = K.to_track(aut.lon, aut.lat, d) if len(aut) else (np.zeros(0), np.full(0, np.inf), np.zeros(0))
        po = K.to_track(off.lon, off.lat, d) if len(off) else (np.zeros(0), np.full(0, np.inf), np.zeros(0))
        ja, jo = np.rint(pa[2]).astype(int), np.rint(po[2]).astype(int)
        on_a, on_o = pa[1] <= a.max_dist, po[1] <= a.max_dist
        runs = smoke_runs(d, a.min_load, a.top_step)
        for f0, f1 in runs:
            ls = [l for k in range(f0, f1 + 1) for l in d["lay"][k] if l["kind"] in ("aer", "strat")]
            L = max(ls, key=lambda l: l["load"])
            sa, so = on_a & (ja >= f0 - 1) & (ja <= f1 + 1), on_o & (jo >= f0 - 1) & (jo <= f1 + 1)
            mid = (f0 + f1) // 2
            o = T.overpass(d["t"][mid], d["lat"][mid], d["lon"][mid])      # the Terra block the run lies in: only there could the chain have run
            if o is None:
                continue
            out.append(dict(orbit=orbit, blk=o["blk"], in_product=(orbit, o["blk"]) in rows, cross_km=o["cross_km"], in_swath=o["in_swath"], terra_utc=T.utc(o["t_terra"]),
                            gap_min=float(d["t"][mid] - o["t_terra"]), granule=r.calipso_granule, first=f0, last=f1, n=f1 - f0 + 1, km=float(d["s"][f1] - d["s"][f0]), lat=float(d["lat"][mid]), lon=float(d["lon"][mid]),
                            top=L["top"], base=L["base"], load=L["load"], sub=SUB.get(L["sub"], "?"), kind=L["kind"],
                            auto_n=int(sa.sum()), auto_h=median(aut.wwnd.to_numpy()[sa]), auto_inside=inside_share(aut, sa, ja, d["lay"]),
                            off_n=int(so.sum()), off_h=median(off.wwnd.to_numpy()[so]), off_inside=inside_share(off, so, jo, d["lay"])))
        bare = on_a & np.array([not any(l["kind"] in ("aer", "strat") for l in d["lay"][j]) for j in ja])
        out.append(dict(orbit=orbit, blk=-1, in_product=True, cross_km=np.nan, in_swath=True, terra_utc="", gap_min=np.nan, granule=r.calipso_granule, first=-1, last=-1, n=0, km=0.0, lat=np.nan, lon=np.nan, top=np.nan, base=np.nan, load=np.nan,
                        sub="automatic points on the track with no lidar aerosol layer", kind="none",
                        auto_n=int(bare.sum()), auto_h=float(np.median(aut.wwnd.to_numpy()[bare])) if bare.any() else np.nan, auto_inside=np.nan, off_n=0, off_h=np.nan, off_inside=np.nan))
        print(f"{orbit} {r.calipso_granule[33:52]}: {len(d['lat'])} profiles, {len(runs)} smoke runs, {len(aut)} automatic points ({int(on_a.sum())} on the track), {len(off)} official points ({int(on_o.sum())} on the track)", flush=True)
    R = pd.DataFrame(out); R.to_csv(a.out, index=False)
    S = R[R.n > 0]
    P = S[S.in_product & S.in_swath]
    L = [f"== smoke runs CALIOP saw along the {S.orbit.nunique()} overpasses that cross orbits in the product (tags {a.tags}) | run: >= 3 profiles, optical-depth proxy >= {a.min_load} | on the track = within {a.max_dist:g} km",
         f"   {len(S)} runs; inside MISR's swath {int(S.in_swath.sum())}; in a block that is in the product {len(P)} (in {P.orbit.nunique() if len(P) else 0} orbits) -- only these could the chain have seen",
         f"   of the runs in product blocks: {100 * P.cross_km.abs().median() if len(P) else float('nan'):.0f} km median off the path centre | gap CALIPSO - Terra median {P.gap_min.median() if len(P) else float('nan'):+.0f} min"
         f" | median length {P.n.median() if len(P) else float('nan'):.0f} profiles ({P.km.median() if len(P) else float('nan'):.0f} km), lidar top {P.top.median() if len(P) else float('nan'):.2f} km, base {P.base.median() if len(P) else float('nan'):.2f} km above sea level"]
    for name, m in (("all", np.ones(len(P), bool) if len(P) else np.zeros(0, bool)), ("gap <= 20 min", P.gap_min.abs() <= 20), ("load >= 1", P.load >= 1.0)):
        q = P[m]
        if len(q):
            on = q.auto_n >= a.min_profiles
            L.append(f"   runs in product blocks, {name:13s}: n {len(q):3d} | chain on the track {int(on.sum()):3d} ({100 * on.mean():3.0f}%) | official points on the track {int((q.off_n > 0).sum()):3d}"
                     f" | with the gap <= 20 min n {int((q.gap_min.abs() <= 20).sum())}, chain there {int(((q.gap_min.abs() <= 20) & on).sum())}")
    seen = P[P.auto_n >= a.min_profiles]
    if len(seen):
        L.append(f"   heights where the chain is on the track ({len(seen)} runs): median automatic W {seen.auto_h.median() / 1000:.2f} km, lidar top {seen.top.median():.2f} km | share of the points inside the lidar layer, median over runs {100 * seen.auto_inside.median():.0f}%, mean {100 * seen.auto_inside.mean():.0f}%")
    so = P[P.off_n > 0]
    if len(so):
        L.append(f"   official points on the track ({len(so)} runs): median W {so.off_h.median() / 1000:.2f} km, lidar top {so.top.median():.2f} km | inside the lidar layer, median over runs {100 * so.off_inside.median():.0f}%, mean {100 * so.off_inside.mean():.0f}%")
    missed = P[(P.auto_n < a.min_profiles) & (P.gap_min.abs() <= 30)]
    if len(missed):
        L.append("   runs in product blocks within 30 min of the overpass where the chain is not on the track: " + "; ".join(f"{o} B{b:03d} {int(n)} profiles load {ld:.1f} top {tp:.1f} km official {int(k)}" for o, b, n, ld, tp, k in zip(missed.orbit, missed.blk, missed.n, missed.load, missed.top, missed.off_n)))
    b = R[R.n == 0]
    L.append(f"   automatic points on the track where the lidar saw no aerosol layer at the nearest profile: {int(b.auto_n.sum())} (per overpass: {', '.join(f'{o}:{int(v)}' for o, v in zip(b.orbit, b.auto_n) if v)})")
    text = "\n".join(L); print(text, flush=True)
    Path(a.out).with_suffix(".txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
