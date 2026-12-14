#!/usr/bin/env python3
"""Extent or direction: which of MINX's two manual inputs costs more when it is made automatic?  (The four-group
experiment of the paper plan, T07.)

Per official plume inside one block with a matched automatic detection (score > 0.5, IoU > 0.3; its best detection),
the stereo replica runs on
  OO  the official file as it is (operator's polygon, direction line and points)   the replica's own agreement with MINX
  MM  the official polygon and direction, the chain's 1.1 km point sampling         + the point sampling
  AM  the automatic polygon, official direction          extent automatic
  MA  the official polygon, automatic direction          direction automatic (axis away from the fire + stereo check, as the chain)
  AA  the automatic polygon, automatic direction          the product's own run (read from its rows, not run again)
and every group's median wind-corrected height above terrain is set against the official one.  Official plumes that
cross a block edge are left out (the synthetic input file cannot hold them; they have their own analysis).
The plumes are processed in a random order, so the rows written so far are an unbiased subsample at any time.

usage: python fourgroup_test.py --tags v2,v2c --pairs results_auto/plumes_v2v2c.csv --n 0 --part 0/6   (n 0 = every plume)
"""
import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as P  # noqa: E402
import autochain as A  # noqa: E402
import candgen as C  # noqa: E402
import firepoints as F  # noqa: E402
import product_validate_strip as S  # noqa: E402

GROUPS = ("OO", "MM", "AM", "MA", "AA")


def fold(a, b):
    return np.abs((np.asarray(a, float) - np.asarray(b, float) + 180) % 360 - 180)


def elongation(P):
    """Axis ratio (long / short) of a polygon: 1 = round, large = elongated."""
    m = np.zeros((A.NROW * A.BAND, A.NCOL * A.BAND), np.uint8); cv2.fillPoly(m, [np.round(P).astype(np.int32)], 1)
    ys, xs = np.where(m > 0)
    if len(xs) < 3:
        return np.nan
    c = np.stack([xs, ys], 1).astype(float); rel = c - c.mean(0)
    w = np.sort(np.linalg.eigvalsh(rel.T @ rel / len(c)))
    return float(np.sqrt(max(w[1], 1e-9) / max(w[0], 1e-9)))


def run(orbit, blk, verts, az, geo, name, tag="fg"):
    """Replica on one polygon with a direction line of azimuth az: (n_points, n_wwnd, median W/Wnd above terrain, median NoWnd)."""
    dline = A.direction_line(np.asarray(verts[0], float), geo, azimuth_deg=az, length_px=120.0)
    with contextlib.redirect_stdout(io.StringIO()):
        out, f = A.run_plume(orbit, blk, np.asarray(verts, float), dline, geo, name, tag=tag)
    s = A.summarize_plume(out, az)
    return dict(n=int(s["n_wwnd"]), npts=int(s["n_points"]), cov=(s["n_wwnd"] / s["n_points"]) if s["n_points"] else np.nan, h=s["wwnd_median"], h0=s["nownd_median"], file=str(f))


def run_official(orbit, blk, path, stem):
    """The replica on the official file itself (its polygon, direction line and points)."""
    import minxrep
    with contextlib.redirect_stdout(io.StringIO()):
        out, s = minxrep.run(f"O{orbit}-B0{blk}", band="Blue", cams="ABC", geom="gp", tag="fg", ref=str(path), stem=stem)
    h = np.array([np.nan if o["h"] is None else o["h"] for o in out], float); ok = np.isfinite(h) & (h > 0)
    return dict(n=int(ok.sum()), npts=len(out), cov=ok.mean() if len(out) else np.nan, h=float(np.median(h[ok])) if ok.any() else np.nan, az=s["dir_deg"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="v2,v2c", help="product tags of the automatic polygons and the AA group (a later tag wins)")
    ap.add_argument("--pairs", default=str(A.OUT / "plumes_v2v2c.csv"))
    ap.add_argument("--n", type=int, default=0, help="plumes drawn at random (seed 0); 0 = all")
    ap.add_argument("--part", default="0/1"); ap.add_argument("--gate", type=int, default=3)
    ap.add_argument("--out", default=str(A.OUT / "fourgroup.csv")); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    base = Path(a.out)
    if not a.report_only:
        run_all(a)
    parts = sorted(A.OUT.glob(f"{base.stem}_p*.csv")) if base.with_suffix(".csv").with_name(base.stem + "_p0.csv").exists() else [base]
    report(pd.concat([pd.read_csv(f, dtype={"orbit": str}) for f in parts], ignore_index=True).drop_duplicates(["orbit", "blk", "plume"]), a.gate, base)


def run_all(a):
    paths = {}
    for month, odir, orbit, blk, kind, path in json.load(open(A.OUT / "library_index.json")):
        paths.setdefault((orbit, int(blk)), path)
    p = pd.read_csv(a.pairs, dtype={"orbit": str}); p["orbit"] = p.orbit.str.zfill(6)
    for k in ("blk", "plume", "rank"):
        p[k] = p[k].astype(int)
    p = p[p.best_for_plume.astype(bool) & ~p.cross.astype(bool) & p.h_official.notna() & p.daz.notna() & (p.score > 0.5)]
    p = p.sort_values(["orbit", "blk", "plume"])
    if a.n and a.n < len(p):
        p = p.sample(a.n, random_state=0).sort_values(["orbit", "blk", "plume"])
    p = p.sample(frac=1, random_state=1)                                                     # a random order: whatever is done is a random subsample
    i, n = (int(x) for x in a.part.split("/"))
    p = p.iloc[i::n]
    dest = Path(a.out) if n == 1 else Path(a.out).with_name(f"{Path(a.out).stem}_p{i}.csv")      # every shard writes its own file
    prev = pd.read_csv(dest, dtype={"orbit": str}) if (a.resume and dest.exists()) else None
    done = set(zip(prev.orbit.str.zfill(6), prev.blk, prev.plume)) if prev is not None else set()
    print(f"{len(p)} plumes to run in this part ({len(done)} done), tags {a.tags}, file {dest.name}", flush=True)
    rows = S.load_product(a.tags)
    info = {(o, b, int(d["rank"])): d for (o, b), r in rows.items() for d in r["dets"] if "error" not in d}
    fmod = F.load_for_dates(sorted({F.date_of(F.orbit_time_min(o, b)) for o, b in zip(p.orbit, p.blk)}), "MODIS")
    geos, out, t0, nerr, nskip = {}, [], time.time(), 0, 0
    for c in p.to_dict("records"):
        orbit, blk, plume, rank = c["orbit"], int(c["blk"]), int(c["plume"]), int(c["rank"])
        if (orbit, blk, plume) in done or (orbit, blk) not in rows or (orbit, blk, rank) not in info:
            continue
        t1 = time.time()
        try:
            if len(geos) > 300:
                geos = {}
            g = geos.setdefault((orbit, blk), A.Geo(orbit, blk)); t_geo = time.time()
            offs = A.distinct_official(A.block_official(paths[(orbit, blk)], orbit, blk)); t_off = time.time()
            o = offs[plume]
            P = np.asarray(o["poly"], float)[:, 3:5]                                        # (sample, line) of the block, 275 m
            if P[:, 1].min() < 0 or P[:, 1].max() > A.NROW * A.BAND - 1:
                nskip += 1; continue                                                          # the polygon leaves the block along the track
            az_off = g.azimuth(o["direc"][0][3:5], o["direc"][-1][3:5]) if len(o["direc"]) >= 2 else np.nan
            ok = o["res"][:, 10] > -1000
            h_off = float(np.median(o["res"][ok, 10] - o["res"][ok, 8])) if ok.any() else np.nan
            if not np.isfinite(az_off) or not np.isfinite(h_off):
                nskip += 1; continue
            d = info[(orbit, blk, rank)]
            V = np.asarray(rows[(orbit, blk)]["polygons"][rank - 1], float)                  # the automatic polygon (rolled: source first)
            fires = C.block_fires(fmod, g, F.orbit_time_min(orbit, blk), "Terra", 60) or C.block_fires(fmod, g, F.orbit_time_min(orbit, blk), "Aqua", 180)
            with contextlib.redirect_stdout(io.StringIO()):
                _v, _o, _oi, az_ma, how, c0, c1 = A.orient(orbit, blk, P.copy(), fires, g)   # the chain's direction rule on the official polygon
            nm = f"_fourgroup/{orbit}_B{blk:03d}_P{plume:02d}"
            r = dict(orbit=orbit, blk=blk, plume=plume, rank=rank, iou=c["iou"], km2=float(c["km2_official"]), elong=elongation(P), n_off=int(ok.sum()),
                     az_off=az_off, h_off=h_off, area_auto=float(d.get("area_km2") or np.nan), how_ma=how, cov_ma=c0, cov_ma_rev=c1, n_fires=len(fires))
            t_or = time.time(); tt = dict(t_geo=round(t_geo - t1, 1), t_off=round(t_off - t_geo, 1), t_orient=round(t_or - t_off, 1))
            for grp, verts, az in (("MM", P, az_off), ("AM", V, az_off), ("MA", P, az_ma)):
                z = run(orbit, blk, verts, az, g, f"{nm}_{grp}"); tt[f"t_{grp}"] = round(time.time() - t_or, 1); t_or = time.time()
                r.update({f"{grp}_n": z["n"], f"{grp}_npts": z["npts"], f"{grp}_cov": z["cov"], f"{grp}_h": z["h"], f"{grp}_h0": z["h0"], f"{grp}_az": float(az)})
            try:                                                   # the official file itself: a point in the outermost ring can make the replica raise
                z = run_official(orbit, blk, o["file"], f"fg_{orbit}_B{blk:03d}_P{plume:02d}_OO"); tt["t_OO"] = round(time.time() - t_or, 1)
                r.update(OO_n=z["n"], OO_npts=z["npts"], OO_cov=z["cov"], OO_h=z["h"], OO_az=z["az"])
            except Exception as e:
                r.update(OO_n=0, OO_npts=0, OO_cov=np.nan, OO_h=np.nan, OO_az=np.nan, OO_error=repr(e)[:120]); tt["t_OO"] = round(time.time() - t_or, 1)
            r.update(AA_n=int(d.get("n_wwnd") or 0), AA_npts=int(d.get("n_points") or 0), AA_cov=(d["n_wwnd"] / d["n_points"]) if d.get("n_points") else np.nan, AA_h=d.get("wwnd_median"), AA_h0=d.get("nownd_median"),
                     AA_az=d.get("az_axis"), how_aa=d.get("orient"), nms=d.get("nms"), part_of=bool(d.get("part_of")), **tt)
            r["daz_M"] = fold(r["MA_az"], az_off); r["daz_A"] = fold(r["AA_az"], az_off)
            r["secs"] = round(time.time() - t1, 1)
            out.append(r)
        except Exception as e:
            nerr += 1
            if nerr <= 20:
                print("error", (orbit, blk, plume, rank), repr(e)[:200], flush=True)
        if len(out) % 20 == 0 and out:
            flush(dest, prev, out); print(f"[{len(out)}/{len(p)}] {nerr} errors, {nskip} skipped, {time.time() - t0:.0f} s, {np.median([x['secs'] for x in out[-20:]]):.1f} s per plume", flush=True)
    if out:
        flush(dest, prev, out)
    print(f"done: {len(out)} plumes written, {nerr} errors, {nskip} skipped, {time.time() - t0:.0f} s", flush=True)


def flush(path, prev, out):
    """The shard's file = the rows of its earlier (interrupted) run + everything of this run."""
    df = pd.DataFrame(out)
    if prev is not None and len(prev):
        df = pd.concat([prev, df], ignore_index=True)
    tmp = Path(str(path) + ".tmp"); df.to_csv(tmp, index=False); tmp.replace(path)


def report(df, gate, base):
    def st(v):
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        if not len(v):
            return "n 0"
        return f"n {len(v):5d}: bias {np.median(v):+5.0f} MAD {np.median(np.abs(v - np.median(v))):4.0f} m, within 250 m {100 * (np.abs(v) <= 250).mean():3.0f}%, within 100 m {100 * (np.abs(v) <= 100).mean():3.0f}%"
    L = [f"== extent x direction ({' / '.join(GROUPS)}; OO = replica on the official file, MM = official polygon + chain sampling): {len(df)} official plumes inside one block with a matched automatic detection (one per plume; {df.orbit.nunique()} orbits)",
         f"   median IoU of the automatic polygon {df.iou.median():.2f} | elongation of the official polygon: median {df.elong.median():.2f}"]
    if "t_geo" in df:
        L.append("   seconds per plume (medians): " + " | ".join(f"{k[2:]} {df[k].median():.2f}" for k in ("t_geo", "t_off", "t_orient", "t_OO", "t_MM", "t_AM", "t_MA") if k in df) + f" | all {df.secs.median():.1f}")
    L.append("   coverage per group (points with a wind-corrected height / points sampled; share of plumes passing the gate of >= %d points)" % gate)
    for g in GROUPS:
        L.append(f"      {g}: median coverage {100 * df[f'{g}_cov'].median():3.0f}% | pass the gate {100 * (df[f'{g}_n'] >= gate).mean():3.0f}% | points per plume, median {df[f'{g}_npts'].median():.0f}, with a height {df[f'{g}_n'].median():.0f}")
    allg = np.ones(len(df), bool)
    for g in GROUPS:
        allg &= (df[f"{g}_n"] >= gate).to_numpy()
    L.append(f"   plumes passing the gate in all {len(GROUPS)} groups: {int(allg.sum())} ({100 * allg.mean():.0f}%)")
    L.append("   height against the official value, every group on the plumes where it passes the gate:")
    for g in GROUPS:
        L.append(f"      {g}: {st(df[f'{g}_h'][df[f'{g}_n'] >= gate] - df.h_off[df[f'{g}_n'] >= gate])}")
    L.append("   the same on the common set (all four pass):")
    q = df[allg]
    for g in GROUPS:
        L.append(f"      {g}: {st(q[f'{g}_h'] - q.h_off)}")
    L.append("   paired differences on the common set (positive = the first group higher):")
    for name, x, y in (("replica on the official file  (OO - official)", "OO", "off"), ("replica, chain sampling       (MM - official)", "MM", "off"), ("point sampling only          (MM - OO)", "MM", "OO"),
                       ("extent automatic             (AM - MM)", "AM", "MM"), ("direction automatic           (MA - MM)", "MA", "MM"), ("both automatic               (AA - MM)", "AA", "MM"),
                       ("direction on the automatic polygon (AA - AM)", "AA", "AM")):
        v = (q[f"{x}_h"] - q.h_off) if y == "off" else (q[f"{x}_h"] - q[f"{y}_h"])
        L.append(f"      {name:48s} {st(v)}")
    add = (q.AM_h - q.MM_h) + (q.MA_h - q.MM_h); both = q.AA_h - q.MM_h
    L.append(f"      additivity check: (AM - MM) + (MA - MM) against (AA - MM): median of the remainder (AA - AM) - (MA - MM) {np.median((q.AA_h - q.AM_h) - (q.MA_h - q.MM_h)):+.0f} m,"
             f" MAD {np.median(np.abs((q.AA_h - q.AM_h) - (q.MA_h - q.MM_h) - np.median((q.AA_h - q.AM_h) - (q.MA_h - q.MM_h)))):.0f} m")
    def table(title, masks):
        L.append(f"   {title}")
        L.append(f"      {'':34s} {'n':>5s} | {'MM - official':^28s} | {'AM - MM':^20s} | {'MA - MM':^20s} | {'AA - MM':^20s} | {'AA - official':^20s}")
        for name, m in masks:
            z = q[m.loc[q.index]]
            if not len(z):
                continue
            def s2(v, w=20):
                v = np.asarray(v, float); v = v[np.isfinite(v)]
                return f"{np.median(v):+5.0f} / {np.median(np.abs(v - np.median(v))):3.0f}" if len(v) else "   -  /   -"
            def s3(v):
                v = np.asarray(v, float); v = v[np.isfinite(v)]
                return f"{np.median(v):+5.0f} / {np.median(np.abs(v - np.median(v))):3.0f} m, {100 * (np.abs(v) <= 250).mean():3.0f}%" if len(v) else "-"
            L.append(f"      {name:34s} {len(z):5d} | {s3(z.MM_h - z.h_off):^28s} | {s2(z.AM_h - z.MM_h):^20s} | {s2(z.MA_h - z.MM_h):^20s} | {s2(z.AA_h - z.MM_h):^20s} | {s3(z.AA_h - z.h_off)}")
    e = q.daz_A
    table("by the error of the product's direction against the official line:", [(f"within {lo}-{hi} deg", (e > lo) & (e <= hi)) for lo, hi in ((-1, 5), (5, 15), (15, 30), (30, 180))])
    iou = q.iou
    table("by IoU of the automatic polygon:", [(f"IoU {lo:.1f}-{hi:.1f}", (iou > lo) & (iou <= hi)) for lo, hi in ((0.3, 0.5), (0.5, 0.7), (0.7, 1.01))])
    el = q.elong
    table("by elongation of the official polygon:", [(f"axis ratio {lo}-{hi}", (el > lo) & (el <= hi)) for lo, hi in ((0, 2), (2, 3), (3, 100))])
    km = q.km2
    table("by official area (km2):", [(f"{lo}-{hi} km2", (km > lo) & (km <= hi)) for lo, hi in ((0, 100), (100, 500), (500, 1e9))])
    L.append(f"   directions: automatic on the official polygon (MA) within 5/15/30 deg of the official line: {100 * (q.daz_M <= 5).mean():.0f}/{100 * (q.daz_M <= 15).mean():.0f}/{100 * (q.daz_M <= 30).mean():.0f}%"
             f" | product's (AA): {100 * (q.daz_A <= 5).mean():.0f}/{100 * (q.daz_A <= 15).mean():.0f}/{100 * (q.daz_A <= 30).mean():.0f}%"
             f" | both within 15 deg {100 * ((q.daz_M <= 15) & (q.daz_A <= 15)).mean():.0f}%, only MA {100 * ((q.daz_M <= 15) & (q.daz_A > 15)).mean():.0f}%, only AA {100 * ((q.daz_M > 15) & (q.daz_A <= 15)).mean():.0f}%")
    L.append("   how the automatic direction was found (MA): " + " | ".join(f"{k}: n {v}, MA - MM " + st(q.MA_h[q.how_ma == k] - q.MM_h[q.how_ma == k]) for k, v in q.how_ma.value_counts().items()))
    L.append("   and how the product found its own (AA): " + " | ".join(f"{k}: n {v}, AA - MM " + st(q.AA_h[q.how_aa == k] - q.MM_h[q.how_aa == k]) for k, v in q.how_aa.fillna("none").value_counts().items()))
    text = "\n".join(L); print(text, flush=True); base.with_suffix(".txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
