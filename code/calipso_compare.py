#!/usr/bin/env python3
"""Three-way comparison where CALIPSO crossed a digitised MISR smoke plume:
official MINX heights against the automatic chain against the CALIOP aerosol layers.

The crossings come from the search of 2026-11-28 (review_20261128/calipso_candidates_50km.csv): a CALIPSO profile
within 50 km of a vertex of an official plume and within +-20 min of the MISR overpass (the A-train passes 16-20
min after Terra; the two near-polar orbits cross only at high latitudes).  Every official point and every
automatic point within --max-dist km of the CALIPSO ground track, over +-window profiles, is compared with the
aerosol layers of the nearest profile.

CALIOP side: the local 5 km aerosol profile product, release 4.51.  Its 399 range bins are stored top-down:
0-53 at 180 m (30.1 -> 20.2 km), 54-398 at 60 m (20.2 -> -0.5 km) [checked against the surface: the "surface"
bins sit at the reported surface elevation].  The product has no layer table; layers are the runs of aerosol bins
(feature type 3 tropospheric / 4 stratospheric) in Atmospheric_Volume_Description.  For every point the DOMINANT
layer of the nearest profile is used (largest extinction x thickness, a CALIOP-only rule), and separately the
layer nearest to the MISR height (which favours agreement; it is reported for comparison only).

What the sample is worth: about 20 profiles, one curtain 90 m wide, smoke advected for ~17 min between the two
overpasses (about 10 km in a 10 m/s wind).  It shows whether the MINX heights and the automatic heights sit in
the layer the lidar saw; it is not an accuracy estimate of either.

usage: python calipso_compare.py [--tags v2,nb,v2c] [--max-dist 5] [--window 6] [--fig calipso_compare.png]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyhdf.SD import SD, SDC

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402
import autochain as A  # noqa: E402
import compare_plume_files as C  # noqa: E402
from product_validate_strip import load_product  # noqa: E402

CAL = PATHS.CALIPSO
CAND = PATHS.PROJECT / "results/review_20261128/calipso_candidates_50km.csv"
SUB = {0: "undetermined", 1: "clean marine", 2: "dust", 3: "polluted continental/smoke", 4: "clean continental", 5: "polluted dust", 6: "elevated smoke", 7: "dusty marine"}
KEY = ["granule", "profile"]

I = np.arange(399)
TH = np.where(I < 54, 0.18, 0.06)                                   # bin thickness, km
ZT = np.where(I < 54, 30.1 - 0.18 * I, 20.2 - 0.06 * (I - 54))      # top of the bin, km above sea level
ZC = ZT - TH / 2                                                   # bin centre


def runs(mask):
    """[(start, stop)] of the True runs."""
    d = np.diff(np.concatenate([[0], np.asarray(mask, int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def layers(avd, ext):
    """Layers of one profile from its volume description: top, base and centroid altitude (km) and what is in them."""
    t, sub = avd & 7, (avd >> 9) & 7
    out = []
    for typ, kind in ((3, "aer"), (4, "strat"), (2, "cloud")):
        for s0, s1 in runs(t == typ):
            e = ext[s0:s1]; ok = (e > -1000) & (e < 50)              # the fill value is -9999
            z, w = ZC[s0:s1], np.where(ok, e, 0.0)
            ss = sub[s0:s1][sub[s0:s1] > 0]
            top, base = float(ZT[s0]), float(ZT[s1 - 1] - TH[s1 - 1])
            out.append(dict(kind=kind, top=top, base=base, cen=float((w * z).sum() / w.sum()) if w.sum() > 0 else float(z.mean()), thick=top - base,
                            load=float(w.sum() * TH[s0]), emax=float(e[ok].max()) if ok.any() else 0.0, sub=int(np.bincount(ss).argmax()) if len(ss) else 0))
    sf = np.where(t == 5)[0]
    out.append(dict(kind="surface", top=float(ZT[sf[0]]) if len(sf) else np.nan, base=np.nan, cen=np.nan, thick=np.nan, load=0.0, emax=0.0, sub=0))
    return out


def read(gran, i, w):
    """Profiles i-w .. i+w of a granule (w > 0: a window; w = 0: the candidate profile alone)."""
    m = re.search(r"\.(\d{4})-\d\d-\d\dT", gran)
    sd = SD(str(CAL / m.group(1) / "Apr" / gran), SDC.READ)
    a, b = max(i - w, 0), i + w + 1
    g = lambda n: np.array(sd.select(n)[a:b])
    d = dict(lat=g("Latitude")[:, 1], lon=g("Longitude")[:, 1], utc=g("Profile_UTC_Time")[:, 1], avd=g("Atmospheric_Volume_Description")[:, :, 0], ext=g("Extinction_Coefficient_532"),
             surf=g("Surface_Elevation_Statistics")[:, 2], trop=g("Tropopause_Height")[:, 0], first=a)
    sd.end()
    d["lay"] = [layers(v, e) for v, e in zip(d["avd"], d["ext"])]
    d["lat0"] = float(d["lat"][i - a])                                  # one reference latitude for the track and its points
    d["x"], d["y"] = xy(wrap(d["lon"]), d["lat"], d["lat0"])
    d["s"] = np.concatenate([[0], np.cumsum(np.hypot(np.diff(d["x"]), np.diff(d["y"])))])            # km along the track from the first profile read
    return d


def wrap(lon, ref=None):
    """Longitudes on a continuous range (a track that crosses the date line would otherwise jump by 360 degrees)."""
    lon = np.asarray(lon, float); ref = lon[0] if ref is None else ref
    return (lon - ref + 180) % 360 - 180 + ref


def xy(lon, lat, lat0):
    return (np.asarray(lon, float) - 0.0) * 111.32 * np.cos(np.radians(lat0)), np.asarray(lat, float) * 111.32


def to_track(lon, lat, d):
    """Distance to the track (km), position along it (km from the first profile read) and fractional profile index."""
    px, py = xy(wrap(lon, d["lon"][0]), lat, d["lat0"])
    x, y, seg = d["x"], d["y"], np.hypot(np.diff(d["x"]), np.diff(d["y"]))
    best = np.full(len(px), np.inf); pos = np.zeros(len(px)); idx = np.zeros(len(px))
    for k in range(len(x) - 1):                                      # a few hundred points x a dozen segments
        u = np.clip(((px - x[k]) * (x[k + 1] - x[k]) + (py - y[k]) * (y[k + 1] - y[k])) / seg[k] ** 2, 0, 1)
        dist = np.hypot(px - (x[k] + u * (x[k + 1] - x[k])), py - (y[k] + u * (y[k + 1] - y[k])))
        upd = dist < best
        new_pos, new_idx = d["s"][k] + u * seg[k], k + u
        best[upd], pos[upd], idx[upd] = dist[upd], new_pos[upd], new_idx[upd]
    return pos, best, idx


def misr_points(files):
    """Points with a wind-corrected height (m above sea level): official result tables (W/Wnd column) and the chain's
    per-point tables (height above ground + terrain).  The chain's MINX-format file is an input file with empty results;
    its heights are in the *_points.csv next to it."""
    out = []
    for src, name in files:
        if src == "official":
            _h, _poly, _dir, res = C.parse(name)
            out += [(src, Path(name).name, int(r[0]), r[1], r[2], r[8], r[9], r[10]) for r in res if C.valid(r[10])]
        else:
            q = pd.read_csv(str(name).replace("-SPNB01.txt", "_points.csv")).dropna(subset=["h_wwnd_agl_m"])
            out += [(src, Path(name).name, int(r.pt), r.lon, r.lat, r.terr_m, r.terr_m + r.h_nownd_agl_m, r.terr_m + r.h_wwnd_agl_m)
                    for r in q.assign(pt=np.arange(len(q)) + 1).itertuples()]
    m = pd.DataFrame(out, columns=["src", "file", "pt", "lon", "lat", "terr", "nownd", "wwnd"])
    return m.drop_duplicates(["src", "lon", "lat"]) if len(m) else m        # overlapping automatic detections share ground points


def pick(ls, h, rule):
    """The aerosol layer a MISR height is compared with: the dominant one, or the nearest one in altitude."""
    a = [l for l in ls if l["kind"] in ("aer", "strat")]
    if not a:
        return None
    return max(a, key=lambda l: l["load"]) if rule == "dominant" else min(a, key=lambda l: abs(l["cen"] - h))


def any_feature(ls, h):
    """The nearest feature of any kind (aerosol or cloud: dense smoke is often classified as cloud) and whether h is inside it."""
    f = [l for l in ls if l["kind"] in ("aer", "strat", "cloud")]
    if not f:
        return None, np.nan
    n = min(f, key=lambda l: abs(l["cen"] - h))
    return n, bool(n["base"] - 0.05 <= h <= n["top"] + 0.05)


def events(c, window):
    """Candidates of one granule whose profile windows overlap look at the same piece of track: one event for them."""
    ev = np.zeros(len(c), int); k = 0
    for _g, idx in c.groupby("granule").groups.items():
        last = None
        for i in idx:                                                 # sorted by profile
            if last is None or c.profile[i] - last > 2 * window:
                k += 1
            ev[i] = k; last = c.profile[i]
    return ev


def stats(q, tol):
    """(n, median W, % inside the CALIOP layer, median W - top, median W - centroid) of points that have a layer."""
    if not len(q):
        return "no point"
    h = q.wwnd.to_numpy(); has = q.cal_top.notna().to_numpy()
    if not has.any():
        return f"n {len(q):4d}: no aerosol layer where they cross the track"
    t, ce, ba = (1000 * q[k].to_numpy() for k in ("cal_top", "cal_cen", "cal_base"))
    inside = (h >= ba - 1000 * tol) & (h <= t + 1000 * tol)
    return (f"n {len(q):4d} ({100 * has.mean():3.0f}% where the lidar saw a layer): median W {np.median(h[has]) / 1000:5.2f} km | inside the layer {100 * inside[has].mean():3.0f}%"
            f" | W - top {np.median(h[has] - t[has]):+5.0f} m | W - centroid {np.median(h[has] - ce[has]):+5.0f} m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="v2,nb,v2c"); ap.add_argument("--max-dist", type=float, default=20.0, help="km from the CALIPSO ground track (largest class reported)")
    ap.add_argument("--window", type=int, default=6, help="profiles (5 km) either side of a candidate profile")
    ap.add_argument("--tol", type=float, default=0.05, help="km: a height within the layer +- tol counts as inside")
    ap.add_argument("--out", default=str(A.OUT / "calipso_compare.csv")); ap.add_argument("--fig", default=None, help="panel figure (png)")
    ap.add_argument("--events", default=None, help="crossings found by calipso_collocations.py (its events csv) instead of the 2026-11-28 candidate table;"
                                                    " their blocks may be undigitised, so 'official' may be empty")
    a = ap.parse_args()
    classes = [x for x in (5.0, 10.0, 20.0) if x <= a.max_dist] + ([] if a.max_dist in (5.0, 10.0, 20.0) else [a.max_dist])

    if a.events:
        e = pd.read_csv(a.events, dtype={"orbit": str}); e["orbit"] = e.orbit.str.zfill(6)
        cand = pd.DataFrame(dict(granule=e.granule, profile=e.profile.astype(int), official_file="Plumes_O" + e.orbit + "-B" + e.blk.astype(int).map("{:03d}".format) + "-X.txt",
                                 cal_minus_misr_min=e.gap_min, nearest_km_in_20min=e.cross_km.abs(), profile_lon=e.lon, profile_lat=e.lat, where=e.where, load=e.load))
    else:
        cand = pd.read_csv(CAND, dtype=str).rename(columns={"calipso_granule": "granule", "profile_index_0based": "profile"})
    for k in ("vertex_number_1based",):
        if k in cand:
            cand[k] = cand[k].astype(int)
    for k in ("profile", "nearest_km_in_20min", "cal_minus_misr_min", "profile_lon", "profile_lat"):
        cand[k] = cand[k].astype(float)
    cand["profile"] = cand.profile.astype(int)
    cand = cand.drop_duplicates(KEY).sort_values(KEY).reset_index(drop=True)
    cand["event"] = np.arange(len(cand))
    lib = json.load(open(A.OUT / "library_index.json"))
    rows = load_product(a.tags)
    tracks, pts, per = {}, [], []
    for e, c in zip(cand.event, cand.to_dict("records")):
        members = cand[cand.event == e]
        orbit, blk = (int(v) for v in re.search(r"Plumes_O(\d+)-B(\d+)", c["official_file"]).groups())
        w = a.window
        d = read(c["granule"], c["profile"], w)
        tracks[e] = (d, c["profile"] - d["first"])
        files = [("official", p) for _m, _o, ob, _b, _k, p in lib if int(ob) == orbit]
        files += [("automatic", x["file"]) for (o, _b), r in rows.items() if o == f"{orbit:06d}" for x in r["dets"] if "error" not in x and x.get("file")]
        m = misr_points(sorted(set(files)))
        per.append(dict(event=e, orbit=orbit, blk=blk, plumes="/".join(members.sort_values("profile").official_file.str[14:-4]), granule=c["granule"],

                        profiles=f"{members.profile.min()}" if len(members) == 1 else f"{members.profile.min()}-{members.profile.max()}",
                        tw = {int(x) for x in members.profile},
                        dt_min=float(members.cal_minus_misr_min.mean()), vertex_dist_km=float(members.nearest_km_in_20min.min()), surface=d["surf"][c["profile"] - d["first"]],
                        tropopause=d["trop"][c["profile"] - d["first"]]))
        if not len(m):
            continue
        pos, dist, idx = to_track(m.lon, m.lat, d); s0 = d["s"][c["profile"] - d["first"]]
        ok = np.where((dist <= a.max_dist) & (idx >= 0) & (idx <= len(d["lat"]) - 1))[0]
        for i in ok:
            j = int(round(idx[i])); r = m.iloc[i]
            for rule in ("dominant", "nearest"):
                L = pick(d["lay"][j], r.wwnd / 1000, rule)
                pts.append(dict(event=e, granule=c["granule"], profile=int(c["profile"]), rule=rule, src=r.src, det_file=r.file, pt=int(r.pt),
                                lon=r.lon, lat=r.lat, dist=dist[i], along=pos[i] - s0, j=j, wwnd=r.wwnd, nownd=r.nownd, terr=r.terr,
                                cal_top=L["top"] if L else np.nan, cal_base=L["base"] if L else np.nan, cal_cen=L["cen"] if L else np.nan,
                                cal_sub=SUB[L["sub"]] if L else "none", cal_emax=L["emax"] if L else np.nan,
                                cloud_above=bool(L and any(l["kind"] == "cloud" and l["base"] >= L["top"] for l in d["lay"][j]))))
                F, inside = any_feature(d["lay"][j], r.wwnd / 1000)
                pts[-1]["in_any"] = inside; pts[-1]["near_kind"] = F["kind"] if F else "none"      # the same for both rules
    P, R = pd.DataFrame(pts), pd.DataFrame(per)
    if len(P):
        P["in_any"] = P.groupby(["event", "src", "det_file", "pt"]).in_any.transform("first"); P["near_kind"] = P.groupby(["event", "src", "det_file", "pt"]).near_kind.transform("first")
    P.to_csv(a.out, index=False); R.to_csv(str(a.out).replace(".csv", "_cases.csv"), index=False)

    D = P[P.rule == "dominant"]
    L = [f"== CALIPSO crossings: {len(cand)} profiles in {R.granule.nunique()} overpasses | product {a.tags}" + (f" | events file {Path(a.events).name}" if a.events else " | candidate table of 2026-11-28"),
         "   per event: CALIOP aerosol layers at the candidate profile(s); then the MISR points by distance from the track"]
    for r in R.to_dict("records"):
        d, _w = tracks[r["event"]]
        lay = "; ".join(f"{l['kind']} {l['top']:.2f}-{l['base']:.2f} km {SUB[l['sub']]} (max ext {l['emax']:.2f})" for p in cand[cand.event == r["event"]].profile
                        for l in d["lay"][p - d["first"]] if l["kind"] in ("aer", "strat") and l["sub"] != 0) or "none"
        L.append(f"E{r['event']:02d} {r['orbit']:06d} B{r['blk']:03d} profile {r['profiles']:>4s}  dt {r['dt_min']:+5.1f} min, off-track {r['vertex_dist_km']:4.1f} km | surface {r['surface']:.2f} km | {lay}")
        for src in ("official", "automatic"):
            for cl in classes:
                q = D[(D.event == r["event"]) & (D.src == src) & (D.dist <= cl)].drop_duplicates(["src", "det_file", "pt"])
                L.append(f"      {src:9s} within {cl:4.0f} km: " + (stats(q, a.tol) + f" | inside any lidar feature {100 * q.in_any.mean():3.0f}%" if len(q) and q.cal_top.notna().any() else stats(q, a.tol)))
    U = P.drop_duplicates(["rule", "src", "det_file", "pt"]) if len(P) else P        # a point counted once, wherever two windows overlap
    L.append(f"-- summary: one median per crossing and distance class; unique points ({len(U)} rows for both rules); 'inside' = within the layer of the rule (dominant: largest extinction x thickness; nearest: closest to the MISR height) +- {a.tol:.2f} km")
    for rule in ("dominant", "nearest"):
        for src in ("official", "automatic"):
            for lo, hi in zip([0] + classes, classes):
                q = U[(U.rule == rule) & (U.src == src) & (U.dist > lo) & (U.dist <= hi) & U.cal_top.notna()]
                if not len(q):
                    continue
                g = q.groupby("event").agg(h=("wwnd", "median"), top=("cal_top", "median"), cen=("cal_cen", "median"), base=("cal_base", "median"), n=("wwnd", "size"), inside=("wwnd", "size"))
                dtop = g.h - 1000 * g.top; dcen = g.h - 1000 * g.cen
                x = (q.wwnd >= 1000 * (q.cal_base - a.tol)) & (q.wwnd <= 1000 * (q.cal_top + a.tol))      # the points of this class that lie inside the layer
                ins = x.groupby(q.event).mean()                                                          # per crossing; its mean weights every crossing equally
                anyq = U[(U.rule == rule) & (U.src == src) & (U.dist > lo) & (U.dist <= hi) & U.in_any.notna()]
                L.append(f"   {rule:8s} {src:9s} {lo:4.0f}-{hi:2.0f} km: {len(g):2d} crossings, {int(g.n.sum()):4d} points | inside the lidar's aerosol layer: {100 * x.mean():3.0f}% of the points, {100 * ins.mean():3.0f}% as the mean over crossings"
                         f" | inside any lidar feature, cloud included: {100 * anyq.in_any.mean():3.0f}% of the {len(anyq)} points with a feature ({100 * anyq.near_kind.eq('cloud').mean():.0f}% nearest to a cloud layer)"
                         f" | W - top {dtop.median():+5.0f} m (MAD {np.median(np.abs(dtop - dtop.median())):3.0f}) | W - centroid {dcen.median():+5.0f} m")
    both = U[U.rule == "dominant"].groupby(["event", "src"]).wwnd.median().unstack("src").dropna()
    if len(both) and {"official", "automatic"} <= set(both.columns):      # tables with one source only (blocks without digitised plumes)
        dd = both.official - both.automatic
        L.append(f"   official against automatic on the same crossings, points within {a.max_dist:g} km ({len(both)}): median (official - automatic) {dd.median():+.0f} m, MAD {np.median(np.abs(dd - dd.median())):.0f} m;"
                 f" | {', '.join(f'E{int(e):02d} {v / 1000:+.2f} km' for e, v in dd.items())}")
    q = D[D.cal_top.notna()].drop_duplicates(["src", "det_file", "pt"])
    L.append(f"   {len(q)} points with a lidar layer at the nearest profile (all distances, dominant rule): layer classified as smoke (polluted continental/smoke or elevated smoke) in {100 * q.cal_sub.isin(['polluted continental/smoke', 'elevated smoke']).mean():.0f}%,"
             f" polluted dust {100 * q.cal_sub.eq('polluted dust').mean():.0f}%, dust {100 * q.cal_sub.eq('dust').mean():.0f}% | a cloud layer above it at {100 * q.cloud_above.mean():.0f}% of the points")
    text = "\n".join(L); print(text, flush=True)
    Path(a.out).with_suffix(".txt").write_text(text + "\n")
    if a.fig:
        figure(R, P, tracks, cand, max_dist=a.max_dist, path=a.fig)


def figure(R, P, tracks, cand, max_dist, path):
    """One panel per event: the CALIOP curtain (aerosol bins shaded by extinction, cloud bins blue, surface line) and the MISR points near the track."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle
    cmap = LinearSegmentedColormap.from_list("smoke", ["#f6dcc0", "#e2843f", "#93301a", "#3a1208"]); vm = Normalize(-3.3, -0.3)
    keep = R[[("official" in P[(P.event == e)].src.values) or ("automatic" in P[(P.event == e)].src.values) for e in R.event]]      # panels: events with a point
    n = len(keep); ncol = 3; nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.9 * nrow), squeeze=False)
    for ax, r in zip(axes.flat, keep.to_dict("records")):
        d, w = tracks[r["event"]]
        x = d["s"] - d["s"][w]
        q = P[(P.event == r["event"]) & (P.rule == "dominant") & (P.dist <= max_dist)]
        zmax = max([l["top"] for ls in d["lay"] for l in ls if l["kind"] in ("aer", "strat")] + list(q.wwnd / 1000) + [2.0]) + 0.6
        for k in range(len(x)):
            t, e = d["avd"][k] & 7, d["ext"][k]
            for s0, s1 in runs((t == 3) | (t == 4)):
                ee = e[s0:s1]; ee = ee[(ee > -1000) & (ee < 50)]
                ax.add_patch(Rectangle((x[k] - 2.5, ZT[s1 - 1] - TH[s1 - 1]), 5.0, ZT[s0] - (ZT[s1 - 1] - TH[s1 - 1]), facecolor=cmap(vm(np.log10(ee.max() if len(ee) else 1e-3))), edgecolor="none"))
            for s0, s1 in runs(t == 2):
                ax.add_patch(Rectangle((x[k] - 2.5, ZT[s1 - 1] - TH[s1 - 1]), 5.0, ZT[s0] - (ZT[s1 - 1] - TH[s1 - 1]), facecolor="#8ec4e8", alpha=0.45, edgecolor="none"))
            for s0, _s1 in runs(t == 5)[:1]:
                ax.plot([x[k] - 2.5, x[k] + 2.5], [ZT[s0]] * 2, color="#4d3a1e", lw=1.3)
        for src, col, mk, sz in (("official", "#1455c8", "o", 14), ("automatic", "#d62728", "x", 26)):
            for cl, alpha in ((5.0, 1.0), (max_dist, 0.35)):
                if cl > max_dist:
                    continue
                qq = q[(q.src == src) & (q.dist <= cl) & (q.dist > (5.0 if cl > 5.0 else -1))]
                ax.scatter(qq.along, qq.wwnd / 1000, s=sz, marker=mk, color=col, alpha=alpha, label=src if cl == 5.0 else None, lw=1.3, zorder=5)
        ax.axvline(0, color="0.55", lw=0.6, ls=":")
        ax.set_xlim(x[0] - 3, x[-1] + 3); ax.set_ylim(0, zmax)
        ax.set_title(f"E{r['event']:02d}  {r['plumes']}   CALIPSO {r['dt_min']:.0f} min after MISR", fontsize=8.5)
        ax.tick_params(labelsize=7); ax.set_ylabel("altitude above sea level, km", fontsize=8); ax.set_xlabel("km along the CALIPSO track", fontsize=8)
    for ax in list(axes.flat)[:1]:
        ax.legend(fontsize=7, loc="upper left")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    sm = plt.cm.ScalarMappable(norm=vm, cmap=cmap); sm.set_array([])
    cb = fig.colorbar(sm, ax=axes, fraction=0.012, pad=0.01); cb.set_label("log10 of the largest extinction of the bin, 1/km", fontsize=8)
    fig.suptitle(f"CALIOP aerosol bins along the track (shaded), cloud (blue), surface (brown); MISR points: full marks within 5 km of the track, faint marks within {max_dist:g} km. "
                 "official MINX (blue circles), automatic chain (red crosses)", fontsize=9.5)
    fig.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
