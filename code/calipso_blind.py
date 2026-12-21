#!/usr/bin/env python3
"""Blind test of the chain on blocks chosen by a lidar: every CALIPSO profile that crosses a block the chain ran,
classified by what CALIOP saw there, against what the chain found at the same spot.  No digitised plume takes part:
the blocks come from calipso_collocations.py (smoke runs of the lidar in blocks that were never digitised), so neither
the detector's training nor the scoring has seen the reference.

Step 1  --blocks FILE   the blocks of the chosen classes ("orbit blk" per line) for auto_rcnn.py --product --blocks
Step 2  --tag TAG       score the blocks that have a product row (--official: with the digitised plumes of the same blocks as the yardstick):

  per profile (5 km along the lidar track, inside the block and the MISR swath) the lidar class
        smoke          a layer CALIOP classified as smoke (polluted continental/smoke or elevated smoke), optical-depth
                       proxy >= --min-load
        other aerosol  an aerosol layer of another subtype, proxy >= --min-load, no such smoke layer
        thin aerosol   aerosol with proxy < --min-load, of any subtype (thin smoke included)
        cloud only     no aerosol with proxy >= 0.01, a cloud
        clear          no aerosol at all (proxy < 0.01), no cloud, the surface seen
        blind          no surface return and no aerosol: opaque cloud above, nothing known below
  and the chain's: inside a detection (stored score > --min-score, 0.5 by default; 0 = every detection of the product rows) or not;
  which detection, whether it passes the gate.
  Per automatic point with a wind-corrected height within --max-dist of the track: the lidar class of the nearest
  profile and, over smoke, whether the point lies in the dominant aerosol layer and how far below its top.

The two satellites pass 10-20 minutes apart and CALIOP classifies much smoke as polluted dust (those profiles fall
under 'other aerosol'), so 'clear' profiles inside a detection are not all false alarms and 'other aerosol' is smoke
part of the time: both are reported, not folded into one number.

usage: python calipso_blind.py --events results_auto/calipso_events_2017.csv --where "library orbit,neighbour" --blocks cal_blocks.txt
       python auto_rcnn.py --product --blocks cal_blocks.txt --tag cal --tau 0.5 --gate 3
       python calipso_blind.py --events results_auto/calipso_events_2017.csv --tag cal
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402
import autochain as A  # noqa: E402
import autochain as AC  # noqa: E402  (kept under this name: A is re-bound to the results directory below)
import calipso_compare as K  # noqa: E402
import compare_plume_files as C  # noqa: E402
import calipso_orbits as O  # noqa: E402
import firepoints as F  # noqa: E402
import terra_blocks as T  # noqa: E402
from audit_gallery import polygon  # noqa: E402
from product_validate_strip import load_product  # noqa: E402

A = PATHS.OUT
CLASSES = ("smoke", "other aerosol", "thin aerosol", "cloud only", "clear", "blind")


def lidar_class(lay, min_load):
    """(class, the lidar reached the surface, smoke proxy, strongest smoke layer or None, subtype of the strongest aerosol with
    proxy >= min_load, 0 if none) of one profile.  CALIOP labels much smoke of fire regions 'polluted dust' (subtype 5)."""
    aer = [l for l in lay if l["kind"] in ("aer", "strat") and l["load"] >= 0.01]
    smoke = [l for l in aer if l["sub"] in (3, 6)]
    ground = any(l["kind"] == "surface" and np.isfinite(l["top"]) for l in lay)
    best = max(smoke, key=lambda l: l["load"]) if smoke else None
    sload = best["load"] if best else 0.0
    abest = max(aer, key=lambda l: l["load"]) if aer else None
    aload, asub = (abest["load"], abest["sub"]) if abest else (0.0, 0)
    if sload >= min_load:
        return "smoke", ground, sload, best, asub                                 # smoke with proxy >= min_load, whatever else is there
    if aload >= min_load:
        return "other aerosol", ground, sload, best, asub                         # an aerosol of another subtype, proxy >= min_load
    if aer:
        return "thin aerosol", ground, sload, best, asub                          # aerosol below min_load (thin smoke lands here too)
    if any(l["kind"] == "cloud" for l in lay):
        return "cloud only", ground, sload, best, 0
    return ("clear" if ground else "blind"), ground, sload, best, 0               # clear: nothing at all and the surface seen; blind: opaque cloud above


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default=str(A / "calipso_events.csv")); ap.add_argument("--where", default="library orbit", help="classes of the event table to take")
    ap.add_argument("--min-load", type=float, default=0.3); ap.add_argument("--min-score", type=float, default=0.5, help="a profile counts as covered inside a detection with a stored score above this (0: every detection of the product rows, i.e. the operating point the product was made with)"); ap.add_argument("--max-dist", type=float, default=5.0)
    ap.add_argument("--blocks", default=None, help="step 1: write the block list here and stop"); ap.add_argument("--tag", default="cal"); ap.add_argument("--out", default=None)
    ap.add_argument("--buffer-px", type=float, default=0.0, help="count a profile as covered within this many pixels (275 m) of a polygon: a profile's place in the block is good to a few km")
    ap.add_argument("--official", action="store_true", help="also the digitised plumes of these blocks (where there are any): their polygons along the track and their points")
    a = ap.parse_args()
    ev = pd.read_csv(a.events)
    ev = ev[ev["where"].isin(a.where.split(","))]
    pairs = sorted(set(zip(ev.granule, ev.orbit, ev.blk)))
    if a.blocks:
        blocks = sorted({(f"{o:06d}", b) for _g, o, b in pairs})
        Path(a.blocks).write_text("".join(f"{o} {b}\n" for o, b in blocks))
        print(f"{len(ev)} events of class {a.where} in {len(pairs)} (granule, block) pairs -> {len(blocks)} blocks -> {a.blocks} | {ev['sub'].value_counts().to_dict()}")
        return
    rows = load_product(a.tag)
    lib = {}
    if a.official:                                                        # the digitised plumes of the same blocks: the yardstick the chain is measured against elsewhere
        want = {(f"{o:06d}", int(b_)) for _g, o, b_ in pairs}
        for x in json.load(open(A / "library_index.json")):
            if (x[2], int(x[3])) in want:
                lib.setdefault((x[2], int(x[3])), []).append(x[5])
    off_polys = {}

    def official(key):
        """[(file, contour (samp, line) in this block's frame)] of the digitised plumes of a block."""
        if key not in off_polys:
            out = []
            for f in lib.get(key, []):
                _h, poly, _d, _r = C.parse(f)
                if poly is not None and len(poly) >= 3:
                    # a vertex filed under another block: its line and sample (with the cross-track stagger) in this block's frame.
                    # (autochain under its own name: the module-level A of this file is the results directory -- the edit of 12-03
                    # morning wrote A.block_local here and broke every run with --official until 12-03 evening)
                    q = AC.block_local(poly, key[1], key[0])
                    out.append((Path(f).name, np.ascontiguousarray(q[:, 3:5], dtype=np.float32)))
            off_polys[key] = out
        return off_polys[key]

    def inside(contours, samp, line, buf=0.0):
        """Name of the first contour holding the point; with buf > 0 the contour counts as dilated by buf pixels."""
        hit = [nm for nm, c in contours if cv2.pointPolygonTest(c, (float(samp), float(line)), True) >= -buf]
        return hit[0] if hit else ""

    out = a.out or str(A / f"calipso_blind_{a.tag}.csv")
    prof, pts = [], []
    gran, d = None, None
    for g, orbit, blk in pairs:
        key = (f"{orbit:06d}", int(blk))
        if key not in rows:
            continue
        if g != gran:
            gran, d = g, O.read_all(g)
        r = rows[key]
        dets = []
        for x in r["dets"]:
            if "error" not in x and x.get("s2", 0) > a.min_score:
                try:
                    v = polygon(rows, key[0], blk, int(x["rank"]))
                except Exception:
                    continue
                if len(v) >= 3:
                    dets.append((int(x["rank"]), np.ascontiguousarray(v, dtype=np.float32), bool(x.get("gate")), x["s2"]))
        files = [x["file"] for x in r["dets"] if "error" not in x and x.get("file")]
        parts = [K.misr_points([("automatic", f) for f in sorted(set(files))])] if files else []
        if key in lib:
            parts.append(K.misr_points([("official", f) for f in lib[key]]))
        good = [p for p in parts if p is not None and len(p)]
        m = pd.concat(good, ignore_index=True) if good else None
        off = official(key)
        pos = dist = idx = None
        if m is not None and len(m):
            pos, dist, idx = K.to_track(m.lon, m.lat, d)
            on = dist <= a.max_dist
        rowlat = T.table()[0][T.path_of(orbit) - 1, int(blk) - 1]            # only profiles near the block's latitudes are placed (the rest of the orbit is far away)
        near = np.where((d["lat"] >= np.nanmin(rowlat) - 0.3) & (d["lat"] <= np.nanmax(rowlat) + 0.3))[0]
        for j in near:
            la, lo = d["lat"][j], d["lon"][j]
            o = T.locate(orbit, la, lo)
            if o is None or o["blk"] != int(blk) or not o["in_swath"]:
                continue
            cls, ground, load, best, asub = lidar_class(d["lay"][j], a.min_load)
            hit = [(rk, g_, s) for rk, v, g_, s in dets if cv2.pointPolygonTest(v, (float(o["samp"]), float(o["line"])), True) >= -a.buffer_px]
            rk, gated, sc = max(hit, key=lambda h: h[2]) if hit else (0, False, 0.0)
            prof.append(dict(granule=g, profile=j, orbit=key[0], blk=int(blk), samp=o["samp"], line=o["line"], lat=la, lon=lo, cls=cls, ground=ground, load=load,
                             top=best["top"] if best else np.nan, base=best["base"] if best else np.nan, sub=best["sub"] if best else 0, kind=best["kind"] if best else "", asub=int(asub),
                             inside=bool(hit), rank=rk, score=sc, gate=gated, n_official=len(off), inside_off=bool(inside(off, o["samp"], o["line"], a.buffer_px)) if off else False,
                             gap_min=d["t"][j] - (F.ORBIT_A + F.ORBIT_P * orbit + F.ORBIT_C * o["blk_f"] - 0.5 + float(T.clock(d["t"][j])))))
        if m is None:
            continue
        for i in np.where(on)[0]:
            j = int(round(idx[i]))
            if not 0 <= j < len(d["lat"]):
                continue
            cls, ground, load, best, _asub = lidar_class(d["lay"][j], a.min_load)
            h = float(m.wwnd.to_numpy()[i]) / 1000 if np.isfinite(m.wwnd.to_numpy()[i]) else np.nan
            L = K.pick(d["lay"][j], h, "dominant") if np.isfinite(h) else None
            pts.append(dict(granule=g, profile=j, orbit=key[0], blk=int(blk), src=m.src.to_numpy()[i], cls=cls, load=load, lon=m.lon.to_numpy()[i], lat=m.lat.to_numpy()[i], dist=dist[i], w=h,
                            cal_top=L["top"] if L else np.nan, cal_base=L["base"] if L else np.nan, cal_cen=L["cen"] if L else np.nan,
                            inside=bool(L and 1000 * (L["base"] - 0.05) <= h * 1000 <= 1000 * (L["top"] + 0.05))))
    P, Q = pd.DataFrame(prof), pd.DataFrame(pts)
    P.to_csv(out, index=False); Q.to_csv(out.replace(".csv", "_points.csv"), index=False)
    dig = int(P.n_official.gt(0).sum()) if len(P) else 0
    L = [f"== blind test on lidar-chosen blocks (events of class {a.where}; product {a.tag}) | profiles inside the block and the swath | lidar class at optical-depth proxy >= {a.min_load}",
         f"   {P.groupby(['orbit', 'blk']).ngroups if len(P) else 0} blocks with a product row, {len(P)} lidar profiles crossing them ({dig} profiles in blocks with digitised plumes) | gap CALIPSO - Terra median {P.gap_min.median() if len(P) else float('nan'):+.0f} min (p10 {P.gap_min.quantile(0.1) if len(P) else float('nan'):+.0f}, p90 {P.gap_min.quantile(0.9) if len(P) else float('nan'):+.0f})"]
    if not len(P):
        print("\n".join(L)); Path(out).with_suffix(".txt").write_text("\n".join(L) + "\n"); return
    L.append("   lidar class      | profiles | inside a chain detection (%s) | of a gated one | inside an official polygon (blocks with digitised plumes)" % ("every detection of the product rows" if a.min_score <= 0 else "score > %.1f" % a.min_score))
    for c in CLASSES:
        q = P[P.cls == c]; qo = q[q.n_official > 0]
        if len(q):
            L.append(f"      {c:14s} | {len(q):5d}    | {100 * q.inside.mean():5.1f}% ({int(q.inside.sum())})                     | {100 * q.gate.mean():5.1f}%        | "
                     + (f"{100 * qo.inside_off.mean():5.1f}% ({int(qo.inside_off.sum())}) of {len(qo)}" if len(qo) else "-"))
    if dig:
        q = P[P.n_official > 0]
        both, co, oo = int((q.inside & q.inside_off).sum()), int((q.inside & ~q.inside_off).sum()), int((~q.inside & q.inside_off).sum())
        L.append(f"   chain against the digitised plumes along the track ({len(q)} profiles): both {both}, chain only {co}, official only {oo}, neither {int(len(q) - both - co - oo)}")
    for name, mask in (("smoke or polluted dust", P.cls.eq("smoke") | (P.cls.eq("other aerosol") & P.asub.eq(5))), ("smoke, proxy >= 1", (P.cls == "smoke") & (P.load >= 1)), ("smoke, elevated smoke", (P.cls == "smoke") & P["sub"].eq(6)),
                       ("smoke, layer top >= 2 km", (P.cls == "smoke") & (P.top >= 2)), ("smoke, layer top < 2 km", (P.cls == "smoke") & (P.top < 2)), ("smoke with the surface seen", (P.cls == "smoke") & P.ground)):
        q = P[mask]
        if len(q):
            qo = q[q.n_official > 0]
            L.append(f"      {name:28s}: n {len(q):4d} | inside a chain detection {100 * q.inside.mean():5.1f}%" + (f" | inside an official polygon {100 * qo.inside_off.mean():5.1f}% of {len(qo)}" if len(qo) else ""))
    seen = P[P.inside]
    L.append("   what the lidar saw where the chain detected (share of the profiles inside a detection): " + ", ".join(f"{c} {100 * (seen.cls == c).mean():.0f}%" for c in CLASSES if (seen.cls == c).any()))
    blk = P.groupby(["orbit", "blk"]).agg(n=("cls", "size"), smoke=("cls", lambda s: int((s == "smoke").sum())), hit=("inside", lambda s: int(s.sum())))
    with_smoke = blk[blk.smoke > 0]
    L.append(f"   blocks with at least one smoke profile: {len(with_smoke)} | of these with a detection somewhere on the lidar track: {int((with_smoke.hit > 0).sum())} | smoke profiles per block median {with_smoke.smoke.median() if len(with_smoke) else 0:.0f}")
    if len(Q):
        w = Q[np.isfinite(Q.w)]
        for src, label in (("automatic", "chain"), ("official", "MINX")):
            x = w[w.src == src]
            if not len(x):
                continue
            L.append(f"   {label} points with a wind-corrected height within {a.max_dist:g} km of the track: {len(x)} | lidar class of the nearest profile: " + ", ".join(f"{c} {int((x.cls == c).sum())}" for c in CLASSES if (x.cls == c).any()))
            s_ = x[x.cls == "smoke"]
            if len(s_):
                L.append(f"      over smoke profiles: n {len(s_)} | inside the lidar's aerosol layer {100 * s_.inside.mean():.0f}% | height - layer top median {1000 * (s_.w - s_.cal_top).median():+.0f} m (MAD {1000 * (s_.w - s_.cal_top).abs().median():.0f})"
                         f" | height - centroid {1000 * (s_.w - s_.cal_cen).median():+.0f} m | median height {1000 * s_.w.median():.0f} m, layer top {1000 * s_.cal_top.median():.0f} m")
    text = "\n".join(L); print(text, flush=True)
    Path(out).with_suffix(".txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
