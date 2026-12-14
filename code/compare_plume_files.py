#!/usr/bin/env python3
"""Compare a MINX result file with the official published record of the same plume, point by point.

usage: compare_plume_files.py <mine: Plumes_*.txt> <official: Plumes_*.txt> [--json out.json] [--verbose]
Checks, in order: header settings and summary numbers, the digitised polygon and direction line
(were the inputs identical?), then the RESULTS table: samples are paired on their (block, sample,
line) position -- exact first, otherwise the nearest sample within 2 pixels -- and the heights
(NoWnd = without wind correction, W/Wnd = wind corrected, Fltrd = filtered) and winds are compared.
"""
import json
import re
import sys

import numpy as np

MISSING = -9999
# the header prints "Km to Pt 1 / Dg Rel N / Cw N / Terr" but the rows carry only km, dg, terr
COLS = ["pt", "lon", "lat", "blk", "samp", "line", "km", "dg", "terr", "nownd", "wwnd", "fltrd",
        "w_across", "w_along", "w_total"]


def parse(path):
    header, poly, direc, rows, sec = {}, [], [], [], None
    for line in open(path, encoding="latin-1"):
        if line.startswith("POLYGON"):
            sec = "P"; continue
        if line.startswith("DIRECTION"):
            sec = "D"; continue
        if line.startswith("RESULTS"):
            sec = "R"; continue
        if sec is None:
            if ":" in line:
                k, v = line.split(":", 1)
                header[k.strip()] = v.strip()
        t = line.split()
        if sec in ("P", "D") and len(t) == 6 and t[0].isdigit():
            (poly if sec == "P" else direc).append([float(t[1]), float(t[2]), int(t[3]), int(t[4]), int(t[5])])
        elif sec == "R" and len(t) >= len(COLS) and t[0].isdigit():   # further columns (AOD, SSA, ...) are not used
            rows.append([float(v) for v in t[:len(COLS)]])
    res = np.array(rows, float).reshape(-1, len(COLS))
    # a file made without a wind direction has an empty DIRECTION table
    return header, np.array(poly, float).reshape(-1, 5), np.array(direc, float).reshape(-1, 5), res


def valid(a):
    return (a != MISSING) & (a > -90)        # heights -9999, winds -99.9


def stats(a, b):
    """Agreement of two paired samples; all nan when nothing is paired (a red band may retrieve no height)."""
    nan = float("nan")
    if a.size == 0:
        return {"n": 0, "r": nan, "bias": nan, "rmse": nan, "mad": nan, "p5": nan, "p95": nan}
    d = b - a
    q = (lambda p: round(float(np.percentile(d, p)), 1)) if a.size > 1 else (lambda p: nan)
    r = np.corrcoef(a, b)[0, 1] if a.size > 2 else nan
    return {"n": int(a.size), "r": round(float(r), 4), "bias": round(float(d.mean()), 1), "rmse": round(float(np.sqrt((d ** 2).mean())), 1),
            "mad": round(float(np.median(np.abs(d))), 1), "p5": q(5), "p95": q(95)}


def compare(mine_path, off_path):
    hm, pm, dm, rm = parse(mine_path)
    ho, po, do, ro = parse(off_path)
    out = {"mine": mine_path, "official": off_path}
    keys = ["MINX version", "Region aerosol type", "Region geometry type", "Region wind dir type", "Retrieved with band",
            "Retrieved with matcher", "Retrieved with cameras", "Retrieval precision", "Min ht > terrain (km)",
            "Max ht > sealevel (km)", "Sample spacing (km)", "Registration corrected", "Image color equalized",
            "Geographic region", "Biome IGBP name, class", "Retrieval quality est.", "Plume has pyro-cumulus"]
    out["settings_equal"] = {k: (hm.get(k, "") == ho.get(k, "")) for k in keys}

    # --- inputs
    n = min(len(pm), len(po))
    dpoly = pm[:n, 3:5] - po[:n, 3:5]
    m = min(len(dm), len(do))
    ddir = dm[:m, 3:5] - do[:m, 3:5]
    out["input"] = {"polygon_pts": [int(len(pm)), int(len(po))], "polygon_px_diff_median": np.median(dpoly, axis=0).round(2).tolist(),
                    "polygon_px_diff_absmax": int(np.abs(dpoly).max()) if len(dpoly) else -1,
                    "direction_pts": [int(len(dm)), int(len(do))], "direction_px_diff_median": np.median(ddir, axis=0).round(2).tolist() if len(ddir) else None,
                    "direction_px_diff_absmax": int(np.abs(ddir).max()) if len(ddir) else -1}

    # --- summary header numbers
    num = ["Perimeter length (km)", "Area (sq km)", "Num. heights retrieved", "Percent area covered", "Fire elev. (m > MSL)",
           "Median ht (m > fire)", "Max ht (m > fire)", "Ht std. deviation (m)", "Ht local variation (m)", "|WndDir-AlongDir|(deg)"]
    out["summary"] = {k: [re.sub(r"[^0-9.\-]", "", hm.get(k, "")), re.sub(r"[^0-9.\-]", "", ho.get(k, ""))] for k in num}

    # --- results: pair samples on position
    km, ko = rm[:, 3:6], ro[:, 3:6]
    exact = {}
    for i, k in enumerate(ko):
        exact[tuple(int(v) for v in k)] = i
    pairs = [(i, exact[tuple(int(v) for v in k)]) for i, k in enumerate(km) if tuple(int(v) for v in k) in exact]
    used_o = {j for _, j in pairs}
    # nearest official sample within 2 px (same block) for the rest
    near = []
    for i, k in enumerate(km):
        if any(p[0] == i for p in pairs):
            continue
        cand = [j for j, kk in enumerate(ko) if j not in used_o and kk[0] == k[0]]
        if not cand:
            continue
        cand = np.array(cand)
        dist = np.abs(ko[cand, 1:3] - k[1:3]).max(axis=1)
        j = int(cand[np.argmin(dist)])
        if dist.min() <= 2:
            near.append((i, j)); used_o.add(j)
    pairs_all = pairs + near
    out["samples"] = {"mine": int(len(rm)), "official": int(len(ro)), "paired_exact": len(pairs), "paired_within_2px": len(near),
                      "unpaired_mine": int(len(rm) - len(pairs_all)), "unpaired_official": int(len(ro) - len(pairs_all))}
    if pairs_all:
        a = np.array([p[0] for p in pairs_all]); b = np.array([p[1] for p in pairs_all])
        out["km_along_diff_median"] = float(np.median(np.abs(rm[a, 6] - ro[b, 6])))
        for name, col in (("NoWnd", 9), ("W/Wnd", 10), ("Fltrd", 11)):
            ok = valid(rm[a, col]) & valid(ro[b, col])
            out["height_" + name] = stats(rm[a[ok], col], ro[b[ok], col])
            out["height_" + name]["n_mine_valid"] = int(valid(rm[:, col]).sum())
            out["height_" + name]["n_official_valid"] = int(valid(ro[:, col]).sum())
            out["height_" + name]["n_both_valid"] = int(ok.sum())
        for name, col in (("across", 12), ("along", 13), ("total", 14)):
            ok = valid(rm[a, col]) & valid(ro[b, col])
            out["wind_" + name] = stats(rm[a[ok], col], ro[b[ok], col]) if ok.sum() else {"n": 0}
    # --- plume level
    def level(r):
        h = r[:, 10]; f = r[:, 11]
        h = h[valid(h)]
        return {"n_heights": int(h.size), "median": float(np.median(h)) if h.size else None, "max": float(h.max()) if h.size else None,
                "p10": float(np.percentile(h, 10)) if h.size else None, "p90": float(np.percentile(h, 90)) if h.size else None,
                "n_filtered": int(valid(f).sum())}
    out["plume_level"] = {"mine": level(rm), "official": level(ro)}
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    o = compare(args[0], args[1])
    if "--json" in sys.argv:
        json.dump(o, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
    s = o["samples"]
    print(f'{o["mine"].split("/")[-1]}  vs  {o["official"].split("/")[-1]}')
    print("  settings differing:", [k for k, v in o["settings_equal"].items() if not v] or "none")
    i = o["input"]
    print(f'  inputs: polygon {i["polygon_pts"]} pts, median px diff {i["polygon_px_diff_median"]}, max |diff| {i["polygon_px_diff_absmax"]}; '
          f'direction {i["direction_pts"]} pts, median px diff {i["direction_px_diff_median"]}, max |diff| {i["direction_px_diff_absmax"]}')
    print(f'  samples: mine {s["mine"]}, official {s["official"]}; paired exact {s["paired_exact"]}, within 2 px {s["paired_within_2px"]}; '
          f'unpaired mine {s["unpaired_mine"]}, official {s["unpaired_official"]}')
    for name in ("height_NoWnd", "height_W/Wnd", "height_Fltrd"):
        if name in o:
            h = o[name]
            print(f'  {name:13s} paired n={h["n_both_valid"]:3d} (valid mine {h["n_mine_valid"]}, official {h["n_official_valid"]}): '
                  f'r={h["r"]:.3f} bias={h["bias"]:+.0f} m rmse={h["rmse"]:.0f} mad={h["mad"]:.0f} (p5 {h["p5"]:+.0f}, p95 {h["p95"]:+.0f})')
    for name in ("wind_across", "wind_along", "wind_total"):
        if o.get(name, {}).get("n"):
            w = o[name]
            print(f'  {name:13s} paired n={w["n"]:3d}: r={w["r"]:.3f} bias={w["bias"]:+.1f} rmse={w["rmse"]:.1f} m/s')
    for k, (a, b) in o["summary"].items():
        flag = "" if a == b else "   <-- differs"
        print(f"  {k:26s} mine {a:>8s}  official {b:>8s}{flag}")


if __name__ == "__main__":
    main()
