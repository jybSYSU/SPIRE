#!/usr/bin/env python3
"""SPIRE 1.0 (fixed score threshold 0.5) against the area-adaptive operating point (product areav1 + areav1nb:
0.3 below 500 km2, 0.5 above; areav1 = the library blocks, areav1nb = their neighbours), on the finished full-library run.

The question of Section 3.5 of the EMS manuscript: what the lower threshold buys on the whole catalogue, at what price in
precision, and whether the heights of the added detections hold.  Everything is computed here from the standard tables with
the definitions of the manuscript's number ledger (00_蓝图与数字台账.md, sections 4.2 and 4.3):
  detection  product_validate_strip.py tables (whole plume x every block it touches, IoU > 0.3): recall with and without
             the height gate (>= 3 wind-corrected points), inside one block / crossing an edge / >= 1000 km2, on the
             never-trained blocks, precision = detections of the library blocks that match a digitised plume, F1;
  heights    the pairs table of product_validate.py (block by block): bias, MAD about the median, share within +-250 m,
             direction within 15 / 30 degrees; all matched pairs and one pair per official plume;
  intervals  block bootstrap over date clusters, 2,000 resamples, seed 20261130 -- the algorithm of ci_bootstrap.py, which
             this script must reproduce on the SPIRE 1.0 tables before anything else is believed (checked, see the output).
Three detection tables are read: SPIRE 1.0 (v2,nb,v2c,nbc), areav1 with every production detection, and areav1 with the
detections above 0.5 only (they must give the SPIRE 1.0 result again: the same detections were reconciled one by one).
The estimated smoke share uses the reader's stratum shares exactly as lowthr_rules.py does (a single reader; an estimate).
Score bands follow the rule of the operating point, not the stored score: a detection that reads 0.500 and is not among the
rows of SPIRE 1.0 has an unrounded score below 0.5 and is one of the added detections (below_half; 74 detections in the
products of 2026-12-21).  Until 2026-12-21 they were classed by the stored score.

usage: python areav1_gate_audit.py [--out-json PATH] [--out-md PATH]
       (test on a partial run: --areav1-strip/--areav1-dets/--areav1-ge-strip/--areav1-ge-dets/--areav1-pairs)
"""
import argparse
import glob
import json
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402
import det_lib as Dx  # noqa: E402
import firepoints as F  # noqa: E402
from lowthr_rules import PM, SEDG, SZ, share  # noqa: E402
from product_validate_strip import LABELS, SIZES  # noqa: E402

RES = PATHS.OUT
V1 = "v2+nb+v2c+nbc"
V1_TAGS = "v2,nb,v2c,nbc"          # the products of SPIRE 1.0: every detection with an unrounded score above 0.5 is among their rows
NEW = "areav1+areav1nb"
SEED, N_BOOT = 20261130, 2000
BANDS = [(">= 0.5", lambda s: s >= 0.5), ("0.3-0.5", lambda s: s < 0.5)]
ARCHIVE_DET = {"recall, no gate: all official plumes": (58.7, 57.5, 59.9), "recall, no gate: never-trained blocks": (64.6, 57.6, 71.8),
               "recall, no gate: >= 1000 km2": (62.2, 58.8, 65.5), "recall, no gate: inside one block": (60.7, 59.5, 62.0),
               "recall, no gate: crossing a block edge": (42.5, 40.9, 44.2), "recall, gate >= 3: all official plumes": (54.1, 52.9, 55.3),
               "recall, gate >= 3: >= 1000 km2": (59.5, 56.3, 62.8), "precision, no gate": (57.7, 56.7, 58.7),
               "precision, gate >= 3": (63.9, 62.8, 65.0), "precision, no gate, never-trained blocks": (51.9, 47.5, 56.7),
               "F1, no gate": (58.2, 57.5, 58.9), "F1, gate >= 3": (58.6, 57.9, 59.3)}


def clusters_of(df):
    return np.array([F.date_of(F.orbit_time_min(int(o), int(b))) for o, b in zip(df.orbit, df.blk)])


def read(name):
    df = pd.read_csv(RES / name, dtype={"orbit": str})
    df["orbit"] = df.orbit.str.zfill(6)
    df["blk"] = df.blk.astype(int)
    return df


def boot_detection(std, det, rng):
    """The ten detection quantities and the two F1 with date-clustered intervals; the random draws are ci_bootstrap.py's."""
    for df in (std, det):
        df["cl"] = clusters_of(df)
    groups = sorted(set(std.cl) | set(det.cl)); ng = len(groups)
    gi = {g: i for i, g in enumerate(groups)}
    si, di = std.cl.map(gi).to_numpy(), det.cl.map(gi).to_numpy()
    seen = lambda k: (std[k] > 0.3).to_numpy()
    big, cross, test = (std.km2 >= 1000).to_numpy(), std.cross_block.astype(bool).to_numpy(), std["split"].eq("test").to_numpy()
    ones, ones_d = np.ones(len(std), bool), np.ones(len(det), bool)
    hit = (det["any"] > 0.3).to_numpy()
    spec = [("recall, no gate: all official plumes", seen("nogate_any"), ones, si),
            ("recall, no gate: never-trained blocks", seen("nogate_any"), test, si),
            ("recall, no gate: >= 1000 km2", seen("nogate_any"), big, si),
            ("recall, no gate: inside one block", seen("nogate_any"), ~cross, si),
            ("recall, no gate: crossing a block edge", seen("nogate_any"), cross, si),
            ("recall, gate >= 3: all official plumes", seen("g3_any"), ones, si),
            ("recall, gate >= 3: >= 1000 km2", seen("g3_any"), big, si),
            ("precision, no gate", hit, ones_d, di),
            ("precision, gate >= 3", hit, (det.n_wwnd >= 3).to_numpy(), di),
            ("precision, no gate, never-trained blocks", hit, det["split"].eq("test").to_numpy(), di)]
    S = np.zeros((ng, len(spec))); N = np.zeros((ng, len(spec)))
    for c, (_name, ok, use, idx) in enumerate(spec):
        np.add.at(S[:, c], idx[use], ok[use]); np.add.at(N[:, c], idx[use], 1)
    picks = rng.integers(0, ng, (N_BOOT, ng))
    s, n = S[picks].sum(1), N[picks].sum(1)
    p = 100 * s / n
    out = OrderedDict()
    for c, (label, _ok, _use, _idx) in enumerate(spec):
        point = 100 * S[:, c].sum() / N[:, c].sum(); lo, hi = np.percentile(p[:, c], [2.5, 97.5])
        out[label] = dict(point=round(float(point), 1), lo=round(float(lo), 1), hi=round(float(hi), 1), n=int(N[:, c].sum()),
                          clusters=int((N[:, c] > 0).sum()))
    for gname, rc, pc in (("no gate", 0, 7), ("gate >= 3", 5, 8)):
        R, P = 100 * s[:, rc] / n[:, rc], 100 * s[:, pc] / n[:, pc]
        f1 = 2 * R * P / (R + P); r0, p0 = 100 * S[:, rc].sum() / N[:, rc].sum(), 100 * S[:, pc].sum() / N[:, pc].sum()
        f1_lo, f1_hi = np.percentile(f1, [2.5, 97.5])
        out[f"F1, {gname}"] = dict(point=round(float(2 * r0 * p0 / (r0 + p0)), 1), lo=round(float(f1_lo), 1), hi=round(float(f1_hi), 1), n=None, clusters=None)
    out["_meta"] = dict(plumes=int(len(std)), detections=int(len(det)), clusters=int(ng), missing_run_plumes=int((std.n_missing > 0).sum()))
    return out


def boot_values(x, cl, fns, rng, mirror=False):
    """Point estimates and date-clustered intervals of functions of one array (x sorted by cluster).
    mirror: also draw the N_BOOT resamples of independent plumes that ci_bootstrap.py takes after every column (they are
    not used here; drawing them keeps the generator in step so that the archived SPIRE 1.0 intervals come out again)."""
    by = np.split(np.arange(len(x)), np.where(cl[1:] != cl[:-1])[0] + 1)
    pk = rng.integers(0, len(by), (N_BOOT, len(by)))
    draws = np.array([[fn(x[np.concatenate([by[i] for i in p_])]) for fn in fns] for p_ in pk])
    if mirror:
        for _ in range(N_BOOT):
            x[rng.integers(0, len(x), len(x))]
    pt = [fn(x) for fn in fns]
    out = []
    for k, fn in enumerate(fns):
        lo, hi = np.percentile(draws[:, k], [2.5, 97.5])
        out.append(dict(point=float(pt[k]), lo=float(lo), hi=float(hi)))
    return dict(n=int(len(x)), clusters=int(len(by)), stats=out)


def height_block(q, rng):
    """HGT-1..4 as ci_bootstrap.py computes them (the same sequence of random draws), all pairs and one pair per plume."""
    q = q.copy()
    q["cl"] = clusters_of(q)
    res = OrderedDict()
    for label, sel in (("all matched pairs", np.ones(len(q), bool)), ("one per official plume", q.best_for_plume.astype(bool).to_numpy())):
        u = q[sel]
        h = boot_values(*_sorted(u, "dh"), [lambda v: np.median(v), lambda v: np.median(np.abs(v - np.median(v))), lambda v: 100 * (np.abs(v) <= 250).mean()], rng, mirror=True)
        z = boot_values(*_sorted(u, "daz"), [lambda v: 100 * (np.abs(v) <= 15).mean(), lambda v: 100 * (np.abs(v) <= 30).mean()], rng, mirror=True)
        res[label] = dict(bias_m=h["stats"][0], mad_m=h["stats"][1], within_250m_pct=h["stats"][2], dir_within_15_pct=z["stats"][0], dir_within_30_pct=z["stats"][1],
                          n_height=h["n"], n_dir=z["n"], clusters=h["clusters"])
    return res


def _sorted(u, col):
    """The finite values of column col with the cluster of each row, sorted by cluster (as ci_bootstrap.py does)."""
    v = u[np.isfinite(u[col])]
    if "cl" not in v.columns:
        v = v.assign(cl=clusters_of(v))
    order = np.argsort(v.cl.to_numpy())
    return v[col].to_numpy(float)[order], v.cl.to_numpy()[order]


def height_simple(q, seed):
    """Bias, MAD, MedAE and +-250 m share of one set of pairs with a fresh date-clustered bootstrap (no archived twin)."""
    if not len(q):
        return None
    rng = np.random.default_rng(seed)
    x, cl = _sorted(q, "dh")
    h = boot_values(x, cl, [lambda v: np.median(v), lambda v: np.median(np.abs(v - np.median(v))), lambda v: np.median(np.abs(v)), lambda v: 100 * (np.abs(v) <= 250).mean()], rng)
    xd, cld = _sorted(q, "daz")
    z = boot_values(xd, cld, [lambda v: 100 * (np.abs(v) <= 15).mean(), lambda v: 100 * (np.abs(v) <= 30).mean()], rng) if len(xd) else None
    return dict(n=len(q), n_height=h["n"], n_dir=z["n"] if z else 0, bias_m=h["stats"][0], mad_m=h["stats"][1], medae_m=h["stats"][2], within_250m_pct=h["stats"][3],
                dir_within_15_pct=z["stats"][0] if z else None, dir_within_30_pct=z["stats"][1] if z else None)


def wilson(k, n, z=1.959964):
    """Wilson 95 % interval of a proportion, in percent."""
    if not n:
        return None, None
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return round(100 * (c - h), 1), round(100 * (c + h), 1)


def paired_gain(m, f_old, f_new, f_new_g3, seed):
    """Recall of the two operating points on the same official plumes and their difference with a date-clustered interval
    (both are counted in the same resample, so the interval is that of the paired difference)."""
    cl = np.array([F.date_of(F.orbit_time_min(int(o), int(b))) for o, b in zip(m.orbit, m.blk)])
    groups = sorted(set(cl)); gi = {g: i for i, g in enumerate(groups)}
    idx = np.array([gi[x] for x in cl]); ng = len(groups)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, ng, (N_BOOT, ng))
    cross = m.cross_block.astype(bool).to_numpy(); km2 = m.km2.to_numpy(float)
    strata = [("all official plumes", np.ones(len(m), bool)), ("inside one block", ~cross), ("crossing a block edge", cross)]
    strata += [(f"{lab} km2", pd.cut(m.km2, SIZES, labels=LABELS).astype(str).to_numpy() == lab) for lab in LABELS]
    strata += [(f"split {s}", m["split"].to_numpy() == s) for s in ("train", "val", "test")]
    out = OrderedDict()
    for name, sel in strata:
        so, sn_ = f_old[sel], f_new[sel]
        n = int(sel.sum())
        if not n:
            continue
        N = np.bincount(idx[sel], minlength=ng).astype(float)
        So = np.bincount(idx[sel], weights=so.astype(float), minlength=ng); Sn = np.bincount(idx[sel], weights=sn_.astype(float), minlength=ng)
        nb = N[picks].sum(1)
        d = 100 * (Sn[picks].sum(1) - So[picks].sum(1)) / nb
        g3 = f_new_g3[sel]
        out[name] = dict(n=n, old=int(so.sum()), new=int(sn_.sum()), old_pct=round(100 * so.mean(), 1), new_pct=round(100 * sn_.mean(), 1),
                         gained=int((~so & sn_).sum()), lost=int((so & ~sn_).sum()),
                         gain_pct=round(100 * (sn_.mean() - so.mean()), 1), gain_lo=round(float(np.percentile(d, 2.5)), 1), gain_hi=round(float(np.percentile(d, 97.5)), 1),
                         new_gated_pct=round(100 * g3.mean(), 1))
    return out


def load_rows(tags):
    """The product rows of the tags: one row per block, a later tag wins, as everywhere the tags are combined.
    (Until 2026-12-21 the census counted every tag's rows, which double-counted the blocks that a later tag had run again.)"""
    rows = {}
    for t in tags.split(","):
        for f in sorted(glob.glob(str(RES / f"product_{t}_p*.jsonl"))):
            for line in open(f):
                if line.strip():
                    r = json.loads(line)
                    if "error" not in r:
                        rows[(r["orbit"], int(r["blk"]))] = r
    return rows


def vkey(v):
    return None if v is None else tuple(sorted((round(float(x), 1), round(float(y), 1)) for x, y in v))


def dets_of_row(r):
    """(rank, stored score, outline key) of every detection of a product row, the exceptions included."""
    polys = r.get("polygons") or []
    return [(int(d["rank"]), round(float(d["s2"]), 3), vkey(polys[i]) if i < len(polys) else None) for i, d in enumerate(r.get("dets") or [])]


def below_half(rows, v1_tags=V1_TAGS):
    """The detections of the product rows whose score is below 0.5 although their stored score reads 0.500.
    A score is stored rounded to three decimals and the detector cuts at the unrounded score (score > threshold), so the
    products of SPIRE 1.0 (threshold 0.5) hold every detection with a score of 0.5 or more: one of the new rows that reads
    0.500 and is not among the rows of SPIRE 1.0 (same score and outline) has 0.4995 <= score < 0.5.  The area-adaptive
    point kept it because its polygon is below the cut, so it is one of the added detections whatever its stored score says.
    Returns the set of (orbit, blk, rank), the number of detections that read 0.500 and how many of them are SPIRE 1.0's."""
    old_rows = load_rows(v1_tags)
    out, n_read, n_old = set(), 0, 0
    for (orbit, blk), r in rows.items():
        read = [(rk, k) for rk, s, k in dets_of_row(r) if s == 0.5]
        if not read:
            continue
        have = Counter((s, k) for _rk, s, k in dets_of_row(old_rows[(orbit, blk)])) if (orbit, blk) in old_rows else Counter()
        for rk, k in read:
            same = have[(0.5, k)] > 0
            have[(0.5, k)] -= same
            n_read += 1; n_old += same
            if not same:
                out.add((orbit, blk, rk))
    return out, n_read, n_old


def census(tags, det_table, added_half):
    """Every detection of the product rows by score band: status, height gate, size; and in the library blocks whether it
    matches a digitised plume of its own block, with the reader-based estimate of the share that is smoke (lowthr_rules.py).
    The band is that of the operating point's rule, not of the stored score: added_half holds the detections below 0.5 that
    read 0.500 (below_half)."""
    recs = det_table.to_dict("records") if det_table is not None else []
    matched = {(r["orbit"], int(r["blk"]), int(r["rank"])): (r["own"] > 0.3) for r in recs}       # blk = the detection's own block
    lib = {(r_["orbit"], int(r_["blk"])) for r_ in Dx.load_index(None)}                           # the library blocks (all carry an official record)
    # (the strip's detection table also holds the detections of neighbouring blocks that lie near a plume crossing an edge)
    c = Counter(); smoke = Counter(); area_n = Counter(); area_m = Counter(); area_g = Counter(); area_gm = Counter()
    rows = load_rows(tags)
    for r in rows.values():
        in_lib = (r["orbit"], int(r["blk"])) in lib
        for d in r.get("dets") or []:
            s = float(d["s2"]); a = float(d.get("area_polygon_km2") or 0.0)
            added = (r["orbit"], int(r["blk"]), int(d["rank"])) in added_half
            band = "0.3-0.5" if (s < 0.5 or added) else ">= 0.5"
            where = "library" if in_lib else "neighbour"
            if s == 0.5:
                c[(where, "reads 0.500: added" if added else "reads 0.500: SPIRE 1.0")] += 1
            st = d.get("status", "?"); g = (d.get("n_wwnd") or 0) >= 3
            c[(where, band, "n")] += 1; c[(where, band, "gate")] += g; c[(where, band, st)] += 1
            z = next(x for x in SZ if SEDG[SZ.index(x)] <= a < SEDG[SZ.index(x) + 1])
            area_n[(where, band, z)] += 1; area_g[(where, band, z)] += g
            if in_lib:
                m = bool(matched.get((r["orbit"], int(r["blk"]), d["rank"]), False))
                c[(where, band, "matched")] += m
                area_m[(where, band, z)] += m
                smoke[(where, band)] += PM if m else share(0.45 if added else s, a)     # an added detection: the reader's share of its size x 0.4-0.5 cell
                c[(where, band, "gate_matched")] += bool(g and m); area_gm[(where, band, z)] += bool(g and m)     # gate passes among the matched (the pilot held matched detections only)
    out = OrderedDict()
    for where in ("library", "neighbour"):
        for band, _f in BANDS:
            n = c[(where, band, "n")]
            w, h_ = wilson(int(c[(where, band, "gate")]), n)
            o = dict(n=n, gate=int(c[(where, band, "gate")]), gate_pct=round(100 * c[(where, band, "gate")] / n, 1) if n else None,
                     gate_ci95=[w, h_],
                     status={k[2]: v for k, v in c.items() if k[0] == where and k[1] == band and k[2] in ("ok", "below_gate", "no_grid_points", "no_retrieved_points", "error")})
            o["by_size"] = OrderedDict()
            for z in SZ:
                if area_n[(where, band, z)]:
                    w, h_ = wilson(int(area_g[(where, band, z)]), int(area_n[(where, band, z)]))
                    o["by_size"][z] = dict(n=int(area_n[(where, band, z)]), gate=int(area_g[(where, band, z)]),
                                           gate_pct=round(100 * area_g[(where, band, z)] / area_n[(where, band, z)], 1), gate_ci95=[w, h_],
                                           **(dict(matched=int(area_m[(where, band, z)]), gate_matched=int(area_gm[(where, band, z)])) if where == "library" else {}))
            if where == "library":
                m = c[(where, band, "matched")]
                o.update(matched=int(m), matched_pct=round(100 * m / n, 1) if n else None,
                         unmatched=int(n - m), gate_matched=int(c[(where, band, "gate_matched")]), gate_unmatched=int(c[(where, band, "gate")] - c[(where, band, "gate_matched")]),
                         estimated_smoke_pct=round(100 * smoke[(where, band)] / n, 1) if n else None)
            out[f"{where} | {band}"] = o
    n_lib = c[("library", ">= 0.5", "n")] + c[("library", "0.3-0.5", "n")]
    out["library | all"] = dict(n=n_lib, matched=c[("library", ">= 0.5", "matched")] + c[("library", "0.3-0.5", "matched")],
                                estimated_smoke_pct=round(100 * (smoke[("library", ">= 0.5")] + smoke[("library", "0.3-0.5")]) / n_lib, 1) if n_lib else None)
    for where in ("library", "neighbour"):
        out[f"{where} | stored score 0.500"] = dict(added=int(c[(where, "reads 0.500: added")]), spire_1_0=int(c[(where, "reads 0.500: SPIRE 1.0")]))
    return out


def fmt(v, nd=1):
    return f"{v:.{nd}f}" if v is not None else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", default=str(RES / "areav1_gate_audit.json"))
    ap.add_argument("--out-md", default=str(RES / "areav1_gate_audit.md"))
    ap.add_argument("--note", default="", help="a line written at the top of both outputs (e.g. PARTIAL RUN)")
    ap.add_argument("--areav1-strip", default=f"product_{NEW}_strip.csv")
    ap.add_argument("--areav1-dets", default=f"product_{NEW}_strip_dets.csv")
    ap.add_argument("--areav1-ge-strip", default=f"product_{NEW}_strip_ge0p5.csv")
    ap.add_argument("--areav1-ge-dets", default=f"product_{NEW}_strip_ge0p5_dets.csv")
    ap.add_argument("--areav1-pairs", default="plumes_areav1.csv")
    ap.add_argument("--product-tags", default="areav1,areav1nb")
    ap.add_argument("--v1-tags", default=V1_TAGS, help="the products of SPIRE 1.0: a detection of the new rows that reads 0.500 and is not among their rows has a score below 0.5")
    ap.add_argument("--label", default="areav1", help="name of the new operating point in the outputs (v11 for the products of the v1.1 code: --product-tags areav1,areav1nb,v11fx,v11fxnb)")
    a = ap.parse_args()
    LB = a.label
    t0 = time.time()
    R = OrderedDict(note=a.note, generated=time.strftime("%Y-%m-%d %H:%M"), seed=SEED, resamples=N_BOOT, cluster="date")

    # ---- 1. SPIRE 1.0: the archived numbers must come out of this code first
    rng = np.random.default_rng(SEED)
    v1 = boot_detection(read(f"product_{V1}_strip.csv"), read(f"product_{V1}_strip_dets.csv"), rng)
    same = {k: [v1[k]["point"], v1[k]["lo"], v1[k]["hi"]] == list(ARCHIVE_DET[k]) for k in ARCHIVE_DET}
    v1h = height_block(read("plumes_v2v2c.csv"), rng)
    arch_h = {("all matched pairs", "bias_m"): (28, 25, 31), ("all matched pairs", "mad_m"): (98, 96, 101), ("all matched pairs", "within_250m_pct"): (81.4, 80.7, 82.1),
              ("all matched pairs", "dir_within_15_pct"): (84.5, 83.9, 85.1), ("all matched pairs", "dir_within_30_pct"): (93.4, 93.0, 93.8),
              ("one per official plume", "bias_m"): (29, 25, 32), ("one per official plume", "mad_m"): (98, 95, 100), ("one per official plume", "within_250m_pct"): (81.5, 80.7, 82.2),
              ("one per official plume", "dir_within_15_pct"): (84.7, 84.1, 85.3), ("one per official plume", "dir_within_30_pct"): (93.4, 93.0, 93.8)}
    for (lab, k), (p, lo, hi) in arch_h.items():
        s = v1h[lab][k]
        g = (lambda v: f"{v:.0f}") if k.endswith("_m") else (lambda v: f"{v:.1f}")   # the archive prints metres as integers, shares with one decimal
        same[f"heights | {lab} | {k}"] = [g(s["point"]), g(s["lo"]), g(s["hi"])] == [g(float(p)), g(float(lo)), g(float(hi))]
    R["reproduces_archive_v1"] = dict(all_equal=bool(all(same.values())), items=same)
    if not all(same.values()):
        print("WARNING: the SPIRE 1.0 numbers were not reproduced exactly:", {k: v for k, v in same.items() if not v})

    # ---- 2. the area-adaptive operating point: all detections, and above 0.5 only
    rng_new = np.random.default_rng(SEED)                   # kept for the heights of section 4, as for SPIRE 1.0: the generator state is then ci_bootstrap.py's
    new = boot_detection(read(a.areav1_strip), read(a.areav1_dets), rng_new)
    rng = np.random.default_rng(SEED)
    ge = boot_detection(read(a.areav1_ge_strip), read(a.areav1_ge_dets), rng)
    R["detection"] = OrderedDict([("SPIRE 1.0 (v2,nb,v2c,nbc, 0.5)", v1), (f"areav1 above 0.5 only ({a.areav1_ge_strip})", ge), (f"areav1 all production detections ({a.areav1_strip})", new)])

    # ---- 3. per plume: SPIRE 1.0 against the new point
    s1, sn, sg = read(f"product_{V1}_strip.csv"), read(a.areav1_strip), read(a.areav1_ge_strip)
    k = ["orbit", "blk", "j"]
    A1 = s1[k + ["split", "km2", "cross_block", "n_missing", "nogate_any", "g3_any"]].rename(columns={"nogate_any": "v1_nogate", "g3_any": "v1_g3"})
    AN = sn[k + ["nogate_any", "g3_any"]].rename(columns={"nogate_any": "new_nogate", "g3_any": "new_g3"})
    AG = sg[k + ["nogate_any", "g3_any"]].rename(columns={"nogate_any": "ge_nogate", "g3_any": "ge_g3"})
    m = A1.merge(AN, on=k, how="inner").merge(AG, on=k, how="inner")
    f1, fn, fg = m.v1_nogate > 0.3, m.new_nogate > 0.3, m.ge_nogate > 0.3
    T = OrderedDict()
    T["plumes"] = int(len(m))
    T["above 0.5 against SPIRE 1.0: plumes with a different outcome"] = int((f1 != fg).sum())
    T["cross table SPIRE 1.0 (rows) x new point (columns)"] = {r_: {c: int(((f1 == (r_ == "found")) & (fn == (c == "found"))).sum()) for c in ("found", "missed")} for r_ in ("found", "missed")}
    def strat(name, mask_fn, order=None):
        o = OrderedDict()
        keys = order if order is not None else sorted(set(mask_fn(m)), key=str)
        for kk in keys:
            sel = mask_fn(m) == kk
            o[str(kk)] = dict(n=int(sel.sum()), v1_found=int((f1 & sel).sum()), new_found=int((fn & sel).sum()), gained=int((~f1 & fn & sel).sum()), lost=int((f1 & ~fn & sel).sum()),
                              v1_pct=round(100 * (f1 & sel).sum() / sel.sum(), 1) if sel.sum() else None, new_pct=round(100 * (fn & sel).sum() / sel.sum(), 1) if sel.sum() else None)
        return o
    T["all"] = strat("all", lambda d: np.where(np.ones(len(d), bool), "all", "all"))
    T["crossing a block edge"] = strat("cross", lambda d: d.cross_block.astype(bool))
    T["official area, km2"] = strat("size", lambda d: pd.cut(d.km2, SIZES, labels=LABELS).astype(str), LABELS)
    T["block split"] = strat("split", lambda d: d["split"], ["train", "val", "test"])
    T["plumes missing from a table (merge is inner)"] = int(len(s1) - len(m))
    T["gated (>= 3 heights), all plumes"] = dict(v1_found=int((m.v1_g3 > 0.3).sum()), new_found=int((m.new_g3 > 0.3).sum()),
                                                 v1_pct=round(100 * (m.v1_g3 > 0.3).mean(), 1), new_pct=round(100 * (m.new_g3 > 0.3).mean(), 1))
    R["per_plume"] = T
    R["paired_gain"] = paired_gain(m, f1.to_numpy(), fn.to_numpy(), (m.new_g3 > 0.3).to_numpy(), SEED + 11)

    # ---- 4. heights of the matched pairs
    H = OrderedDict([("SPIRE 1.0 (plumes_v2v2c.csv)", v1h)])
    qn = read(a.areav1_pairs)
    H["areav1, all production detections"] = height_block(qn, rng_new)     # after the detection draws, as ci_bootstrap.py does (until 2026-12-21 07:30 a fresh generator was used: the same intervals to 0.1 point, not bit for bit)
    # the band of a pair follows the rule of the operating point: a detection below 0.5 whose stored score reads 0.500 is
    # one of the added detections (below_half); every other detection is classed by its stored score
    added_half, n_read, n_old = below_half(load_rows(a.product_tags), a.v1_tags)
    reads_half = qn.apply(lambda r_: (r_["orbit"], int(r_["blk"]), int(r_["rank"])) in added_half, axis=1).astype(bool)
    qn["added"] = (qn.score < 0.5) | reads_half
    R["score_boundary"] = dict(stored_score_0p500=int(n_read), of_which_spire_1_0=int(n_old), added=int(len(added_half)), pairs_moved_to_added=int(reads_half.sum()),
                               note="scores are stored rounded to three decimals; a detection that reads 0.500 and is not among the rows of SPIRE 1.0 has 0.4995 <= score < 0.5 and is counted with the added detections")
    H["areav1, pairs of the detections above 0.5"] = height_simple(qn[~qn.added], SEED + 1)
    H["areav1, pairs of the added detections (0.3-0.5)"] = height_simple(qn[qn.added], SEED + 2)
    H["areav1, added detections that pass the height gate"] = height_simple(qn[qn.added & qn.gate.astype(bool)], SEED + 3)
    q1 = read("plumes_v2v2c.csv")
    cols = ["orbit", "blk", "file", "plume", "rank"]
    k1 = set(map(tuple, q1[cols].values.tolist()))
    kn = qn[~qn.added]
    kn_keys = set(map(tuple, kn[cols].values.tolist()))
    H["pairs above 0.5: SPIRE 1.0 against areav1"] = dict(n_v1=int(len(q1)), n_areav1_ge05=int(len(kn)),
                                                           n_areav1_ge05_not_in_v1=int(len(kn_keys - k1)),
                                                           n_v1_not_in_areav1_ge05=int(len(k1 - kn_keys)))
    R["heights"] = H

    # ---- 5. the product itself: what the new point keeps
    R["census"] = census(a.product_tags, read(a.areav1_dets), added_half)
    R["seconds"] = round(time.time() - t0, 1)

    def rnd(o):
        if isinstance(o, dict):
            return OrderedDict((kk, rnd(v)) for kk, v in o.items())
        if isinstance(o, float):
            return round(o, 4)          # four decimals: at two, a bound such as 79.7497 became 79.75 and printed as 79.8
        return o
    json.dump(rnd(R), open(a.out_json, "w"), indent=1, ensure_ascii=False)

    # ---- Markdown
    L = [f"# {LB} gate audit: SPIRE 1.0 (0.5) against the area-adaptive operating point", "", f"generated {R['generated']}; bootstrap over date clusters, {N_BOOT} resamples, seed {SEED}; {R['seconds']} s" + (f"; **{a.note}**" if a.note else ""),
         f"SPIRE 1.0 numbers reproduced by this code: **{'yes, all' if R['reproduces_archive_v1']['all_equal'] else 'NO'}**", ""]
    L += ["## Detection (whole plume x every block it touches, IoU > 0.3)", "", "| quantity | SPIRE 1.0 (0.5) | " + LB + ", above 0.5 only | " + LB + ", all production detections |", "|---|---|---|---|"]
    for kk in list(ARCHIVE_DET):
        L.append(f"| {kk} | {v1[kk]['point']:.1f} [{v1[kk]['lo']:.1f}, {v1[kk]['hi']:.1f}] | {ge[kk]['point']:.1f} [{ge[kk]['lo']:.1f}, {ge[kk]['hi']:.1f}] | "
                 f"{new[kk]['point']:.1f} [{new[kk]['lo']:.1f}, {new[kk]['hi']:.1f}] |")
    L += ["", f"plumes {v1['_meta']['plumes']} / {ge['_meta']['plumes']} / {new['_meta']['plumes']}; detections of the library blocks {v1['_meta']['detections']} / {ge['_meta']['detections']} / {new['_meta']['detections']}; "
          f"plumes touching a block without a product run: {v1['_meta']['missing_run_plumes']} / {ge['_meta']['missing_run_plumes']} / {new['_meta']['missing_run_plumes']}", ""]
    L += ["## Per official plume", "", f"above 0.5 against SPIRE 1.0: {T['above 0.5 against SPIRE 1.0: plumes with a different outcome']} plumes with a different outcome", "",
          "| stratum | n | SPIRE 1.0 found | new point found | gained | lost |", "|---|---:|---:|---:|---:|---:|"]
    def rows(name, d):
        for kk, v in d.items():
            if isinstance(v, dict) and "n" in v and "new_found" in v:
                L.append(f"| {name}: {kk} | {v['n']} | {v['v1_found']} ({fmt(v['v1_pct'])}%) | {v['new_found']} ({fmt(v['new_pct'])}%) | {v['gained']} | {v['lost']} |")
    rows("all", {"": T["all"]["all"]}); rows("edge", T["crossing a block edge"]); rows("area km2", T["official area, km2"]); rows("split", T["block split"])
    g = T["gated (>= 3 heights), all plumes"]
    L += ["", f"with the height gate (>= 3 wind-corrected points): SPIRE 1.0 {g['v1_found']} ({g['v1_pct']}%), new point {g['new_found']} ({g['new_pct']}%)", ""]
    L += ["## Recall of the two operating points on the same plumes, and the paired gain (date-clustered 95 %)", "",
          "| stratum | n | SPIRE 1.0 | new point | gain, points [95 %] | gained / lost plumes | new point with the height gate |", "|---|---:|---:|---:|---|---:|---:|"]
    for kk, v in R["paired_gain"].items():
        L.append(f"| {kk} | {v['n']} | {v['old']} ({v['old_pct']}%) | {v['new']} ({v['new_pct']}%) | {fmt(v['gain_pct'])} [{fmt(v['gain_lo'])}, {fmt(v['gain_hi'])}] | {v['gained']} / {v['lost']} | {v['new_gated_pct']}% |")
    L += ["## Heights and directions of the matched pairs (block by block)", "", "| set | n (heights) | bias, m | MAD, m | MedAE, m | within +-250 m | dir <=15 deg | dir <=30 deg |", "|---|---:|---|---|---|---|---|---|"]
    def ci(s, nd=1):
        return f"{fmt(s['point'], nd)} [{fmt(s['lo'], nd)}, {fmt(s['hi'], nd)}]" if s else "-"
    for lab in ("all matched pairs", "one per official plume"):
        for name, src in (("SPIRE 1.0", v1h), (LB + ", all detections", H["areav1, all production detections"])):
            x = src[lab]
            L.append(f"| {name}: {lab} | {x['n_height']} | {ci(x['bias_m'], 0)} | {ci(x['mad_m'], 0)} | - | {ci(x['within_250m_pct'])} | {ci(x['dir_within_15_pct'])} | {ci(x['dir_within_30_pct'])} |")
    for key, disp in (("areav1, pairs of the detections above 0.5", LB + ", pairs of the detections above 0.5"),
                      ("areav1, pairs of the added detections (0.3-0.5)", LB + ", pairs of the added detections (0.3-0.5)"),
                      ("areav1, added detections that pass the height gate", LB + ", added detections that pass the height gate")):
        x = H[key]                                           # the keys of the JSON keep their areav1 names (render_areav1_tables.py reads them)
        if x:
            L.append(f"| {disp} | {x['n_height']} | {ci(x['bias_m'], 0)} | {ci(x['mad_m'], 0)} | {ci(x['medae_m'], 0)} | {ci(x['within_250m_pct'])} | {ci(x['dir_within_15_pct'])} | {ci(x['dir_within_30_pct'])} |")
    L += ["", "## The product by score band", "", "| blocks | score band | detections | pass the height gate | status ok / below gate / no grid / no retrieved / error | matched with a digitised plume | estimated smoke share (single reader) |", "|---|---|---:|---|---|---|---|"]
    for kk, v in R["census"].items():
        if "gate" in v:
            st = v["status"]
            L.append(f"| {kk} | {v['n']} | {v['gate']} ({fmt(v['gate_pct'])}% [{fmt((v['gate_ci95'] or [None])[0])}, {fmt((v['gate_ci95'] or [None, None])[1])}]) | {st.get('ok', 0)} / {st.get('below_gate', 0)} / {st.get('no_grid_points', 0)} / {st.get('no_retrieved_points', 0)} / {st.get('error', 0)} | "
                     + (f"{v['matched']} ({fmt(v['matched_pct'])}%) | {fmt(v['estimated_smoke_pct'])}% |" if "matched" in v else "- | - |"))
    L += ["", "height gate by detection size (polygon area; Wilson 95 %):", "", "| blocks | score band | " + " | ".join(SZ) + " |", "|---|---|" + "---|" * len(SZ)]
    for kk, v in R["census"].items():
        if "by_size" in v and v["by_size"]:
            L.append(f"| {kk} | n / gated % [95 %] | " + " | ".join(f"{z['n']} / {fmt(z['gate_pct'])} [{fmt((z['gate_ci95'] or [None])[0])}, {fmt((z['gate_ci95'] or [None, None])[1])}]" for z in v["by_size"].values()) + " |")
    L += ["", "height gate of the library detections: matched with a digitised plume of their own block against unmatched (Wilson 95 %); the height pilot of 12-13 held matched detections only:", "",
          "| score band | all: n / gated % | matched: n / gated % | unmatched: n / gated % | by size, matched / unmatched gated % |", "|---|---|---|---|---|"]
    for band, _f in BANDS:
        v = R["census"][f"library | {band}"]
        if not v["n"]:
            continue
        def wn(k, n):
            w, h_ = wilson(int(k), int(n))
            return f"{n} / {fmt(100 * k / n) if n else '-'} [{fmt(w)}, {fmt(h_)}]"
        cells = []
        for z in SZ:
            b = v["by_size"].get(z)
            if b:
                nu = b["n"] - b["matched"]
                cells.append(f"{z}: {fmt(100 * b['gate_matched'] / b['matched']) if b['matched'] else '-'} / {fmt(100 * (b['gate'] - b['gate_matched']) / nu) if nu else '-'} (n {b['matched']}/{nu})")
        L.append(f"| {band} | {wn(v['gate'], v['n'])} | {wn(v['gate_matched'], v['matched'])} | {wn(v['gate_unmatched'], v['unmatched'])} | {'; '.join(cells)} |")
    sb = R["score_boundary"]
    L += ["", "score bands follow the rule of the operating point, not the stored score: " + "; ".join(f"{v['added']} of the {v['added'] + v['spire_1_0']} {kk.split(' | ')[0]} detections that read 0.500 are not among the rows of SPIRE 1.0 and count as added" for kk, v in R["census"].items() if "stored score 0.500" in kk)
         + f" (a score is stored rounded to three decimals; these have 0.4995 <= score < 0.5).", ""]
    L += ["", "estimated smoke share = lowthr_rules.py's rule: a matched detection counts as smoke with the reader's 64/68, an unmatched one above 0.5 with 49/57, an added one with the reader's share of its size x score band (25 tiles each).", ""]
    Path(a.out_md).write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print("wrote", a.out_json, "and", a.out_md)


if __name__ == "__main__":
    main()
