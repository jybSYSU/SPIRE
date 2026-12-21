#!/usr/bin/env python3
"""Height-stage pilot for the low-score detections added by the proposed area-dependent rule.

The sample contains detections at 0.3 <= score < 0.5 and polygon area < 500 km2 that match an
in-block official plume at IoU > 0.3. Equal-sized random samples are taken from six score-by-area
strata; inclusion weights restore the candidate-population composition. Direction and retrieval use
autochain.py unchanged. Every part has its own JSONL file and can be resumed independently.

usage:
  python lowthr_height.py prepare --out-prefix results_auto/lowthr_height_pilot_v1
  python lowthr_height.py run --manifest ..._manifest.csv --out-prefix ... --part 0/4 --resume
  python lowthr_height.py report --manifest ..._manifest.csv --out-prefix ... --bootstrap 1000
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths as PATHS  # noqa: E402
import argparse
import contextlib
import datetime as dt
import hashlib
import io
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

import autochain as A
import candgen as C
import det_lib as D
import firepoints as F
from product_validate_strip import grid, iou

ROOT = PATHS.OUT
LOWTHR = ROOT / "lowthr_v2.jsonl"
DET_TABLE = ROOT / "lowthr_v2_dets.csv"
SIZES = ("<50", "50-100", "100-500")
SCORES = ("0.3-0.4", "0.4-0.5")
WIN = (0, 0, 512, 2048)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def case_id(row):
    return f"O{row['orbit']}-B{int(row['blk']):03d}-R{int(row['rank']):02d}"


def stratified_sample(candidates, n, seed):
    """Equal allocation with reallocation to strata too small to fill their initial share."""
    groups = {}
    for k, (stratum, d) in enumerate(sorted(candidates.groupby("stratum"), key=lambda x: x[0])):
        groups[stratum] = d.sample(frac=1, random_state=seed + k).copy()
    n = min(int(n), len(candidates))
    takes = {s: 0 for s in groups}
    active = {s for s, d in groups.items() if len(d)}
    while sum(takes.values()) < n and active:
        share = max(1, math.ceil((n - sum(takes.values())) / len(active)))
        for s in sorted(active):
            take = min(share, len(groups[s]) - takes[s], n - sum(takes.values()))
            takes[s] += max(0, take)
        active = {s for s in active if takes[s] < len(groups[s])}
    picked = []
    for s, d in groups.items():
        q = d.iloc[:takes[s]].copy()
        q["stratum_n_available"] = len(d)
        q["stratum_n_selected"] = takes[s]
        picked.append(q)
    out = pd.concat(picked, ignore_index=True)
    out["weight"] = out.stratum_n_available / out.stratum_n_selected
    order = np.random.default_rng(seed).permutation(len(out))
    out = out.iloc[order].reset_index(drop=True)
    out.insert(0, "sample_id", np.arange(1, len(out) + 1))
    out["case_id"] = [case_id(r) for r in out.to_dict("records")]
    return out


def prepare(a):
    det = pd.read_csv(a.det_table, dtype={"orbit": str}, low_memory=False)
    det["orbit"] = det.orbit.str.zfill(6)
    cand = det[(det.thr == 0.3) & (det.s >= 0.3) & (det.s < 0.5) &
               (det.area_km2 < 500) & (det["any"] > 0.3)].copy()
    by_block = {k: q for k, q in cand.groupby(["orbit", "blk"])}
    wanted = set(by_block)
    idx = {(r["orbit"], int(r["blk"])): r for r in D.load_index(None)
           if (r["orbit"], int(r["blk"])) in wanted}
    records = []
    for line in open(a.lowthr):
        b = json.loads(line)
        key = (b["orbit"], int(b["blk"]))
        if key not in wanted or key not in idx:
            continue
        r = idx[key]
        off = [(j, p, grid(np.asarray(p["poly"], float), WIN) > 0)
               for j, p in enumerate(r["plumes"]) if not p.get("cross_block")]
        if not off:
            continue
        for q in by_block[key].itertuples():
            d = b["det"]["0.3"][int(q.rank) - 1]
            if abs(float(d["s"]) - float(q.s)) > 0.00011:
                raise ValueError(f"detection rank mismatch: {key} rank {q.rank}")
            g = grid(np.asarray(d["v"], float), WIN) > 0
            ious = np.array([iou(g, x[2]) for x in off])
            k = int(np.argmax(ious))
            if ious[k] <= 0.3:
                continue
            j, p, _ = off[k]
            records.append(dict(orbit=b["orbit"], blk=int(b["blk"]), rank=int(q.rank),
                                score=float(q.s), area_km2=float(q.area_km2),
                                n_contain=int(q.n_contain), split=q.split,
                                official_j=j, official_kind=p["kind"],
                                official_km2=float(p.get("km2_official") or p.get("km2") or np.nan),
                                official_quality=p.get("quality"), month=r["month"],
                                iou_det=float(ious[k]), verts=json.dumps(d["v"], separators=(",", ":"))))
    candidates = pd.DataFrame(records)
    if candidates.empty:
        raise RuntimeError("no eligible detections")
    candidates["score_band"] = pd.cut(candidates.score, [0.3, 0.4, 0.5], labels=SCORES,
                                      right=False, include_lowest=True).astype(str)
    candidates["size"] = pd.cut(candidates.area_km2, [0, 50, 100, 500], labels=SIZES,
                                right=False, include_lowest=True).astype(str)
    candidates["stratum"] = candidates.score_band + " | " + candidates["size"]
    selected = stratified_sample(candidates, a.n, a.seed)
    prefix = Path(a.out_prefix)
    manifest = Path(str(prefix) + "_manifest.csv")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(manifest, index=False)
    counts = [{"stratum": s, "available": int(d.stratum_n_available.iloc[0]),
               "selected": int(d.stratum_n_selected.iloc[0])}
              for s, d in selected.groupby("stratum")]
    meta = dict(status="prepared", created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                seed=a.seed, n_candidates=len(candidates), n_selected=len(selected),
                criteria=dict(score="0.3 <= score < 0.5", area_km2="< 500",
                              official="best in-block official polygon, IoU > 0.3; cross-block references excluded",
                              sampling="equal allocation over 3 detection-area x 2 score strata; inclusion weights restore candidate composition"),
                strata=counts, manifest=str(manifest), script_sha256=sha256(__file__),
                inputs={str(p): {"sha256": sha256(p), "bytes": Path(p).stat().st_size}
                        for p in (a.lowthr, a.det_table, D.INDEX)})
    atomic_json(meta, str(prefix) + "_prepare.json")
    print(json.dumps(meta, indent=2), flush=True)


def read_manifest(path):
    d = pd.read_csv(path, dtype={"orbit": str, "official_kind": str}, low_memory=False)
    d["orbit"] = d.orbit.str.zfill(6)
    return d


def official_record(row, paths):
    orbit, blk, kind = row.orbit, int(row.blk), row.official_kind
    f = Path(paths[(orbit, blk)]).parent / f"Plumes_O{orbit}-B{blk:03d}-{kind}.txt"
    raw = A.block_official(str(f), orbit, blk)
    o = next((q for q in raw if q["file"] == str(f)), None)
    if o is None:
        raise FileNotFoundError(f"official record not readable: {f}")
    return A.complete_heights(raw, [o])[0]


def save_points(path, out, official, verts):
    auto = np.array([(o["samp"], o["line"], o["terr"],
                      np.nan if o["h"] is None else o["h"],
                      np.nan if o["h0"] is None else o["h0"]) for o in out], float).reshape(-1, 5)
    np.savez(path, auto=auto, official=np.asarray(official["res"], float),
             det=np.asarray(verts, float), official_poly=np.asarray(official["poly"], float))


def run_one(row, geo, fires, paths, work_name, points_dir):
    rec = {k: row[k] for k in ("sample_id", "case_id", "orbit", "blk", "rank", "score", "area_km2",
                                      "score_band", "size", "stratum", "split", "weight", "official_j",
                                      "official_kind", "official_km2", "iou_det", "n_contain")}
    rec.update(n_fires=len(fires), gate=False, status="pending")
    t0 = time.time()
    verts = np.asarray(json.loads(row.verts), float)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            v, origin, origin_in, az, how, c0, c1 = A.orient(row.orbit, int(row.blk), verts, fires, geo)
        ext = max(np.ptp(v[:, 0]), np.ptp(v[:, 1]))
        dline = A.direction_line(v[0], geo, azimuth_deg=az, length_px=max(40.0, 0.8 * ext))
        rec.update(az_axis=round(az, 1), origin_fire="inside" if origin_in else ("near" if origin is not None else "none"),
                   orient=how, cov=c0, cov_rev=c1)
    except Exception as e:
        rec.update(error_stage="direction", status="error", error=repr(e)[:300], secs=round(time.time() - t0, 1))
        return rec
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            out, f = A.run_plume(row.orbit, int(row.blk), v, dline, geo,
                                 f"{work_name}/{row.case_id}", tag=work_name)
        S = A.summarize_plume(out, az)
        n_grid = len(A.grid_points(v))
        rec.update(n_grid_points=n_grid, n_points=S["n_points"], n_wwnd=S["n_wwnd"], n_nownd=S["n_nownd"],
                   wwnd_median=S["wwnd_median"], nownd_median=S["nownd_median"],
                   wind_median=S["wind_median"], gate=bool((S["n_wwnd"] or 0) >= 3), file=str(f),
                   status=A.height_status(n_grid, S["n_points"], S["n_wwnd"]))
    except Exception as e:
        rec.update(error_stage="height", status="error", error=repr(e)[:300], secs=round(time.time() - t0, 1))
        return rec
    try:
        official = official_record(row, paths)
        rec.update(A.evaluate(official["poly"], official["direc"], out, geo, v, dline, official["res"], int(row.blk)))
        rec["height_twin"] = official.get("height_twin", "")
        if rec.get("wwnd_median") is not None and rec.get("med_wwnd_off") is not None:
            rec["dh"] = rec["wwnd_median"] - rec["med_wwnd_off"]
        if rec.get("az_auto") is not None and rec.get("az_official") is not None:
            rec["daz"] = abs((rec["az_auto"] - rec["az_official"] + 180) % 360 - 180)
        points = points_dir / f"{row.case_id}.npz"
        save_points(points, out, official, v)
        rec["points_file"] = str(points)
    except Exception as e:
        rec["reference_error"] = repr(e)[:300]
    rec["secs"] = round(time.time() - t0, 1)
    return rec


def load_rows(prefix):
    rows = {}
    for f in sorted(Path(prefix).parent.glob(Path(prefix).name + "_p*.jsonl")):
        for line in open(f):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows[r["case_id"]] = r
    return list(rows.values())


def run(a):
    manifest = read_manifest(a.manifest)
    part, nparts = (int(x) for x in a.part.split("/"))
    if not 0 <= part < nparts:
        raise ValueError("--part must be i/n with 0 <= i < n")
    jobs = manifest.iloc[part::nparts].copy()
    prefix = Path(a.out_prefix)
    out_path = Path(str(prefix) + f"_p{part}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["case_id"] for r in load_rows(prefix)} if a.resume else set()
    if not a.resume:
        for f in out_path.parent.glob(out_path.name):
            f.unlink()
    jobs = jobs[~jobs.case_id.isin(done)]
    if a.max:
        jobs = jobs.iloc[:a.max]
    work_name = prefix.name
    points_dir = ROOT / f"{work_name}_points"
    points_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for _month, _odir, orbit, blk, _kind, path in json.load(open(A.OUT / "library_index.json")):
        paths.setdefault((orbit, int(blk)), path)
    dates = sorted({F.date_of(F.orbit_time_min(r.orbit, int(r.blk))) for r in jobs.itertuples()})
    fmod = F.load_for_dates(dates, "MODIS") if dates else None
    geos, fire_cache = {}, {}
    started = time.time()
    meta = dict(status="running", part=a.part, started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                manifest=a.manifest, output=str(out_path), n_jobs=len(jobs), n_previously_done=len(done),
                script_sha256=sha256(__file__))
    atomic_json(meta, str(prefix) + f"_p{part}_run.json")
    with open(out_path, "a") as fh:
        for n, (_, row) in enumerate(jobs.iterrows(), 1):
            key = (row.orbit, int(row.blk))
            if key not in geos:
                geos[key] = A.Geo(*key)
            if key not in fire_cache:
                t = F.orbit_time_min(*key)
                fire_cache[key] = (C.block_fires(fmod, geos[key], t, "Terra", 60) or
                                   C.block_fires(fmod, geos[key], t, "Aqua", 180))
            rec = run_one(row, geos[key], fire_cache[key], paths, work_name, points_dir)
            fh.write(json.dumps(rec, allow_nan=True) + "\n")
            fh.flush()
            print(f"[{n}/{len(jobs)}] {row.case_id} score {row.score:.3f} area {row.area_km2:.1f} | "
                  f"gate {rec.get('gate')} n_wwnd {rec.get('n_wwnd')} dh {rec.get('dh')} "
                  f"{rec.get('error', rec.get('reference_error', ''))} | {rec['secs']:.1f} s", flush=True)
    meta.update(status="complete", completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                elapsed_s=round(time.time() - started, 1), n_written=len(jobs))
    atomic_json(meta, str(prefix) + f"_p{part}_run.json")
    print(json.dumps(meta, indent=2), flush=True)


def weighted_median(values, weights):
    v, w = np.asarray(values, float), np.asarray(weights, float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not ok.any():
        return None
    v, w = v[ok], w[ok]
    order = np.argsort(v)
    v, w = v[order], w[order]
    return float(v[np.searchsorted(np.cumsum(w), w.sum() / 2, side="left")])


def weighted_mean(values, weights):
    v, w = np.asarray(values, float), np.asarray(weights, float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    return float(np.sum(v[ok] * w[ok]) / np.sum(w[ok])) if ok.any() and w[ok].sum() > 0 else None


def weighted_stats(d, multiplier=None):
    if not len(d):
        return {}
    w = d.weight.to_numpy(float).copy()
    if multiplier is not None:
        w *= multiplier
    error = d.get("error", pd.Series(index=d.index, dtype=object)).notna().to_numpy()
    gate = d.get("gate", pd.Series(False, index=d.index)).fillna(False).to_numpy(bool)
    dh = pd.to_numeric(d["dh"] if "dh" in d else pd.Series(np.nan, index=d.index), errors="coerce").to_numpy(float)
    out = dict(n=len(d), run_success=weighted_mean(~error, w), gate=weighted_mean(gate, w),
               comparable=weighted_mean(np.isfinite(dh), w),
               bias_median=weighted_median(dh, w),
               medae=weighted_median(np.abs(dh), w),
               within250=weighted_mean(np.abs(dh[np.isfinite(dh)]) <= 250, w[np.isfinite(dh)]))
    if np.isfinite(dh).any():
        out["mad_median"] = weighted_median(np.abs(dh[np.isfinite(dh)] - out["bias_median"]), w[np.isfinite(dh)])
    return out


def report(a):
    manifest = read_manifest(a.manifest)
    d = pd.DataFrame(load_rows(a.out_prefix))
    if d.empty:
        raise RuntimeError("no completed cases")
    keep = ["case_id", "stratum_n_available", "stratum_n_selected"]
    d = d.merge(manifest[keep], on="case_id", how="left", validate="one_to_one")
    d.to_csv(str(a.out_prefix) + ".csv", index=False)
    overall = weighted_stats(d)
    ci = {k: [] for k in ("gate", "comparable", "bias_median", "medae", "within250")}
    if a.bootstrap:
        rng = np.random.default_rng(20261213)
        codes, blocks = pd.factorize(d.orbit + "-B" + d.blk.astype(str))
        for _ in range(a.bootstrap):
            counts = np.bincount(rng.integers(0, len(blocks), len(blocks)), minlength=len(blocks))
            s = weighted_stats(d, counts[codes])
            for k in ci:
                if s.get(k) is not None and np.isfinite(s[k]):
                    ci[k].append(s[k])
    intervals = {k: [float(x) for x in np.percentile(v, [2.5, 97.5])] if v else None for k, v in ci.items()}
    L = []
    def say(s=""):
        print(s, flush=True)
        L.append(s)
    n_candidates = int(manifest.drop_duplicates("stratum").stratum_n_available.sum())
    say(f"== low-score height pilot: {len(d)} of {len(manifest)} sampled detections; candidate population {n_candidates}")
    say("   eligibility: 0.3 <= score < 0.5, area < 500 km2, best in-block official IoU > 0.3; production direction and height code unchanged")
    say("   pooled estimates use stratum inclusion weights; 95% intervals resample whole orbit-blocks with replacement")
    def line(name, s, interval=None):
        if not s:
            return "   " + name + ": no cases"
        def f(k, scale=1):
            return "--" if s.get(k) is None else f"{s[k] * scale:.1f}"
        def pct(k):
            return "--" if s.get(k) is None else f"{100 * s[k]:.1f}"
        text = (f"   {name:24s} n {s['n']:4d} | run success {pct('run_success')}% | >=3 W/Wnd {pct('gate')}%"
                f" | comparable {pct('comparable')}% | median dh {f('bias_median')} m | MedAE {f('medae')} m"
                f" | within 250 m {pct('within250')}%")
        if interval:
            def ci(k, scale=1):
                return "--" if interval.get(k) is None else "[" + ", ".join(f"{x * scale:.1f}" for x in interval[k]) + "]"
            text += (f"\n      95% block bootstrap: gate {ci('gate', 100)}%, median dh {ci('bias_median')} m, "
                     f"MedAE {ci('medae')} m, within250 {ci('within250', 100)}%")
        return text
    say(line("weighted pooled", overall, intervals if a.bootstrap else None))
    say(f"   unweighted: errors {int(d.error.notna().sum()) if 'error' in d else 0}, reference errors {int(d.reference_error.notna().sum()) if 'reference_error' in d else 0}; median seconds/case {d.secs.median():.1f}")
    for field in ("stratum", "split", "score_band", "size"):
        say(f"\n== by {field} (unweighted within group; pooled row above is weighted)")
        for key, q in d.groupby(field):
            say(line(str(key), weighted_stats(q)))
            daz = pd.to_numeric(q.get("daz"), errors="coerce").dropna()
            say(f"      direction n {len(daz)}, within 15/30 deg {100 * (daz <= 15).mean():.0f}/{100 * (daz <= 30).mean():.0f}%; median W/Wnd points {q.n_wwnd.median() if 'n_wwnd' in q else float('nan'):.0f}")
    text = "\n".join(L) + "\n"
    Path(str(a.out_prefix) + ".txt").write_text(text)
    summary = dict(status="partial" if len(d) < len(manifest) else "complete", n_expected=len(manifest), n_completed=len(d),
                   overall=overall, block_bootstrap_95=intervals, n_bootstrap=a.bootstrap,
                   csv=str(a.out_prefix) + ".csv", report=str(a.out_prefix) + ".txt")
    atomic_json(summary, str(a.out_prefix) + "_summary.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--lowthr", default=str(LOWTHR)); p.add_argument("--det-table", default=str(DET_TABLE))
    p.add_argument("--out-prefix", default=str(ROOT / "lowthr_height_pilot_v1"))
    p.add_argument("--n", type=int, default=2000); p.add_argument("--seed", type=int, default=20261213)
    p.set_defaults(func=prepare)
    p = sub.add_parser("run")
    p.add_argument("--manifest", required=True); p.add_argument("--out-prefix", required=True)
    p.add_argument("--part", default="0/1"); p.add_argument("--max", type=int, default=0); p.add_argument("--resume", action="store_true")
    p.set_defaults(func=run)
    p = sub.add_parser("report")
    p.add_argument("--manifest", required=True); p.add_argument("--out-prefix", required=True)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.set_defaults(func=report)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
