#!/usr/bin/env python3
"""Chain v3 = dedicated plume detector + the height stage of chain v2.  For a block: Mask R-CNN plumes (score >
tau) -> for each, transport direction (polygon axis from the source fire, checked against the stereo data) ->
MINX replica heights -> per plume: MINX-format file, CSV, PNG; per block: block map + table and a row.

Evaluation modes (block-level scoring against the official record, autochain.auto_summary):
  --libv2   the 125 library validation blocks chain v2 ran on
  --all     the 26 evaluation blocks
  --case / --orbit --block   one block
Product mode (no official record needed; every block of a list, several parts in parallel):
  --product --months 2017_Jun,... | --limit N   [--part i/n] [--resume] --tag <name>
  rows -> results_auto/product_<tag>_p<i>.jsonl; per plume outputs -> results_auto/O<orbit>-B<blk>_<tag>/p01...
  Per detection: detector score (s2), gate (>= gate wind-corrected stereo heights inside the polygon), heights,
  direction, polygon, source lat/lon.  Collect with product_report.py.
Containment exception to NMS (11-29, default on; --contain 0 = the product before it): Mask R-CNN often scores a
  dense piece of a big plume higher than its whole extent, and the suppression dropped the whole-plume proposal.  The
  rescued proposals come after the other detections (rank order is no longer score order): nms='containment',
  contains=[ranks of the pieces]; the pieces carry part_of=[ranks].  --only-extra re-runs only the blocks it changes
  (the others cost the detection alone): auto_rcnn.py --product --only-extra --tag <new> --part i/4 --resume
  --reuse-tag <old>; with --reuse-tag the unchanged detections are taken from the earlier rows (their files stay in
  the earlier tag's directory) and only the rescued ones run the height stage.
Transport azimuth (11-29 fix): Geo.azimuth took its Jacobian at the midpoint of the polygon's centre and centre + 100 px
  along the axis; when that lay outside the block the along-track derivatives vanished and the azimuth was wrong (by
  50-170 deg) for plumes with their centre within ~50 px of the top or bottom block edge and the axis pointing out.
  The azimuth drives the wind correction.  With --reuse-tag an earlier detection whose stored azimuth differs from the
  fixed one is run again (n_az_fixed in the row); such a block is not skipped.  A later tag's rows replace the
  earlier ones' in product_validate_strip.py / product_report.py / product_validate.py (--tags).
"""
import argparse
import contextlib
import io
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402
import autochain as A  # noqa: E402
import candgen as C  # noqa: E402
import det_lib as D  # noqa: E402
import firepoints as F  # noqa: E402


def official_paths():
    """{(orbit, blk): an official file of the block} from the library index; empty where there is no library (a fresh installation)."""
    f = A.OUT / "library_index.json"
    if not f.exists():
        return {}
    idx = {}
    for month, odir, orbit, blk, kind, path in json.load(open(f)):
        idx.setdefault((orbit, blk), path)
    return idx


def earlier_rows(tag, blocks):
    """{(orbit, blk): row} of the earlier product rows of these blocks (a later tag replaces an earlier one's block)."""
    out = {}
    for t in str(tag).split(","):
        for f in sorted(A.OUT.glob(f"product_{t}_p*.jsonl")):
            for l in open(f):
                if l.strip():
                    try:
                        r = json.loads(l)
                    except ValueError:
                        continue                                 # a part still being written
                    if "error" not in r and (r["orbit"], int(r["blk"])) in blocks:
                        out[(r["orbit"], int(r["blk"]))] = r
    return out


def holds_unchanged(dets, old):
    """Does an earlier product row hold exactly the detections the containment exception left unchanged -- same number,
    order, score and polygon (a closed polygon: the vertex it starts from does not matter) -- and no failed one?"""
    base = [d for d in dets if not d.get("nms")]
    od, polys = old.get("dets", []), old.get("polygons", [])
    if "error" in old or len(od) != len(base) or len(polys) != len(od):
        return False
    verts = lambda v: set(map(tuple, np.round(np.asarray(v, float), 1).tolist()))
    return all("error" not in o and abs(d["score"] - o["s2"]) < 1e-3 and verts(d["verts"]) == verts(v) for d, o, v in zip(base, od, polys))


def azimuth_moved(d, v, geo, tol=5.0):
    """Was this earlier detection's transport azimuth computed with a point outside the block (Geo.azimuth before its
    11-29 fix)?  The fixed azimuth of its polygon axis, in both orientations, is compared with the stored one."""
    if d.get("az_axis") is None:
        return True
    verts = np.asarray(v, float)
    g = np.zeros((A.NROW, A.NCOL), np.uint8); cv2.fillPoly(g, [np.round(verts / A.BAND).astype(np.int32)], 1)
    ys, xs = np.where(g > 0)
    if not len(ys):
        return True
    c = np.array([(xs + 0.5) * A.BAND, (ys + 0.5) * A.BAND]); cen = c.mean(1); rel = c - cen[:, None]      # the polygon's axis as A.axis_direction takes it
    _w, vec = np.linalg.eigh(rel @ rel.T / rel.shape[1]); ax = vec[:, 1]
    return min(abs((d["az_axis"] - geo.azimuth(cen, cen + 100 * s * ax) + 180) % 360 - 180) for s in (1.0, -1.0)) > tol


def rcnn_block(model, orbit, blk, off, label, tag, tau, fmod, max_det=30, channels="rgb", half=False, gate=3, contain=None, only_extra=False, reuse=None, area_tau=None, area_cut=500.0, prefilter_deg=None):
    """Detector + heights for one block.  off = an official file of the block (scoring only) or None.
    contain = (c, r): the containment exception to NMS (det_lib.containment_extras) -- the whole-plume proposals it
    rescues come last with nms='containment' and contains=[the pieces they hold]; the pieces get part_of=[...].
    only_extra: return None and write nothing unless the block changes -- the exception added a detection, or an earlier
    detection's transport azimuth was wrong (Geo.azimuth outside the block, fixed 11-29).
    reuse = the block's earlier product row (product mode only): the detections the exception did not change are taken
    from it (their height stage ran before; their files stay in the earlier tag's directory); the rescued ones and the
    ones whose azimuth moved run the height stage -- provided the earlier row holds exactly these detections; else
    everything is run again."""
    t0 = time.time()
    geo = A.Geo(orbit, blk)
    img, par = D.load_block(orbit, blk, channels)
    img = np.ascontiguousarray(img)
    dets = D.detect_block(model, img, par, score_thr=tau, max_det=max_det, half=half, contain=contain, area_tau=area_tau, area_cut=area_cut)
    old = reuse if (reuse is not None and not off and holds_unchanged(dets, reuse)) else None   # the earlier row holds exactly the unchanged detections
    stale = [azimuth_moved(o, v, geo) for o, v in zip(old["dets"], old["polygons"])] if old is not None else []
    if only_extra and not any(d.get("nms") == "containment" for d in dets) and not (old is not None and any(stale)):
        return None
    offs = A.distinct_official(A.block_official(off, orbit, blk)) if off else []
    (A.OUT / f"{label}_{tag}").mkdir(parents=True, exist_ok=True)
    t_block = F.orbit_time_min(orbit, blk)
    row = dict(case=label, orbit=orbit, blk=blk, utc=F.date_of(t_block) + " " + ("%02d:%02d" % (int(t_block % 1440 // 60), int(t_block % 60))), tau=tau)
    if area_tau:
        row.update(area_tau=list(area_tau), area_cut_km2=area_cut)
    fires = C.block_fires(fmod, geo, t_block, "Terra", 60, prefilter_deg) or C.block_fires(fmod, geo, t_block, "Aqua", 180, prefilter_deg)
    row.update(n_fires=len(fires))
    if prefilter_deg is not None:
        row["fire_prefilter_deg"] = prefilter_deg
    row["n_cands"] = len(dets)
    n_fixed = 0
    if offs:
        for d in dets:
            d["iou_off"] = A.match_official(d, offs)[0]
        row.update(n_official=len(offs), good_exists=any(d["iou_off"] > 0.3 for d in dets), best_iou=round(max([d["iou_off"] for d in dets] or [0]), 3),
                   s1_topk_has_good=any(d["iou_off"] > 0.3 for d in dets), n_s2=len(dets), n_above_tau=len(dets))
    recs, grids = [], []
    for n, d in enumerate(dets, 1):
        verts = d["verts"].astype(float)
        rec = dict(rank=n, s1=round(d["score"], 3), s2=round(d["score"], 3), area_km2=round(float(d["mask"].sum()) * 0.075625, 1), n_verts=len(verts),
                   iou_off=d.get("iou_off"), status="pending")
        for k in ("nms", "contains", "part_of"):
            if d.get(k):
                rec[k] = d[k]
        if area_tau:
            rec["area_polygon_km2"] = round(abs(cv2.contourArea(verts.astype(np.float32))) * 0.075625, 1)
        grids.append(A.cand_grid(d))
        if old is not None and n <= len(old["dets"]) and not stale[n - 1]:   # unchanged: its height stage ran in the earlier run
            rec = dict(old["dets"][n - 1], **{k: rec[k] for k in ("nms", "contains", "part_of") if k in rec})
            rec.setdefault("status", A.height_status(rec.get("n_grid_points"), rec.get("n_points"), rec.get("n_wwnd"), gate))
            v = np.asarray(old["polygons"][n - 1], float)
            dline = A.direction_line(v[0], geo, azimuth_deg=rec.get("az_axis"), length_px=max(40.0, 0.8 * max(np.ptp(v[:, 0]), np.ptp(v[:, 1]))))
            recs.append((rec, dict(verts=v), v, dline))
            continue
        if old is not None and n <= len(old["dets"]):
            n_fixed += 1                                        # an unchanged detection whose transport azimuth was wrong: run again
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                v, origin, origin_in, az, how, c0, c1 = A.orient(orbit, blk, verts, fires, geo)
            ext = max(np.ptp(v[:, 0]), np.ptp(v[:, 1]))
            dline = A.direction_line(v[0], geo, azimuth_deg=az, length_px=max(40.0, 0.8 * ext))
        except Exception as e:
            rec.update(status="error", error_stage="direction", error=repr(e)[:150]); recs.append((rec, dict(verts=verts), None, None)); continue
        n_grid = len(A.grid_points(v))
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                out, f = A.run_plume(orbit, blk, v, dline, geo, f"{label}_{tag}/p{n:02d}", tag=tag)
        except Exception as e:
            rec.update(status="error", error_stage="height", error=repr(e)[:150]); recs.append((rec, dict(verts=verts), None, None)); continue
        S = A.summarize_plume(out, az)
        lon, lat, _h = geo.at(v[0][0], v[0][1])
        rec.update(az_axis=round(az, 1), origin_fire=("inside" if origin_in else ("near" if origin is not None else "none")), orient=how, cov=c0, cov_rev=c1,
                   n_grid_points=n_grid, n_points=S["n_points"], n_wwnd=S["n_wwnd"], n_nownd=S["n_nownd"], wwnd_median=S["wwnd_median"], nownd_median=S["nownd_median"], file=str(f),
                   source_lon=round(float(lon), 4), source_lat=round(float(lat), 4), gate=bool((S["n_wwnd"] or 0) >= gate),
                   status=A.height_status(n_grid, S["n_points"], S["n_wwnd"], gate))
        if offs:
            io_, o = A.match_official(dict(verts=v, ys=d["ys"], xs=d["xs"]), offs)
            rec.update(iou=round(io_, 3), matched=(Path(o["file"]).name if o else None), matched_case=bool(o and o["file"] == off),
                       official_area=float(o["head"].get("Area (sq km)", "nan")) if o else None)
            if o:
                rec.update(A.evaluate(o["poly"], o["direc"], out, geo, v, dline, o["res"], blk))
                rec["az_official"] = round(geo.azimuth(o["direc"][0][3:5], o["direc"][-1][3:5]), 1) if len(o["direc"]) >= 2 else None
            A.write_outputs(out, f, v, dline, orbit, blk, S, geo, A.bbox_of(v), (o["poly"] if o and io_ > 0.3 else None), None)
        else:
            A.write_outputs(out, f, v, dline, orbit, blk, S, geo, A.bbox_of(v), None, None)
        recs.append((rec, dict(verts=v), v, dline))
    row["dets"] = [r[0] for r in recs]; row["n_det"] = len(recs); row["n_det_ok"] = int(sum("error" not in r[0] for r in recs))
    row["n_gate"] = int(sum(bool(r[0].get("gate")) for r in recs))
    if contain:
        row["n_extra"] = int(sum(r[0].get("nms") == "containment" for r in recs))
    if n_fixed:
        row["n_az_fixed"] = n_fixed                              # earlier detections run again because their transport azimuth was wrong
    if old is not None and row.get("n_det_ok") == len(recs):
        row["reused"] = len(old["dets"]) - n_fixed               # detections taken from the earlier row; the others ran the height stage
    if offs:
        row["n_det_correct"] = int(sum(r[0].get("iou", 0) > 0.3 for r in recs))
        row["n_official_detected"] = int(sum(1 for o in offs if any(A.grid_iou(g, o["g"]) > 0.3 for g in grids)))
        row["case_detected"] = any(r[0].get("matched_case") and r[0]["iou"] > 0.3 for r in recs)
    if recs:
        with contextlib.redirect_stdout(io.StringIO()):
            bands = A.an_bands(orbit, blk)
        A.write_block_map(orbit, blk, bands, recs, fires, offs, A.OUT / f"{label}_{tag}" / "block_map.png",
                          title=f"{label}: dedicated detector (Mask R-CNN, " + (f"score > {area_tau[0]:g} below {area_cut:g} km2 / > {area_tau[1]:g} above" if area_tau else f"score > {tau}") + ") --> direction --> heights")
    json.dump(dict(row=row, polygons=[r[1]["verts"].round(1).tolist() for r in recs]), open(A.OUT / f"{label}_{tag}" / "summary.json", "w"), indent=1, default=float)
    row["polygons"] = [r[1]["verts"].round(1).tolist() for r in recs]
    row["secs"] = round(time.time() - t0, 1)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(PATHS.WEIGHTS / "det_rcnn_best_v2.pt")); ap.add_argument("--tag", default="rcnn")
    ap.add_argument("--all", action="store_true"); ap.add_argument("--case"); ap.add_argument("--orbit"); ap.add_argument("--block", type=int)
    ap.add_argument("--libv2", action="store_true"); ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--area-tau", default=None, help="score thresholds below/above --area-cut, e.g. 0.3/0.5; applied before NMS")
    ap.add_argument("--area-cut", type=float, default=500.0, help="detection-polygon area in km2 for --area-tau")
    ap.add_argument("--fire-prefilter", type=float, default=None, help="fire selection of the products up to 2026-12-20: drop fires farther than this many degrees (longitude or latitude) from the block's mean position before the block test (3.0 reproduces the archived products); default: every fire of the block, also near the cross-track edges of high-latitude blocks")
    ap.add_argument("--out", default=None); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--channels", default="rgb", choices=("rgb", "rgbpar", "rgbst")); ap.add_argument("--half", action="store_true", help="add the half-resolution pass (model trained with --half-prob)")
    ap.add_argument("--product", action="store_true", help="batch mode: every block of the list, no official record needed")
    ap.add_argument("--months", default=None, help="product: comma-separated months (e.g. 2017_Jun) of the library index"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--all-blocks", action="store_true", help="product: all 180 blocks of every local orbit, not only the library blocks (RGB on the fly)")
    ap.add_argument("--blocks", default=None, help="product: run exactly the blocks of this file ('orbit blk' per line), e.g. the never-run neighbours of the library blocks")
    ap.add_argument("--part", default="0/1", help="product: i/n shard"); ap.add_argument("--gate", type=int, default=3, help="detections with fewer wind-corrected heights fail the gate")
    ap.add_argument("--contain", default="0.8/1.5", help="containment exception to NMS: contain/ratio (see det_lib.containment_extras); 0 = off = the product before 11-29")
    ap.add_argument("--only-extra", action="store_true", help="run the height stage (and write) only for the blocks that change: the exception adds a detection, or (with --reuse-tag) an earlier detection's azimuth was wrong; other blocks cost the detection only")
    ap.add_argument("--reuse-tag", default=None, help="product + --only-extra: tag(s) of the blocks' earlier rows (e.g. v2; v2,nb for a list mixing both): the unchanged detections are taken from them, only the rescued ones run the height stage")
    a = ap.parse_args()
    contain = None if a.contain in ("0", "off", "none") else tuple(float(x) for x in a.contain.replace(",", "/").split("/"))
    area_tau = tuple(float(x) for x in a.area_tau.split("/")) if a.area_tau else None
    if area_tau and (len(area_tau) != 2 or min(area_tau) <= 0 or max(area_tau) > 1 or a.area_cut <= 0):
        ap.error("--area-tau requires two scores in (0, 1] and --area-cut > 0")
    model, ck = D.load_checkpoint(a.model, torch.device("cuda"), D.NCHAN[a.channels]); model.eval()
    half = a.half or bool(ck.get("half"))
    paths = official_paths()
    jobs = []                                              # (orbit, blk, official path or None, label)
    if a.product:
        months = a.months.split(",") if a.months else None       # substrings of the index months, e.g. 2017_Jun
        blocks = [] if a.blocks else [r for r in D.load_index(None) if months is None or any(m in r["month"] for m in months)]   # an explicit --blocks list needs no library index (as in the v1.0 release; back-ported 2026-12-21)
        if a.all_blocks:                                          # every block of every local orbit (RGB built on the fly)
            lib = {(r["orbit"], r["blk"]) for r in blocks}
            orbits = sorted({r["orbit"] for r in D.load_index(None)})
            if a.months:
                orbits = sorted({r["orbit"] for r in D.load_index(None) if any(m in r["month"] for m in months)})
            blocks = [dict(orbit=o, blk=b, month="") for o in orbits for b in range(1, 181) if (o, b) not in lib]
        if a.blocks:                                          # an explicit list (RGB on the fly for blocks outside the library)
            blocks = [dict(orbit=l.split()[0], blk=int(l.split()[1]), month="") for l in open(a.blocks) if l.strip()]
        i, n = (int(x) for x in a.part.split("/"))
        blocks = blocks[i::n]
        if a.limit:
            blocks = blocks[:a.limit]
        jobs = [(r["orbit"], r["blk"], None, f"O{r['orbit']}-B{r['blk']:03d}") for r in blocks]
    elif a.blocks:                                         # a block list with the official record where there is one (scoring)
        jobs = [(o, int(b), paths.get((o, int(b))), f"O{o}-B{int(b):03d}") for o, b in (l.split()[:2] for l in open(a.blocks) if l.strip())]
    elif a.all or a.libv2:
        if a.all:
            for d in sorted((A.ROOT / "results").iterdir()):
                if re.fullmatch(r"O\d{6}-B\d+", d.name) and (d / "compare_SPWB.json").exists():
                    jobs.append((d.name[1:7], int(d.name.split("-B")[1]), json.load(open(d / "compare_SPWB.json"))["official"], d.name))
        else:
            for l in open(A.OUT / "libv2_val_v2.jsonl"):
                if l.strip():
                    r = json.loads(l); o, b = r["orbit"], r["blk"]
                    if (o, b) in paths:
                        jobs.append((o, b, paths[(o, b)], f"O{o}-B{b:03d}"))
    elif a.case:                                         # a case name (results/<case>/compare_SPWB.json) or an official plume file
        if Path(a.case).exists():
            off = str(Path(a.case)); label = Path(off).stem.replace("Plumes_", ""); mm = re.search(r"O(\d{6})-B(\d+)", Path(off).name)
        else:
            off = json.load(open(A.ROOT / "results" / a.case / "compare_SPWB.json"))["official"]; label = a.case; mm = re.match(r"O(\d{6})-B(\d+)", a.case)
        jobs.append((mm.group(1), int(mm.group(2)), off, label))
    else:
        jobs.append((a.orbit, a.block, None, f"O{a.orbit}-B{a.block:03d}"))
    i, n = (int(x) for x in a.part.split("/"))
    outp = Path(a.out) if a.out else A.OUT / (f"product_{a.tag}_p{i}.jsonl" if a.product else f"rcnn_{a.tag}.jsonl")
    done = set()
    if outp.exists() and a.resume:
        done = {(json.loads(l)["orbit"], json.loads(l)["blk"]) for l in open(outp) if l.strip() and "error" not in json.loads(l)}
    elif not outp.exists():
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text("")
    fmod = F.load_for_dates(sorted({F.date_of(F.orbit_time_min(o, b)) for o, b, _p, _l in jobs}), "MODIS") if jobs else None
    earlier = earlier_rows(a.reuse_tag, {(o, int(b)) for o, b, _p, _l in jobs}) if (a.reuse_tag and a.product) else {}
    print(f"{len(jobs)} blocks ({len(done)} done), threshold {a.tau}, gate >= {a.gate}; checkpoint iteration {ck.get('it')} val {ck.get('val')}"
          + (f"; area-dependent thresholds {area_tau[0]:g}/{area_tau[1]:g} at {a.area_cut:g} km2 before NMS" if area_tau else "")
          + (f"; containment exception to NMS {contain[0]:g}/{contain[1]:g}" if contain else "; NMS without the containment exception") + (f"; only the blocks it changes" if a.only_extra else "")
          + (f"; earlier rows of {a.reuse_tag} found for {len(earlier)} blocks" if a.reuse_tag else ""), flush=True)
    rows = []
    for n_, (orbit, blk, off, label) in enumerate(jobs, 1):
        if (orbit, blk) in done:
            continue
        t_ = time.time()
        try:
            row = rcnn_block(model, orbit, blk, off, label, a.tag, a.tau, fmod, channels=a.channels, half=half, gate=a.gate, contain=contain, only_extra=a.only_extra,
                             reuse=earlier.get((orbit, int(blk))), area_tau=area_tau, area_cut=a.area_cut, prefilter_deg=a.fire_prefilter)
        except Exception as e:
            row = dict(case=label, orbit=orbit, blk=blk, error=repr(e)[:200])
        if row is None:
            print(f"[{n_}/{len(jobs)}] {label}: unchanged, skipped | {time.time() - t_:.1f} s", flush=True)
            continue
        with open(outp, "a") as fh:
            fh.write(json.dumps(row, default=float) + "\n")
        rows.append(row)
        print(f"[{n_}/{len(jobs)}] {label}: {len(row.get('dets', []))} plumes" + (f" (gate {row.get('n_gate')})" if a.product else "") + (f" (+{row['n_extra']} whole)" if row.get("n_extra") else "") + (f", {row['reused']} reused" if row.get("reused") else "") + (f", {row['n_az_fixed']} azimuths corrected" if row.get("n_az_fixed") else "") +
              (f", official {row['n_official']}: detected {row['n_official_detected']}, correct {row['n_det_correct']}" if off else "") + f" | {row.get('secs')} s" +
              (f" | ERROR {row['error']}" if "error" in row else ""), flush=True)
    if not a.product:
        rows = [json.loads(l) for l in open(outp) if l.strip()]
        for t in (a.tau, 0.3, 0.5, 0.7):
            A.auto_summary(rows, tau_min=t)


if __name__ == "__main__":
    main()
