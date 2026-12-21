#!/usr/bin/env python3
"""Candidate plume polygons from fire points (detection, physics + external data), and their features.

For every active fire of the block (MODIS Terra within +-60 min of the MISR block time; Aqua +-3 h if none):
  prompts  = the fire point alone + 8 directions x 3 corridor scales (box + interior point)
  SAM      = ViT-B on the An true colour, in four column-wise crops of the block (near-native resolution),
             all prompts of a crop predicted in one batched call; each prompt gives 3 masks
  masks    -> largest component, clipped to its box, 4x4 max-pooled to 1.1 km, contour -> polygon (275 m)
  features = SAM score, area, shape, fire position, crop-trained U-Net (tight crop around the polygon: mean, low
             tenth inside, ring outside, solidity), the block's coarse stereo scan (fraction of elevated scan points
             inside), and for the top candidates the MINX replica zero-wind physics
"""
import sys
from pathlib import Path

import cv2
import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402
sys.path.insert(0, str(PATHS.PROJECT / "scripts"))
import autochain as A  # noqa: E402
import minxrep  # noqa: E402
import firepoints as F  # noqa: E402

STEP = 16
DIRS = tuple(range(0, 360, 45))
SCALES = ((12, 2.5), (25, 5), (45, 9))        # corridor length / half-width, km
AREA = (10.0, 5000.0)                         # km2
KINDS = ("point", "box12", "box25", "box45")  # prompt kinds (one-hot features)
CHEAP_TOP = 30                                # candidates given the physics verifier
CROPS = [(0, 512, max(0, c0 - 60), min(2048, c0 + 512 + 60)) for c0 in range(0, 2048, 512)]


def block_fires(f, geo, t_block_min, sat="Terra", win_min=60, prefilter_deg=None):
    """Fires of one satellite within +-win_min minutes of the block that fall in the block (275 m block coordinates, a margin of
    40 samples and 40 lines), strongest first.
    prefilter_deg: the rule of every product up to 2026-12-20 (3.0) -- before the block test, fires farther than this many degrees
    in longitude or in latitude from the mean position of the block are dropped.  A block is about 560 km wide, i.e. more than
    6 degrees of longitude beyond 45 degrees latitude, so the rule lost the fires near the cross-track edges of such blocks (about
    15 % of the library and neighbour blocks get a different fire list without it; in some the list had been empty).  Off by
    default since 2026-12-21; pass 3.0 only to reproduce the archived products (auto_rcnn.py --fire-prefilter 3.0)."""
    sub = f[(f["sat"].str.contains(sat)) & (np.abs(f["t"].to_numpy() - t_block_min) <= win_min)]
    if len(sub) == 0:
        return []
    if prefilter_deg is not None:
        sub = F.near(sub, float(np.nanmean(geo.lon)), float(np.nanmean(geo.lat)), prefilter_deg)
        if len(sub) == 0:
            return []
    s, l = geo.to_block(sub["lon"].to_numpy(), sub["lat"].to_numpy())
    keep = (s > -40) & (s < 2088) & (l > -40) & (l < 552)
    return sorted([dict(s=float(a), l=float(b), frp=float(c), conf=float(d)) for a, b, c, d in
                   zip(s[keep], l[keep], sub["frp"].to_numpy()[keep], sub["conf"].to_numpy()[keep])], key=lambda q: -q["frp"])


def dedupe(fires, km=2.0):
    keep = []
    for q in fires:
        if all(np.hypot(q["s"] - k["s"], q["l"] - k["l"]) * 0.275 > km for k in keep):
            keep.append(q)
    return keep


def corridor_box(fire, u, len_km, half_km, up=0.2, pad=10.0):
    """Axis-aligned box (x0, y0, x1, y1) around the corridor from up*len upwind of the fire to len downwind."""
    v = np.array([-u[1], u[0]]); c = np.array([fire["s"], fire["l"]])
    L, hw = len_km * 1000 / 275, half_km * 1000 / 275
    q = np.array([c - up * L * u - hw * v, c - up * L * u + hw * v, c + L * u - hw * v, c + L * u + hw * v])
    return (float(max(q[:, 0].min() - pad, 0)), float(max(q[:, 1].min() - pad, 0)), float(min(q[:, 0].max() + pad, 2047)), float(min(q[:, 1].max() + pad, 511)))


PX_KM2 = 0.275 * 0.275


def sam_prompts(bands, prompts, chunk=48):
    """prompts: list of dicts with 'box' (x0, y0, x1, y1 at 275 m: the crop and, unless 'point_only', the box
    prompt) and 'point' ((x, y) or None; with a box it is an interior point prompt, with 'point_only' the
    only prompt).  -> list (same order) of lists of (verts, ys, xs, score) per prompt and mask: vertices
    (n, 2) at 275 m, the 1.1 km cells of the polygon (block grid), SAM's predicted IoU.  Box masks are
    clipped to their box; masks outside AREA are dropped early.  (SAM's batched call needs batched points
    with batched boxes, so every box prompt carries its fire point.)"""
    import torch
    pred = A.sam_predictor()
    out = [[] for _ in prompts]
    boxes = np.array([p["box"] for p in prompts], float)
    for mode in ("box", "point"):
        ids = [i for i, p in enumerate(prompts) if bool(p.get("point_only")) == (mode == "point")]
        for (R0, R1, C0, C1) in CROPS:                         # crops are multiples of 4 px: the 1.1 km grid aligns with the block's
            idx = [i for i in ids if boxes[i, 0] < C1 and boxes[i, 2] > C0 and boxes[i, 1] < R1 and boxes[i, 3] > R0]
            if not idx:
                continue
            rgb = np.stack([A.O.stretch(b[R0:R1, C0:C1]) for b in bands], -1)
            pred.set_image(np.ascontiguousarray(rgb))
            H, W = R1 - R0, C1 - C0
            for k0 in range(0, len(idx), chunk):
                sub = idx[k0:k0 + chunk]
                bx = boxes[sub].copy()
                bx[:, [0, 2]] = np.clip(bx[:, [0, 2]] - C0, 0, W - 1); bx[:, [1, 3]] = np.clip(bx[:, [1, 3]] - R0, 0, H - 1)
                pts = np.array([[(prompts[i]["point"][0] if prompts[i].get("point") is not None else (boxes[i, 0] + boxes[i, 2]) / 2) - C0,
                                  (prompts[i]["point"][1] if prompts[i].get("point") is not None else (boxes[i, 1] + boxes[i, 3]) / 2) - R0] for i in sub], float)
                dev = pred.device; T = pred.transform                    # batched prompts go through predict_torch
                pts_t = T.apply_coords_torch(torch.as_tensor(pts[:, None, :], dtype=torch.float, device=dev), pred.original_size)
                lab_t = torch.ones((len(sub), 1), dtype=torch.int, device=dev)
                box_t = T.apply_boxes_torch(torch.as_tensor(bx, dtype=torch.float, device=dev), pred.original_size) if mode == "box" else None
                with torch.inference_mode():
                    masks, scores, _ = pred.predict_torch(pts_t, lab_t, box_t, None, multimask_output=True, return_logits=True)
                    scores = scores.detach().cpu().numpy()
                    masks = (masks.detach().cpu().numpy() > 0.0).astype(np.uint8)
                for j, i in enumerate(sub):
                    for c in range(masks.shape[1]):
                        m = masks[j, c]
                        if mode == "box":                          # keep only the part inside the prompt box
                            x0, y0, x1, y1 = bx[j]
                            m[:int(y0), :] = 0; m[int(y1) + 1:, :] = 0; m[:, :int(x0)] = 0; m[:, int(x1) + 1:] = 0
                        area = int(m.sum()) * PX_KM2
                        if not (AREA[0] * 0.7 <= area <= AREA[1] * 1.5):
                            continue
                        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
                        if n > 1:
                            m = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
                        grid = m.reshape(H // 4, 4, W // 4, 4).max(axis=(1, 3))
                        if grid.sum() * 1.21 < AREA[0] * 0.7:
                            continue
                        cnts, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if not cnts:
                            continue
                        cc = max(cnts, key=cv2.contourArea).reshape(-1, 1, 2)
                        if cv2.contourArea(cc) < 2:
                            continue
                        eps = 1.0
                        while True:
                            approx = cv2.approxPolyDP(cc, eps, True).reshape(-1, 2)
                            if len(approx) <= 48 or eps > 50:
                                break
                            eps *= 1.3
                        gy, gx = np.where(grid > 0)
                        out[i].append((np.clip((approx.astype(np.float32) + 0.5) * 4 + [C0, R0], [0, 0], [2047, 511]), gy + R0 // 4, gx + C0 // 4, float(scores[j, c])))
    return out


def _polygonise(m, R0, C0):
    """One binary crop mask -> (verts at 275 m, 1.1 km cells ys / xs): largest component, 4x4 max-pool, contour."""
    H, W = m.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    if n > 1:
        m = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    grid = m.reshape(H // 4, 4, W // 4, 4).max(axis=(1, 3))
    cnts, _ = cv2.findContours(grid.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cc = max(cnts, key=cv2.contourArea).reshape(-1, 1, 2)
    if cv2.contourArea(cc) < 2:
        return None
    eps = 1.0
    while True:
        approx = cv2.approxPolyDP(cc, eps, True).reshape(-1, 2)
        if len(approx) <= 48 or eps > 50:
            break
        eps *= 1.3
    gy, gx = np.where(grid > 0)
    return (np.clip((approx.astype(np.float32) + 0.5) * 4 + [C0, R0], [0, 0], [2047, 511]), gy + R0 // 4, gx + C0 // 4)


def sam_amg(bands, points_per_side=20, pred_iou=0.75, stability=0.85):
    """SAM's automatic mask generator on the four crops: every object-like region of the block (no prompt).
    -> list of (verts, ys, xs, predicted IoU, stability score) within AREA."""
    import torch
    if "amg" not in A._MODELS:
        from segment_anything import SamAutomaticMaskGenerator
        A._MODELS["amg"] = SamAutomaticMaskGenerator(A.sam_predictor().model, points_per_side=points_per_side, pred_iou_thresh=pred_iou,
                                                     stability_score_thresh=stability, min_mask_region_area=16, box_nms_thresh=0.7)
    out = []
    for (R0, R1, C0, C1) in CROPS:
        rgb = np.stack([A.O.stretch(b[R0:R1, C0:C1]) for b in bands], -1)
        with torch.inference_mode():
            masks = A._MODELS["amg"].generate(np.ascontiguousarray(rgb))
        for m in masks:
            area = float(m["area"]) * PX_KM2
            if not (AREA[0] <= area <= AREA[1]):
                continue
            r = _polygonise(m["segmentation"], R0, C0)
            if r is not None and len(r[1]) * 1.21 >= AREA[0]:
                out.append(r + (float(m["predicted_iou"]), float(m["stability_score"])))
    return out


def unet_windows(st, wins, bs=64):
    """Batched crop-trained U-Net: wins = [(r0, c0, h, w) at 1.1 km] -> list of prob arrays (h, w) per window."""
    import torch
    from train_seg_9cam import normalize, make_unet
    if "unet" not in A._MODELS:
        sd = torch.load(A.UNET_CKPT, map_location="cpu", weights_only=True)
        first = next(iter(sd.values()))
        model = make_unet(first.shape[1], base=first.shape[0]); model.load_state_dict(sd)
        A._MODELS["unet"] = model.to(A.device()).eval()
    ok = np.isfinite(st)
    xs, meta = [], []
    for (r0, c0, h, w) in wins:
        r0, c0 = max(r0, 0), max(c0, 0); h, w = min(h, A.NROW - r0), min(w, A.NCOL - c0)
        v = ok[:, r0:r0 + h, c0:c0 + w].astype(np.float32)
        x = np.zeros((18, 128, 128), np.float32); R0, C0 = (128 - h) // 2, (128 - w) // 2
        x[:9, R0:R0 + h, C0:C0 + w] = normalize(st[:, r0:r0 + h, c0:c0 + w], v); x[9:, R0:R0 + h, C0:C0 + w] = v
        xs.append(x); meta.append((R0, C0, h, w))
    probs = []
    with torch.inference_mode():
        for k0 in range(0, len(xs), bs):
            p = torch.sigmoid(A._MODELS["unet"](torch.from_numpy(np.stack(xs[k0:k0 + bs])).to(A.device()))).float().cpu().numpy()
            for j, (R0, C0, h, w) in enumerate(meta[k0:k0 + bs]):
                probs.append(p[j, R0:R0 + h, C0:C0 + w])
    return probs


def physics(orbit, blk, verts, geo, n=20):
    """MINX replica zero-wind heights on a subsample of the MINX grid inside the polygon."""
    pts = A.grid_points(verts)
    if len(pts) == 0:
        return dict(n_pts=0)
    if len(pts) > n:
        pts = pts[np.linspace(0, len(pts) - 1, n).round().astype(int)]
    f = A.OUT / "_candgen_tmp" / f"Plumes_O{orbit}-B0{blk}-SPNB01.txt"
    f.parent.mkdir(parents=True, exist_ok=True)
    A.write_minx_file(f, orbit, blk, verts, None, pts, geo)
    try:
        out, _s = minxrep.run(f"O{orbit}-B0{blk}", band="Blue", cams="ABC", geom="gp", tag="cand", ref=str(f), nowind=True)
    except Exception:                                      # undefined camera geometry: no physics for this candidate
        return dict(n_pts=0, elev_frac=None)
    h0 = np.array([np.nan if o["h0"] is None else o["h0"] for o in out], float)
    ok = np.isfinite(h0)
    return dict(n_pts=len(out), elev_frac=float(ok.mean()), h0_med=float(np.nanmedian(h0)) if ok.any() else None,
                h0_mad=float(np.nanmedian(np.abs(h0[ok] - np.nanmedian(h0[ok])))) if ok.sum() > 2 else None,
                cams=float(np.median([o["n_cam"] for o in out])), pass1=float(np.mean([v == 0 for o in out for v in o["codes"].values()])))


def plume_time_min(header, res):
    import datetime as dtm
    d = dtm.date.fromisoformat(header["Date acquired"].strip())
    return (d - dtm.date(1970, 1, 1)).days * 1440.0 + F.misr_time_minutes(header["UTC time"].strip(), np.median(res[:, 5]))


def candidates(orbit, blk, geo, fires, t_block, bands=None, st=None, h0=None, max_fires=30, points=True, amg=False):
    """All candidates of a block with their appearance features (physics added by `verify`).
    Prompts per fire: its own point (3 masks) + 8 directions x 3 corridor scales (box + interior point);
    amg=True adds SAM's unprompted masks of the block."""
    import contextlib, io
    if bands is None:
        bands = A.an_bands(orbit, blk)
    if st is None:
        st = A.blue_stack(orbit, blk)
    fires = dedupe(fires)[:max_fires]
    prompts = []
    for q in fires:
        if points:                                   # the fire point alone: small masks at the source
            prompts.append(dict(box=(q["s"] - 250, q["l"] - 250, q["s"] + 250, q["l"] + 250), point=(q["s"], q["l"]), point_only=True, fire=q, kind="point"))
        for az in DIRS:
            ds, dl = geo.to_px(q["s"], q["l"], np.sin(np.radians(az)), np.cos(np.radians(az)))
            u = np.array([ds, dl], float); u /= np.hypot(*u)
            for (L, hw) in SCALES:
                prompts.append(dict(box=corridor_box(q, u, L, hw), point=(q["s"], q["l"]), point_only=False, fire=q, kind=f"box{L}"))
    masks = sam_prompts(bands, prompts)
    if amg and fires:                                        # SAM's unprompted masks: one pseudo-prompt per region, fire = the nearest one
        for (verts, ys, xs, score, stab) in sam_amg(bands, **(amg if isinstance(amg, dict) else {})):
            cx, cy = float(verts[:, 0].mean()), float(verts[:, 1].mean())
            q = min(fires, key=lambda q: np.hypot(q["s"] - cx, q["l"] - cy))
            prompts.append(dict(fire=q, kind="amg", stability=stab)); masks.append([(verts, ys, xs, score)])
    el = np.isfinite(h0[::STEP, ::STEP]) if h0 is not None else None
    raw = []
    for i, outs in enumerate(masks):
        q = prompts[i]["fire"]
        for (verts, ys, xs, score) in outs:
            area = float(len(ys)) * 1.21
            if not (AREA[0] <= area <= AREA[1]):
                continue
            rel = np.stack([(xs + 0.5) * 4 - q["s"], (ys + 0.5) * 4 - q["l"]], 1)
            # principal axis of the polygon cells (through the fire): elongation and one-sidedness
            cov = rel.T @ rel / len(rel)
            w_, vec = np.linalg.eigh(cov); axis = vec[:, 1]
            proj = rel @ axis
            raw.append(dict(fire_s=q["s"], fire_l=q["l"], frp=q["frp"], kind=prompts[i]["kind"], sam=round(score, 3), area=area,
                            elong=float(np.sqrt(w_[1] / max(w_[0], 1e-6))), onesided=float(max((proj >= 0).mean(), (proj <= 0).mean())),
                            length=float(np.ptp(proj) * 0.275), width=float(area / max(np.ptp(proj) * 0.275, 1.0)), n_cells=len(xs),
                            fire_dist=float(-cv2.pointPolygonTest(verts.reshape(-1, 1, 2).astype(np.float32), (q["s"], q["l"]), True) * 0.275),
                            elev_scan=float(el[ys // 4, xs // 4].mean()) if el is not None else None, iou_off=None, verts=verts, ys=ys, xs=xs))
    # dedupe near-identical polygons (IoU > 0.5) by bbox prefilter
    raw.sort(key=lambda c: -c["area"])
    keep = []
    for c in raw:
        v = c["verts"]
        dup = False
        for k in keep:
            kv = k["verts"]
            if (v[:, 0].min() > kv[:, 0].max() or kv[:, 0].min() > v[:, 0].max() or v[:, 1].min() > kv[:, 1].max() or kv[:, 1].min() > v[:, 1].max()):
                continue
            if A.poly_iou(v, kv) > 0.5:
                dup = True; break
        if not dup:
            keep.append(c)
    # U-Net in tight crops
    wins = [window_of(c) for c in keep]
    probs = unet_windows(st, wins)
    for c, (r0, c0, h, w), p in zip(keep, wins, probs):
        h, w = p.shape                                          # the window is clamped to the block inside unet_windows
        yy, xx = c["ys"] - r0, c["xs"] - c0
        inr = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        gm = np.zeros((h, w), bool); gm[yy[inr], xx[inr]] = True
        um = p >= 0.5
        c.update(extra_appearance(p, gm))
        c["smoke"] = float(np.nanmean(p[gm])) if gm.any() else 0.0
        c["smoke_out"] = float(np.nanmean(p[~gm])) if (~gm).any() else 0.0
        c["agree"] = float((um & gm).sum() / max((um | gm).sum(), 1))
        c["unet_frac"] = float(um.mean())
    for c in keep:
        cont = c["verts"].reshape(-1, 1, 2).astype(np.float32)
        c["n_fires_in"] = int(sum(cv2.pointPolygonTest(cont, (f["s"], f["l"]), False) >= 0 for f in fires))
    return keep


def window_of(c):
    """U-Net window around a candidate's cells (1.1 km): 32 cells margin, at most 128 x 128."""
    return (max(int(c["ys"].min()) - 32, 0), max(int(c["xs"].min()) - 32, 0), min(int(np.ptp(c["ys"])) + 65, 128), min(int(np.ptp(c["xs"])) + 65, 128))


def extra_appearance(p, gm):
    """Beyond the mean smoke probability inside: its low tenth (a merged non-smoke part), the mean probability
    in the 3-cell ring just outside (smoke continuing past the boundary = a piece of a larger plume), and the
    solidity (area / convex-hull area)."""
    ring = cv2.dilate(gm.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~gm
    hull = cv2.convexHull(np.argwhere(gm).astype(np.int32)[:, ::-1]) if gm.any() else None
    hull_area = cv2.contourArea(hull) if hull is not None and len(hull) >= 3 else 0.0
    return dict(smoke_p10=float(np.nanpercentile(p[gm], 10)) if gm.any() else np.nan,
                ring_smoke=float(np.nanmean(p[ring])) if ring.any() else np.nan,
                solidity=float(gm.sum() / hull_area) if hull_area > 0 else np.nan)


def cheap_score(c):
    a = c["area"]
    plaus = 1.0 if 100 <= a <= 2000 else (0.5 if 50 <= a < 100 or 2000 < a <= 3500 else 0.2)
    return c["smoke"] * plaus


def verify(orbit, blk, geo, cands, top=CHEAP_TOP, n=40):
    """Add the physics features to the `top` candidates by cheap score."""
    import contextlib, io
    for c in sorted(cands, key=cheap_score, reverse=True)[:top]:
        with contextlib.redirect_stdout(io.StringIO()):
            c.update(physics(orbit, blk, c["verts"], geo, n))
    return cands


def label(cands, polys):
    """IoU with each official polygon of the block (list of (n,5) arrays); 'iou_off' = the maximum."""
    for c in cands:
        c["iou_off"] = max([A.iou_grid(c["verts"], p)[0] for p in polys], default=0.0)
    return cands
