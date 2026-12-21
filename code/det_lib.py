#!/usr/bin/env python3
"""Shared pieces of the dedicated plume detector (instance segmentation on MISR blocks, trained on the official
digitisings by det_train.py): the tile dataset, whole-block inference, and the block-level scoring used for
chain v2 (recall / precision at IoU > 0.3 against every official plume of the block)."""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402
import autochain as A  # noqa: E402

DET = PATHS.CHAIN_HOME / "det"
TILE, STRIDE = 512, 320                                   # 275 m pixels; a block is 2048 x 512
OFFSETS = sorted(set(range(0, A.NCOL * A.BAND - TILE + 1, STRIDE)) | {A.NCOL * A.BAND - TILE})   # always covers the last column
TRAIN_OFFSETS = OFFSETS + list(range(36, A.NCOL * A.BAND - TILE + 1, 73))     # training: more random window positions
MEAN, STD = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])


INDEX = DET / "blocks.jsonl"                                     # label index (det_build.py); det_build_pts.py writes blocks_pts.jsonl


def load_index(split=None, path=None):
    rows = []
    for l in open(path or INDEX):                            # the last line may still be being written
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        if "error" not in r and (split is None or r["split"] == split):
            rows.append(r)
    return rows


def image_of(orbit, blk, cache=False):
    """An true colour of a block (512, 2048, 3) uint8 at 275 m: the dataset file if the block is in the library
    dataset, else built from L1B2 on the fly (same stretch as det_build; cached to det/rgb when cache=True)."""
    f = DET / "rgb" / f"O{orbit}_B{blk:03d}.npy"
    if f.exists():
        return np.load(f, mmap_mode="r")
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        bands = A.an_bands(orbit, blk)
    rgb = np.stack([A.O.stretch(b) for b in bands], -1).astype(np.uint8)
    if cache:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp.npy"); np.save(tmp, rgb); tmp.replace(f)
    return rgb


NCHAN = dict(rgb=3, rgbpar=6, rgbst=4)


def has_channel(orbit, blk, channels):
    """Whether a block's extra input channel has been built (parallax: whole library; stereo scan: a subset)."""
    if channels == "rgb":
        return True
    return (DET / ("parallax" if channels == "rgbpar" else "scan") / f"O{orbit}_B{blk:03d}.npy").exists()


def load_block(orbit, blk, channels="rgb"):
    """rgb -> (uint8 (512, 2048, 3), None); rgbpar -> the same plus the multi-view channel (det_build_parallax)
    as float32 (512, 2048, 3) scaled to roughly unit spread (stored int8 = 127 * clip(hp / 0.25)); rgbst -> plus
    the coarse stereo scan (det_build_scan: zero-wind heights in km on a 4.4 km grid, -1 = not elevated)."""
    rgb = image_of(orbit, blk)
    if channels == "rgbpar":
        return rgb, np.load(DET / "parallax" / f"O{orbit}_B{blk:03d}.npy").astype(np.float32) * (2.0 / 127)
    if channels == "rgbst":
        g = np.load(DET / "scan" / f"O{orbit}_B{blk:03d}.npy").astype(np.float32)
        return rgb, cv2.resize(g, (2048, 512), interpolation=cv2.INTER_NEAREST)[:, :, None] * 0.25
    return rgb, None


def normalize_tile(x, par=None):
    """x: RGB float (3, h, w) in [0, 1] -> ImageNet-normalised, extra channels (h, w, k) appended, then the model's
    own input normalisation (GeneralizedRCNNTransform, ImageNet mean/std) folded in: the RGB checkpoints were trained
    with both applied, so this reproduces their input exactly for any channel count."""
    x = (x - MEAN[:, None, None]) / STD[:, None, None]
    if par is not None:
        x = torch.cat([x, torch.from_numpy(np.ascontiguousarray(par)).permute(2, 0, 1).float()], 0)
    mean = MEAN.repeat((x.shape[0] + 2) // 3)[:x.shape[0]]; std = STD.repeat((x.shape[0] + 2) // 3)[:x.shape[0]]
    return (x - mean[:, None, None]) / std[:, None, None]


def normalize(tile_u8, par=None):
    return normalize_tile(torch.from_numpy(np.ascontiguousarray(tile_u8)).permute(2, 0, 1).float() / 255.0, par)


def to_polygon(mask):
    """Binary mask (h, w) at 275 m -> polygon (n, 2) as (samp, line), largest component, simplified."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n > 1:
        mask = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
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
    return approx.astype(np.float32)


class TileDataset(torch.utils.data.Dataset):
    """Training tiles: a random 512 x 512 window of a block (full height), flips, photometric jitter.  A plume
    is a target when at least `min_frac` of it lies inside the window.  With probability `half_prob` the sample
    is a 1024-px window at half resolution (550 m, zero-padded below) so that plumes longer than a tile are also
    seen whole (the same padding is used by the half-resolution inference pass in detect_block)."""

    def __init__(self, rows, min_frac=0.5, empty_keep=0.5, augment=True, seed=0, channels="rgb", half_prob=0.0):
        self.rows, self.min_frac, self.empty_keep, self.augment, self.channels = rows, min_frac, empty_keep, augment, channels
        self.half_prob = half_prob
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img, par = load_block(r["orbit"], r["blk"], self.channels)
        half = self.augment and self.half_prob > 0 and self.rng.random() < self.half_prob
        if half:
            x0 = self.rng.choice(range(0, A.NCOL * A.BAND - 2 * TILE + 1, 73)); W = 2 * TILE
        else:
            x0 = self.rng.choice(TRAIN_OFFSETS) if self.augment else OFFSETS[i % len(OFFSETS)]; W = TILE
        tile = np.array(img[:, x0:x0 + W]); tpar = par[:, x0:x0 + W] if par is not None else None
        keep = []
        for p in r["plumes"]:
            poly = np.array(p["poly"], np.int32) - [x0, 0]
            m = np.zeros((TILE, W), np.uint8); cv2.fillPoly(m, [poly], 1)
            if int(m.sum()) >= max(16, self.min_frac * p["area_px"]):
                keep.append(m)
        if not keep and self.rng.random() > self.empty_keep and r["plumes"]:
            # not a background-only window this time: centre the window on a random plume of the block instead
            px = np.array(r["plumes"][self.rng.randrange(len(r["plumes"]))]["poly"], float)[:, 0]
            x0 = int(np.clip(self.rng.uniform(px.min() - W + 40, px.max() - 40), 0, A.NCOL * A.BAND - W))
            tile = np.array(img[:, x0:x0 + W]); tpar = par[:, x0:x0 + W] if par is not None else None
            for p_ in r["plumes"]:
                poly = np.array(p_["poly"], np.int32) - [x0, 0]
                m = np.zeros((TILE, W), np.uint8); cv2.fillPoly(m, [poly], 1)
                if int(m.sum()) >= max(16, self.min_frac * p_["area_px"]):
                    keep.append(m)
        x = torch.from_numpy(tile).permute(2, 0, 1).float() / 255.0
        if self.augment:
            if self.rng.random() < 0.5:
                x = torch.flip(x, [2]); keep = [m[:, ::-1].copy() for m in keep]
                if tpar is not None:
                    tpar = tpar[:, ::-1]
            if self.rng.random() < 0.5 and not half:
                x = torch.flip(x, [1]); keep = [m[::-1, :].copy() for m in keep]
                if tpar is not None:
                    tpar = tpar[::-1]
            g, b, c = self.rng.uniform(0.7, 1.4), self.rng.uniform(-0.08, 0.08), self.rng.uniform(0.85, 1.15)
            x = (((x - 0.5) * c + 0.5) * g + b).clamp(0, 1)
        if half:
            x = torch.cat([F.interpolate(x[None], (TILE // 2, TILE), mode="area")[0], torch.zeros(3, TILE // 2, TILE)], 1)
            keep = [np.concatenate([cv2.resize(m.astype(np.float32), (TILE, TILE // 2), interpolation=cv2.INTER_AREA) > 0.5, np.zeros((TILE // 2, TILE), bool)], 0) for m in keep]
            if tpar is not None:
                tpar = np.concatenate([cv2.resize(tpar, (TILE, TILE // 2), interpolation=cv2.INTER_AREA), np.zeros((TILE // 2, TILE, 3), np.float32)], 0)
        x = normalize_tile(x, tpar)
        if keep:
            masks = torch.from_numpy(np.stack(keep)).float()
            boxes = torch.tensor([[float(torch.where(m > 0)[1].min()), float(torch.where(m > 0)[0].min()),
                                   float(torch.where(m > 0)[1].max()) + 1, float(torch.where(m > 0)[0].max()) + 1] for m in masks])
            target = dict(boxes=boxes, labels=torch.ones(len(keep), dtype=torch.int64), masks=masks)
        else:
            target = dict(boxes=torch.zeros((0, 4)), labels=torch.zeros((0,), dtype=torch.int64), masks=torch.zeros((0, TILE, TILE)))
        return x, target


def collate(batch):
    return tuple(list(v) for v in zip(*batch))


def make_model(device, weights="coco", num_classes=2, in_chans=3):
    """Mask R-CNN R50-FPN: COCO-pretrained backbone / FPN / RPN kept, box and mask predictors rebuilt for one class
    ('plume'), as in the torchvision fine-tuning recipe.  in_chans > 3 widens the stem: the extra input channels
    (multi-view parallax) start with zero weights, so the model begins as its RGB version."""
    from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
    m = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1 if weights == "coco" else None,
                              **({} if weights == "coco" else dict(weights_backbone=None)))   # no download when a checkpoint follows
    if num_classes != 91:
        m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, num_classes)
        m.roi_heads.mask_predictor = MaskRCNNPredictor(m.roi_heads.mask_predictor.conv5_mask.in_channels, 256, num_classes)
    if in_chans != 3:
        old = m.backbone.body.conv1
        new = torch.nn.Conv2d(in_chans, old.out_channels, kernel_size=old.kernel_size, stride=old.stride, padding=old.padding, bias=False)
        with torch.no_grad():
            new.weight.zero_(); new.weight[:, :3] = old.weight
        m.backbone.body.conv1 = new
    m.transform.min_size, m.transform.max_size = (TILE,), TILE          # no resizing: 275 m everywhere
    m.transform.image_mean, m.transform.image_std = [0.0] * in_chans, [1.0] * in_chans   # input already normalised (normalize_tile)
    return m.to(device)


def load_checkpoint(path, device, in_chans=3):
    """(model, checkpoint) with the weights of `path`; an RGB checkpoint loaded into a wider model keeps its
    RGB stem weights and zero-pads the extra channels."""
    ck = torch.load(path, map_location=device, weights_only=False)
    model = make_model(device, weights=None, in_chans=in_chans)
    state = dict(ck["model"] if "model" in ck else ck)
    w = state.get("backbone.body.conv1.weight")
    if w is not None and w.shape[1] != in_chans:
        state["backbone.body.conv1.weight"] = torch.cat([w[:, :in_chans], torch.zeros(w.shape[0], max(in_chans - w.shape[1], 0), *w.shape[2:], device=w.device)], 1)
    model.load_state_dict(state)
    return model, ck


@torch.inference_mode()
def tile_offsets(stride=STRIDE):
    return sorted(set(range(0, A.NCOL * A.BAND - TILE + 1, stride)) | {A.NCOL * A.BAND - TILE})


def area_score_ok(score, area_km2, area_tau, area_cut=500.0):
    return score > (area_tau[0] if area_km2 < area_cut else area_tau[1])


def suppress(boxes, scores, iou_thr=0.3, inside_thr=0.9):
    """Greedy non-maximum suppression by score: a detection is removed when its box overlaps a kept one with IoU >
    iou_thr, or lies almost entirely (> inside_thr of its own area) inside a kept box (a piece of a plume seen in
    one tile under a whole-plume detection from the half-resolution pass)."""
    x0, y0, x1, y1 = boxes.T; area = (x1 - x0) * (y1 - y0)
    keep = []
    for i in np.argsort(-scores):
        ok = True
        for j in keep:
            inter = max(0.0, min(x1[i], x1[j]) - max(x0[i], x0[j])) * max(0.0, min(y1[i], y1[j]) - max(y0[i], y0[j]))
            if inter / max(area[i] + area[j] - inter, 1e-6) > iou_thr or inter / max(area[i], 1e-6) > inside_thr:
                ok = False; break
        if ok:
            keep.append(int(i))
    return keep


def containment_extras(kept, cands, box, mask, iou_thr=0.3, inside_thr=0.9, contain=0.8, ratio=1.5, max_extra=10, valid=None, piece_valid=None):
    """The containment exception to non-maximum suppression (E5, 11-29).
    Mask R-CNN often scores a dense piece of a big plume -- the source end, the far end -- higher than its whole
    extent; suppress() then drops the whole-plume proposal (box IoU > 0.3 with the piece).  A suppressed candidate
    is kept after all when every detection whose box overlaps it (the two tests of suppress) is a piece of it:
    at least `contain` of that detection's mask lies inside the candidate's mask, and the candidate's mask is at
    least `ratio` times its area.  "Every detection" = the production detections and the candidates rescued before
    it, so that the copies of one whole plume seen in neighbouring tiles do not all come back (without this the
    rescued copies suppress nothing and 2,236 instead of 620 come back on the 1,096 big-plume blocks).  The
    production detections are never re-examined: purely additive, nothing that suppress() kept is lost.
    kept, cands: item numbers, the candidates in score order; box(k) -> (x0, y0, x1, y1) at 275 m; mask(k) -> bool;
    valid(k) -> the item has a polygon (default all).  piece_valid(candidate, overlapping) can exclude an
    overlapping item from the containment test (default: consider every item).
    Returns [(candidate, [the items it holds: kept or earlier rescued])] in score order, at most max_extra."""
    out, masks = [], {}

    def M(k):
        if k not in masks:
            masks[k] = mask(k)
        return masks[k]

    for i in cands:
        if len(out) >= max_extra:
            break
        x0, y0, x1, y1 = box(i)
        area_i = (x1 - x0) * (y1 - y0)
        mi, aj, hits = None, None, []
        for j in list(kept) + [k for k, _h in out]:
            u0, v0, u1, v1 = box(j)
            inter = max(0.0, min(x1, u1) - max(x0, u0)) * max(0.0, min(y1, v1) - max(y0, v0))
            if not (inter / max(area_i + (u1 - u0) * (v1 - v0) - inter, 1e-6) > iou_thr or inter / max(area_i, 1e-6) > inside_thr):
                continue                                       # suppress() would not have removed i for j
            if piece_valid is not None and not piece_valid(i, j):
                continue
            if mi is None:
                mi, aj = M(i), int(M(i).sum())
            a_j = int(M(j).sum())
            if int((M(j) & mi).sum()) < contain * a_j or aj < ratio * a_j:
                hits = []                                      # an overlapping detection that is not a piece of i: i stays out
                break
            hits.append(j)
        if hits and (valid is None or valid(i)):
            out.append((i, hits))
    return out


@torch.inference_mode()
def detect_block(model, img, par=None, score_thr=0.05, nms_iou=0.3, max_det=30, stride=None, half=False, contain=None, max_extra=10, area_tau=None, area_cut=500.0):
    """All plumes of a block: sliding 512-px tiles -> Mask R-CNN -> suppression across tiles.
    img: uint8 (512, 2048, 3); par: optional extra channels (512, 2048, k) from load_block.
    half=True adds a pass at half resolution (the block at 550 m, zero-padded below, 3 tiles) for plumes longer
    than a tile; its boxes and masks are mapped back to 275 m before the joint suppression.
    contain=(c, r) adds the containment exception (containment_extras): the proposals it rescues come after the
    others, in score order, with nms='containment' and contains=[ranks of the detections they hold]; those get
    part_of=[ranks].  Without it the output is exactly what it was before the exception existed.
    area_tau=(small, large) applies those score thresholds below / above area_cut km2 of polygon area before NMS and containment.
    Returns dicts: score, box (x0, y0, x1, y1 at 275 m), verts (n, 2), ys / xs (1.1 km cells)."""
    dev = next(model.parameters()).device
    model.eval()
    items = []                                              # (score, box at 275 m, x0, tile width at 275 m, mask probabilities)

    def run_tile(tile, extra, x0, w, scale):
        out = model([normalize(tile, extra).to(dev)])[0]
        score_floor = min(area_tau) if area_tau else score_thr
        k = out["scores"] > score_floor
        if not k.any():
            return
        b = out["boxes"][k].float().cpu().numpy() * scale; b[:, [0, 2]] += x0
        p = out["masks"][k][:, 0].float().cpu().numpy()
        for n in range(int(k.sum())):
            if scale != 1:                                 # half-resolution tile: back to 275 m (the lower half is padding)
                q = torch.nn.functional.interpolate(torch.from_numpy(p[n])[None, None], (w, w), mode="bilinear", align_corners=False)[0, 0].numpy()[:w // 2]
            else:
                q = p[n]
            items.append((float(out["scores"][k][n]), b[n], x0, w, q))

    for x0 in (OFFSETS if stride is None else tile_offsets(stride)):
        run_tile(img[:, x0:x0 + TILE], par[:, x0:x0 + TILE] if par is not None else None, x0, TILE, 1)
    if half:
        small = cv2.resize(img, (2 * TILE, TILE // 2), interpolation=cv2.INTER_AREA)
        small = np.concatenate([small, np.zeros((TILE // 2, 2 * TILE, 3), np.uint8)], 0)
        spar = None
        if par is not None:
            spar = np.concatenate([cv2.resize(par, (2 * TILE, TILE // 2), interpolation=cv2.INTER_AREA), np.zeros((TILE // 2, 2 * TILE, par.shape[2]), np.float32)], 0)
        for x0 in (0, TILE // 2, TILE):                   # half-res block is 1024 wide: 3 overlapping tiles
            run_tile(small[:, x0:x0 + TILE], spar[:, x0:x0 + TILE] if spar is not None else None, 2 * x0, 2 * TILE, 2)
    if not items:
        return []
    items.sort(key=lambda t: -t[0])
    boxes, scores = np.stack([t[1] for t in items]), np.array([t[0] for t in items])
    masks = {}
    polygons = {}

    def mask_of(i):
        if i not in masks:
            s_, b_, x0, w, q = items[i]
            masks[i] = np.zeros(img.shape[:2], bool); masks[i][:, x0:x0 + w] = q > 0.5
        return masks[i]

    def polygon_of(i):
        if i not in polygons:
            polygons[i] = to_polygon(mask_of(i).astype(np.uint8))
        return polygons[i]

    def detection(i, **more):
        m = mask_of(i).astype(np.uint8)
        v = polygon_of(i)
        if v is None:
            return None
        g = m.reshape(A.NROW, A.BAND, A.NCOL, A.BAND).max(axis=(1, 3))      # 1.1 km cells (what chain v2 scores on)
        ys, xs = np.where(g > 0)
        return dict(score=items[i][0], box=items[i][1], mask=m, verts=v, ys=ys, xs=xs, **more)

    cands = []
    for i in range(len(items)):
        if area_tau is None:
            cands.append(i)
            continue
        v = polygon_of(i)
        area = abs(cv2.contourArea(v.astype(np.float32))) * 0.075625 if v is not None else 0.0
        if area_score_ok(items[i][0], area, area_tau, area_cut):
            cands.append(i)
    if not cands:
        return []
    dets, kept = [], []                                     # kept: the item number behind every detection
    for j in suppress(boxes[cands], scores[cands], nms_iou)[:max_det]:
        i = cands[j]
        d = detection(i)
        if d is not None:
            dets.append(d); kept.append(i)
    if contain:
        rank_of = {j: n + 1 for n, j in enumerate(kept)}
        for i, hits in containment_extras(kept, [k for k in cands if k not in rank_of], lambda k: boxes[k], mask_of, nms_iou,
                                          contain=float(contain[0]), ratio=float(contain[1]), max_extra=max_extra,
                                          valid=lambda k: polygon_of(k) is not None,
                                          piece_valid=(lambda i, j: items[i][0] <= area_tau[1] or items[j][0] > area_tau[1]) if area_tau else None):
            d = detection(i, nms="containment", contains=[rank_of[j] for j in hits])
            for r in d["contains"]:
                dets[r - 1].setdefault("part_of", []).append(len(dets) + 1)
            rank_of[i] = len(dets) + 1
            dets.append(d)
    return dets


def cand_grid(d):
    g = np.zeros((A.NROW, A.NCOL), np.uint8); g[d["ys"], d["xs"]] = 1
    return g


def score_block(dets, officials, score_thr):
    """Block-level counts at a score threshold: official plumes detected (IoU > 0.3 with a detection, 1.1 km
    grid), detections, detections matching an official plume.  Writes 'iou_off' (best IoU) into each detection."""
    keep = [d for d in dets if d["score"] > score_thr]
    for d in keep:
        g = cand_grid(d)
        d["iou_off"] = max([A.grid_iou(g, o["g"]) for o in officials], default=0.0)
    grids = [cand_grid(d) for d in keep]
    return dict(official=len(officials), detected=int(sum(any(A.grid_iou(g, o["g"]) > 0.3 for g in grids) for o in officials)),
                detections=len(keep), correct=int(sum(d["iou_off"] > 0.3 for d in keep)))
