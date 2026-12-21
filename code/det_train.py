#!/usr/bin/env python3
"""Train the dedicated plume detector (torchvision Mask R-CNN R50-FPN, one class) on official digitisings.

Each training sample is a 512 x 512 window (275 m) of a block with every official polygon of that block that
lies mostly inside the window.  Validation: whole-block inference on a fixed subset of the validation blocks,
scored like chain v2 (official plumes detected / detections correct at IoU > 0.3); the checkpoint with the best
F1 over score thresholds is kept.

usage: python det_train.py [--iters 3000] [--bs 8] [--lr 0.005] [--val-every 500] [--out det_rcnn_best.pt] [--resume last.pt]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402
import det_lib as D  # noqa: E402
import autochain as A  # noqa: E402

THR = (0.2, 0.35, 0.5, 0.65, 0.8)


def officials_of(row):
    """The block's distinct official plumes as 1.1 km masks (what chain v2 scores against)."""
    out = []
    for p in row["plumes"]:
        g = np.zeros((A.NROW, A.NCOL), np.uint8); cv2.fillPoly(g, [np.round(np.array(p["poly"]) / A.BAND).astype(np.int32)], 1)
        out.append(dict(g=g))
    return out


@torch.inference_mode()
def evaluate(model, rows, verbose=True, name="val", channels="rgb", half=False):
    tot = {t: dict(official=0, detected=0, detections=0, correct=0) for t in THR}
    ious = []
    for r in rows:
        img, par = D.load_block(r["orbit"], r["blk"], channels)
        img = np.ascontiguousarray(img)
        dets = D.detect_block(model, img, par, score_thr=min(THR), half=half)
        offs = officials_of(r)
        for t in THR:
            c = D.score_block(dets, offs, t)
            for k in c:
                tot[t][k] += c[k]
        ious += [d["iou_off"] for d in dets if d["score"] >= 0.5]
    best = None
    for t in THR:
        c = tot[t]; P = c["correct"] / max(c["detections"], 1); R = c["detected"] / max(c["official"], 1)
        f1 = 2 * P * R / max(P + R, 1e-9)
        if verbose:
            print(f"   {name} score > {t:.2f}: official {c['official']}, detected {c['detected']} ({100 * R:.0f}%) | detections {c['detections']}, correct {c['correct']} ({100 * P:.0f}%) | F1 {f1:.3f}", flush=True)
        if best is None or f1 > best[0]:
            best = (f1, t, R, P)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=3000); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--val-every", type=int, default=500); ap.add_argument("--val-blocks", type=int, default=120)
    ap.add_argument("--out", default=str(PATHS.WEIGHTS / "det_rcnn_best.pt")); ap.add_argument("--resume", default=None)
    ap.add_argument("--init", default=None, help="start from this checkpoint (e.g. the RGB model) with a new input channel set")
    ap.add_argument("--channels", default="rgb", choices=("rgb", "rgbpar", "rgbst"))
    ap.add_argument("--half-prob", type=float, default=0.0, help="share of training samples at half resolution (whole-block pass at inference)")
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--index", default=None, help="label index (default det/blocks.jsonl; det_build_pts.py writes blocks_pts.jsonl)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    free, total = torch.cuda.mem_get_info()
    print(f"GPU free {free / 2**30:.1f} of {total / 2**30:.1f} GB", flush=True)
    if a.index:
        D.INDEX = Path(a.index)
    train_rows = [r for r in D.load_index("train") if D.has_channel(r["orbit"], r["blk"], a.channels)]
    if a.limit_train:
        train_rows = train_rows[:a.limit_train]
    val_rows = [r for r in D.load_index("val") if D.has_channel(r["orbit"], r["blk"], a.channels)]
    rng = np.random.default_rng(0); val_rows = [val_rows[i] for i in rng.choice(len(val_rows), min(a.val_blocks, len(val_rows)), replace=False)]
    print(f"train blocks {len(train_rows)} (plumes {sum(len(r['plumes']) for r in train_rows)}), val blocks {len(val_rows)} (plumes {sum(len(r['plumes']) for r in val_rows)}), channels {a.channels}", flush=True)
    in_chans = D.NCHAN[a.channels]
    model, _ = (D.load_checkpoint(a.resume or a.init, dev, in_chans) if (a.resume or a.init) else (D.make_model(dev, in_chans=in_chans), None))
    if a.resume or a.init:
        print(f"initialised from {a.resume or a.init}", flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=5e-4)
    def lr_lambda(it):                                       # linear warmup, then cosine
        w = 500
        if it < w:
            return it / w
        return 0.5 * (1 + np.cos(np.pi * min(it, a.iters) / a.iters)) * 0.9 + 0.1
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ds = D.TileDataset(train_rows, seed=1, channels=a.channels, half_prob=a.half_prob)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, collate_fn=D.collate, drop_last=True, persistent_workers=True)
    best, hist = -1.0, []
    # the running checkpoint beside the best one.  Until 12-03 this was a.out.replace("_best.pt", "_last.pt"), which
    # leaves names such as det_rcnn_best_v2.pt untouched: the running save at every validation then overwrote the
    # best file, so det_rcnn_best_v2.pt and _v3.pt hold the weights of the last step (16,000), not of the best one.
    last = str(Path(a.out).with_name(Path(a.out).stem + "_last" + Path(a.out).suffix))
    t0 = time.time(); it = 0
    model.train()
    while it < a.iters:
        for imgs, targets in dl:
            if it >= a.iters:
                break
            imgs = [x.to(dev, non_blocking=True) for x in imgs]
            targets = [{k: v.to(dev, non_blocking=True) for k, v in t.items()} for t in targets]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses = model(imgs, targets)
            loss = sum(losses.values())
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step(); sched.step(); it += 1
            if it % 50 == 0:
                print(f"[{it}/{a.iters}] loss {loss.item():.3f} " + " ".join(f"{k.split('_')[0]} {v.item():.3f}" for k, v in losses.items()) + f" | lr {sched.get_last_lr()[0]:.4f} | {time.time() - t0:.0f} s | mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
            if it % a.val_every == 0 or it == a.iters:
                f1, t, R, P = evaluate(model, val_rows, channels=a.channels, half=a.half_prob > 0)
                torch.cuda.empty_cache()                    # shared GPU: give back what the validation pass reserved
                hist.append(dict(it=it, f1=f1, tau=t, recall=R, precision=P))
                print(f"== val at {it}: best F1 {f1:.3f} at score > {t:.2f} (recall {R:.2f}, precision {P:.2f})", flush=True)
                torch.save(dict(model=model.state_dict(), it=it, hist=hist, channels=a.channels, half=a.half_prob > 0), last)
                if f1 > best:
                    best = f1
                    torch.save(dict(model=model.state_dict(), it=it, hist=hist, channels=a.channels, half=a.half_prob > 0, val=dict(f1=f1, tau=t, recall=R, precision=P)), a.out)
                    print(f"   saved {a.out}", flush=True)
                model.train()
    print(f"done: best val F1 {best:.3f}; {a.out}", flush=True)


if __name__ == "__main__":
    main()
