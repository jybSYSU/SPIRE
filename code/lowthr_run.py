#!/usr/bin/env python3
"""Detections of every block of a list at several score thresholds, with the production rules unchanged
(det_lib.detect_block: NMS 0.3 with the inside rule, at most 30, containment exception 0.8/1.5): only the score
threshold differs between the thresholds of one block.  The network runs once per tile; its proposals above --keep
are binarised once (mask > 0.5, what detect_block thresholds anyway) and served to every threshold.
One JSON line per block: orbit, blk, det[thr] = [{s: score, v: polygon vertices (x = sample, y = line) at 275 m,
n: 1 when rescued by the containment exception, c: ranks it holds, p: ranks of the wholes it is part of}].
usage: python lowthr_run.py --blocks results_auto/all_blocks.txt --out results_auto/lowthr_v2.jsonl [--thr 0.5,0.4,0.3] [--limit 60]"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402
import det_lib as D  # noqa: E402


class Tiles:
    """Stands in for the network inside detect_block: the first call forwards the tiles, the later ones reuse them."""
    def __init__(self, model, keep):
        self.model, self.keep, self.store, self.i = model, keep, [], 0

    def reset(self):                                     # a new block: forget the tiles of the previous one
        self.store, self.i = [], 0

    def parameters(self):                        # detect_block asks the model for its device and eval() mode
        return self.model.parameters()

    def eval(self):
        return self

    def __call__(self, imgs):
        if self.i >= len(self.store):
            with torch.inference_mode():
                out = self.model(imgs)[0]
            k = out["scores"] > self.keep
            self.store.append(dict(scores=out["scores"][k], boxes=out["boxes"][k], masks=(out["masks"][k] > 0.5).to(torch.uint8)))
        out = self.store[self.i]
        self.i += 1
        return [out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(PATHS.WEIGHTS / "det_rcnn_best_v2.pt"))
    ap.add_argument("--blocks", default=str(PATHS.OUT / "all_blocks.txt"))
    ap.add_argument("--thr", default="0.5,0.4,0.3"); ap.add_argument("--keep", type=float, default=0.3, help="proposals below this score are not kept")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--out", default=str(PATHS.OUT / "lowthr_v2.jsonl"))
    a = ap.parse_args()
    thr = [float(t) for t in a.thr.split(",")]
    blocks = [(o, int(b)) for o, b in (l.split() for l in open(a.blocks) if l.strip())][:a.limit or None]
    free, total = torch.cuda.mem_get_info()
    print(f"GPU free {free / 2**30:.1f} of {total / 2**30:.1f} GB | {len(blocks)} blocks | thresholds {thr} | model {a.model}", flush=True)
    model, ck = D.load_checkpoint(a.model, torch.device("cuda")); model.eval()
    tiles = Tiles(model, a.keep)
    contain = (0.8, 1.5)
    t0, nerr, n = time.time(), 0, 0
    with open(a.out, "w") as fh:
        for k, (orbit, blk) in enumerate(blocks, 1):
            try:
                img = np.ascontiguousarray(D.image_of(orbit, blk))
                row = dict(orbit=orbit, blk=blk, det={})
                for t in thr:
                    tiles.reset()
                    with torch.inference_mode():
                        dets = D.detect_block(tiles, img, None, score_thr=t, contain=contain)
                    row["det"][f"{t:g}"] = [dict(s=round(float(d["score"]), 4), v=np.round(d["verts"].astype(float), 1).tolist(), n=int(d.get("nms") == "containment"),
                                                c=[int(r) for r in d.get("contains", [])], p=[int(r) for r in d.get("part_of", [])]) for d in dets]
                    n += len(dets)
            except Exception as e:
                print("error", orbit, blk, repr(e)[:120], flush=True); nerr += 1; continue
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
            if k % 500 == 0:
                torch.cuda.empty_cache()                                # shared GPU: give back the reserved blocks
                fh.flush()
                print(f"[{k}/{len(blocks)}] {n} detections, {nerr} errors, {time.time() - t0:.0f} s", flush=True)
    print(f"wrote {a.out}: {len(blocks) - nerr} blocks, {nerr} errors, {n} detections over {len(thr)} thresholds, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
