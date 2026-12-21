#!/usr/bin/env python3
"""One block of a profile-level blind test at full resolution: the true colour unstretched and contrast-stretched,
every lidar profile on the track coloured by what CALIOP saw, and every detection of the chain down to a low score
(the detector runs again on the cached true colour, so weak responses show that the product's threshold leaves out).

usage: python cal_look.py --table results_auto/calipso_blind_chosen_1718_b10.csv --blocks 099197:34,098338:34 [--min-score 0.15]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402
import det_lib as D  # noqa: E402
from cal_gallery import COLOUR, stretch  # noqa: E402

A = PATHS.OUT
RGB = PATHS.CHAIN_HOME / "det/rgb"
MODEL = str(PATHS.WEIGHTS / "det_rcnn_best_v2.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", required=True, help="orbit:blk,orbit:blk"); ap.add_argument("--table", required=True, help="profile table of calipso_blind.py")
    ap.add_argument("--min-score", type=float, default=0.15, help="draw the detector's responses from this score up (the detector itself runs at 0.05)")
    ap.add_argument("--width", type=int, default=2048); ap.add_argument("--out", default=str(A / "cal_gallery"))
    a = ap.parse_args()
    P = pd.read_csv(a.table, dtype={"orbit": str})
    model, _ck = D.load_checkpoint(MODEL, torch.device("cuda"), 3); model.eval()
    k = a.width / 2048
    for item in a.blocks.split(","):
        o, b = (int(x) for x in item.split(":"))
        rgb = np.load(RGB / f"O{o:06d}_B{b:03d}.npy")
        dets = D.detect_block(model, rgb, None, score_thr=0.05, max_det=30, half=False, contain=None)
        dets = sorted(dets, key=lambda d: -d["score"])
        p = P[(P.orbit == f"{o:06d}") & (P.blk == b)]
        rows = Image.new("RGB", (a.width, int(512 * k) * 2 + 60), (0, 0, 0))
        cap = f"O{o:06d} B{b:03d} | {len(p)} lidar profiles, {int((p.cls == 'smoke').sum())} smoke | {len(dets)} responses >= 0.05, {sum(d['score'] >= 0.5 for d in dets)} >= 0.5 | top: stretched, bottom: original"
        ImageDraw.Draw(rows).text((6, 6), cap, fill=(255, 255, 255))
        for j, (img, y0) in enumerate(((stretch(rgb), 30), (rgb, int(512 * k) + 50))):
            im = cv2.resize(np.ascontiguousarray(img), (a.width, int(512 * k)), interpolation=cv2.INTER_AREA).copy()
            for r in p.itertuples():
                cv2.circle(im, (int(r.samp * k), int(r.line * k)), 4, COLOUR[r.cls], -1, cv2.LINE_AA)
            for d in dets:
                if d["score"] < a.min_score:
                    continue
                v = np.asarray(d["verts"], float)
                col = (0, 255, 255) if d["score"] >= 0.5 else (255, 0, 255)
                cv2.polylines(im, [np.round(v * k).astype(int)], True, col, 2 if d["score"] >= 0.5 else 1, cv2.LINE_AA)
                cv2.putText(im, f"{d['score']:.2f}", (int(v[:, 0].max() * k) + 3, int(v[:, 1].min() * k) + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
            ImageDraw.Draw(rows).text((6, y0 - 12), "lidar: red smoke, orange other aerosol, yellow thin, blue cloud only, green clear | outlines: yellow = >= 0.5 (in the product), magenta = weaker", fill=(200, 200, 200))
            rows.paste(Image.fromarray(im), (0, y0))
        Path(a.out).mkdir(parents=True, exist_ok=True)
        f = Path(a.out) / f"look_O{o:06d}_B{b:03d}.png"; rows.save(f)
        print(f"{cap} -> {f} | responses: " + ", ".join(f"{d['score']:.2f} ({int(np.abs(cv2.contourArea(np.asarray(d['verts'], np.float32).reshape(-1, 1, 2)) * 0.0756))} km2)" for d in dets[:8]), flush=True)


if __name__ == "__main__":
    main()
