#!/usr/bin/env python3
"""Quick-look gallery of the blocks of a profile-level blind test (calipso_blind.py): the true colour of the block,
contrast-stretched, with every lidar profile on the track coloured by what CALIOP saw there and the chain's
detections outlined.  To read why the chain found what it found, case by case, before saying anything about misses.

usage: python cal_gallery.py --table results_auto/calipso_blind_chosen_1718_b10.csv [--tag v2,nb,v2c,nbc] [--n 24] [--seed 0]
             [--min-smoke 1] [--top-below 2] [--only orbit:blk,...] [--out results_auto/cal_gallery/sample.png]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402
from product_validate_strip import load_product  # noqa: E402

A = PATHS.OUT
RGB = PATHS.CHAIN_HOME / "det/rgb"
COLOUR = {"smoke": (255, 60, 60), "other aerosol": (255, 150, 0), "thin aerosol": (255, 235, 0), "cloud only": (90, 160, 255), "clear": (60, 230, 60), "blind": (200, 200, 200)}


def stretch(img):
    lo, hi = np.percentile(img, [1, 99])
    return np.clip((img.astype(float) - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8) if hi > lo else img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True, help="profile table of calipso_blind.py"); ap.add_argument("--tag", default="v2,nb,v2c,nbc,cal"); ap.add_argument("--min-score", type=float, default=0.5)
    ap.add_argument("--n", type=int, default=24); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--min-smoke", type=int, default=1, help="blocks with at least this many smoke profiles")
    ap.add_argument("--top-below", type=float, default=99.0, help="count only smoke profiles whose layer top is below this many km (low-level smoke)")
    ap.add_argument("--cols", type=int, default=4); ap.add_argument("--width", type=int, default=512); ap.add_argument("--out", default=str(A / "cal_gallery/sample.png"))
    ap.add_argument("--only", default="", help="these blocks only: orbit:blk,orbit:blk (no sampling)"); ap.add_argument("--skip", default="", help="blocks to leave out: orbit:blk,orbit:blk")
    a = ap.parse_args()
    P = pd.read_csv(a.table, dtype={"orbit": str})
    rows = load_product(a.tag)
    low = P.cls.eq("smoke") & (P.top < a.top_below)
    blk = P.assign(low=low).groupby(["orbit", "blk"]).agg(smoke=("cls", lambda s: int((s == "smoke").sum())), low=("low", "sum"), n=("cls", "size"), top=("top", "median"), load=("load", "max"))
    cand = blk[blk.low >= a.min_smoke]
    if a.only:
        cand = blk.loc[[(x.split(":")[0], int(x.split(":")[1])) for x in a.only.split(",")]]
    if a.skip:
        cand = cand.drop([(x.split(":")[0], int(x.split(":")[1])) for x in a.skip.split(",") if (x.split(":")[0], int(x.split(":")[1])) in cand.index])
    pick = cand.sample(n=min(a.n, len(cand)), random_state=a.seed).sort_index()
    tiles = []
    for (orbit, b), s in pick.iterrows():
        if not (RGB / f"O{orbit}_B{int(b):03d}.npy").exists():
            import det_lib  # noqa: E402
            print("building the true colour of", orbit, b, "from L1B2 (cached afterwards)", flush=True)
            det_lib.image_of(orbit, int(b), cache=True)
        rgb = np.load(RGB / f"O{orbit}_B{int(b):03d}.npy", mmap_mode="r")
        H, W = rgb.shape[:2]
        p = P[(P.orbit == orbit) & (P.blk == b)]
        c0, c1 = int(max(p.samp.min() - 120, 0)), int(min(p.samp.max() + 120, W))
        img = stretch(rgb[:, c0:c1]).copy()
        k = a.width / (c1 - c0)
        img = cv2.resize(img, (a.width, int(round(H * k))), interpolation=cv2.INTER_AREA)
        for r in p.itertuples():
            x, y = (r.samp - c0) * k, r.line * k
            cv2.circle(img, (int(x), int(y)), 3, COLOUR[r.cls], -1, cv2.LINE_AA)
        n = 0
        key = (orbit, int(b))
        if key in rows:
            for x in rows[key]["dets"]:
                if "error" in x or x.get("s2", 0) <= a.min_score:
                    continue
                v = np.asarray(rows[key]["polygons"][int(x["rank"]) - 1], float)
                pts = np.array([[int((sx - c0) * k), int(sy * k)] for sx, sy in v[:, :2]])
                cv2.polylines(img, [pts], True, (0, 255, 255), 2, cv2.LINE_AA); n += 1
        cap = f"O{orbit} B{int(b):03d} | lidar: {int(s.smoke)} smoke of {int(s.n)} profiles ({int(s.low)} below {a.top_below:g} km) | top {s.top:.1f} km | load {s.load:.1f} | chain detections {n}"
        tile = Image.new("RGB", (a.width, img.shape[0] + 20), (0, 0, 0))
        tile.paste(Image.fromarray(img), (0, 20)); ImageDraw.Draw(tile).text((4, 4), cap, fill=(255, 255, 255))
        tiles.append(tile)
    cols = a.cols
    cells = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
    cell_h = max(t.height for t in tiles)
    sheet = Image.new("RGB", (a.width * cols, cell_h * len(cells)), (0, 0, 0))
    for i, cell in enumerate(cells):
        for j, t in enumerate(cell):
            sheet.paste(t, (j * a.width, i * cell_h))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); sheet.save(a.out)
    print(f"{len(tiles)} of {len(cand)} blocks with >= {a.min_smoke} smoke profiles below {a.top_below:g} km -> {a.out} ({sheet.size[0]}x{sheet.size[1]})")
    print("picked:", " ".join(f"{o}B{int(b):03d}" for o, b in pick.index))


if __name__ == "__main__":
    main()
