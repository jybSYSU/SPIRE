import os
#!/usr/bin/env python3
"""Build an AI-polygon input file for the official MINX engine (Route A step 1 front-end bake-off).

For one plume case (e.g. O053750-B087, rerun in <chain home>/results/<case>/):
  --front unet : run the trained U-Net on the plume's 9-view crop (1.1-km grid), prob >= --thr,
                 largest component, morphological clean-up -> polygon.
  --front sam  : build a 275-m true-colour crop (An camera, RED/GREEN/BLUE) from L1B2 around the
                 official polygon, run SAM ViT-B with the official polygon's bounding box as prompt
                 (bake-off of mask quality; the click->box logic comes later), max-pool the mask
                 down to the 1.1-km grid -> polygon.
Both masks land on the 1.1-km block grid of the plume's own block (128 lines x 512 samples; the
grid MINX samples), where the polygon is extracted, simplified (approxPolyDP), and rotated to start
at the vertex nearest the official P1 (MINX starts the direction line at the polygon's first
vertex).  The output file follows the official Plumes_*.txt format: header verbatim (so the
digitising settings match), closed polygon (last row repeats the first), and the official direction
line re-anchored to the new first vertex: d2_new = P1_new + L_official * unit(d2_off - d1_off).

usage: make_ai_input.py <case> --front unet|sam [--thr 0.5] [--eps 2.0] [--tag unet]
writes results/<case>/ai_input_<tag>.txt, ai_input_<tag>_qc.json, ai_input_<tag>_overlay.png.
Run with the pytorch_gpu env python (SAM on cuda; the U-Net runs there too).
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402

ROOT = PATHS.CHAIN_HOME
PROJ = PATHS.PROJECT
CROPS = Path(os.environ.get("MISR_CROPS", str(PATHS.CHAIN_HOME / "MISR_crops_all")))
BAND = 4                      # 1.1-km block pixel = 4 x 4 pixels of 275 m
NROW, NCOL = 128, 512         # 1.1-km grid of one block
PY_JUPYTER = os.environ.get("MISR_HDF_PYTHON", sys.executable)   # has pyhdf


def parse_plume_file(path):
    """header/poly/direction of an official-format file (no pyhdf needed)."""
    import compare_plume_files as C  # noqa: E402
    return C.parse(path)


def read_truecolor(case, out):
    """RGB crop + box prompt via the jupyter_env helper (pyhdf lives there)."""
    subprocess.run([PY_JUPYTER, str(TOOLS / "read_truecolor.py"), case, str(out)], check=True)


# ---------------------------------------------------------------- mask -> polygon
def clean_mask(mask):
    """largest component, fill holes, 3x3 open+close (1.1-km grid)."""
    m = (mask > 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    lab = (lab == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)   # always the largest
    m = cv2.morphologyEx(lab, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    inv = (1 - m).astype(np.uint8)
    ff = inv.copy()
    pad = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, pad, (0, 0), 0)
    return m | ff                     # ff keeps 1 only where background is NOT connected to the border (holes)


def mask_to_polygon(mask, eps=2.0, max_pts=48):
    cnts, _ = cv2.findContours(clean_mask(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, 0
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)[:, ::-1]   # cv2 (x,y) -> (row, col)
    approx = cv2.approxPolyDP(c.reshape(-1, 1, 2), eps, True).reshape(-1, 2)
    while len(approx) > max_pts:
        eps *= 1.5
        approx = cv2.approxPolyDP(c.reshape(-1, 1, 2), eps, True).reshape(-1, 2)
    return approx, int(clean_mask(mask).sum())


def rotate_to_first(verts, p1_ref):
    d = ((verts - np.asarray(p1_ref, float)) ** 2).sum(axis=1)
    return np.roll(verts, -int(np.argmin(d)), axis=0)


def rasterize(verts, shape):
    """verts as (row, col) on the 1.1-km grid -> filled mask (cv2 wants (x, y) = (col, row))."""
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(verts[:, ::-1]).astype(np.int32)], 1)
    return m


# ---------------------------------------------------------------- U-Net
def unet_mask(case, thr, num):
    sys.path.insert(0, str(PROJ / "scripts"))
    from train_seg_9cam import normalize, pad_to, make_unet  # noqa: E402
    import torch  # noqa: E402
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    f = sorted(CROPS.rglob(f"{case}-SPWB{num}.npz")) or sorted(CROPS.rglob(f"{case}-*.npz"))
    f = f[0]
    with np.load(f) as d:
        images = normalize(d["images"].astype(np.float32), d["valid"].astype(np.float32))
        feats = np.concatenate([images, d["valid"].astype(np.float32)], 0)
        (x,), _v = pad_to([feats])
        origin = [int(v) for v in d["crop_origin_rc"]]
        h, w = d["mask"].shape
    model = make_unet(18, base=64)
    state = torch.load(PROJ / "results/train_all_v1_stable/unet_9ch_best.pt", map_location=dev, weights_only=True)
    model.load_state_dict(state)
    model.to(dev).eval()
    with torch.inference_mode():
        prob = torch.sigmoid(model(torch.from_numpy(x[None]).to(dev))).cpu().numpy()[0]
    R0, C0 = (128 - h) // 2, (128 - w) // 2
    prob = prob[R0:R0 + h, C0:C0 + w]
    return (prob >= thr).astype(np.uint8), origin, prob


# ---------------------------------------------------------------- SAM
def sam_mask(case, res):
    from segment_anything import SamPredictor, sam_model_registry
    import torch
    tmp = res / "sam_crop.npz"
    read_truecolor(case, tmp)
    with np.load(tmp) as d:
        rgb, box = d["rgb"], d["box"].astype(np.float32)
    sam = sam_model_registry["vit_b"](checkpoint=str(PATHS.MODELS / "sam_vit_b_01ec64.pth"))
    sam.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    pred = SamPredictor(sam)
    pred.set_image(rgb)
    with torch.inference_mode():
        masks, scores, _ = pred.predict(box=box, multimask_output=True)
    k = int(np.argmax(scores))
    R0, C0 = (int(v) for v in np.load(tmp)["origin275"])
    full = np.zeros((512, 2048), np.uint8)
    full[R0:R0 + masks[k].shape[0], C0:C0 + masks[k].shape[1]] = masks[k].astype(np.uint8)
    np.savez_compressed(res / "sam_mask275.npz", mask275=full, R0=R0, C0=C0, score=float(scores[k]))
    pad = np.zeros((NROW * BAND, NCOL * BAND), np.uint8)
    pad[:512, :2048] = full
    grid = pad.reshape(NROW, BAND, NCOL, BAND).max(axis=(1, 3))
    return grid, float(scores[k]), rgb


# ---------------------------------------------------------------- main
def main():
    ap = sys.argv[1:]
    case = ap[0]
    front = ap[ap.index("--front") + 1]
    thr = float(ap[ap.index("--thr") + 1]) if "--thr" in ap else 0.5
    eps = float(ap[ap.index("--eps") + 1]) if "--eps" in ap else 2.0
    tag = ap[ap.index("--tag") + 1] if "--tag" in ap else front
    res = ROOT / "results" / case
    official = json.load(open(res / "compare_SPWB.json"))["official"]
    header, poly, direc, _rows = parse_plume_file(official)
    blk = int(poly[0][2])
    p1_off = np.array([(poly[0][4] - 1.5) / BAND, (poly[0][3] - 1.5) / BAND])   # (row, col) 1.1-km grid
    poly_rows = np.array([(p[4] - 1.5) / BAND for p in poly])
    poly_cols = np.array([(p[3] - 1.5) / BAND for p in poly])
    off_mask = rasterize(np.stack([poly_rows, poly_cols], 1), (NROW, NCOL))

    if front == "unet":
        num = re.search(r"SPW[BR](\d+)", Path(official).name).group(1)
        mask, origin, prob = unet_mask(case, thr, num)
        full = np.zeros((NROW, NCOL), np.uint8)
        r0, c0 = origin
        full[r0:r0 + mask.shape[0], c0:c0 + mask.shape[1]] = mask
        verts, npix = mask_to_polygon(full)
        aux = {}
    elif front == "sam":
        grid, score, rgb = sam_mask(case, res)
        verts, npix = mask_to_polygon(grid)
        aux = {"sam_score": score}
        cv2.imwrite(str(res / f"ai_input_{tag}_samcrop.png"), rgb[..., ::-1])
    else:
        raise SystemExit("front must be unet|sam")
    if verts is None or len(verts) < 3:
        raise SystemExit(f"{case}: no polygon from {front} (mask px {npix})")
    verts = rotate_to_first(verts, p1_off)

    # lon/lat: locally affine in (samp, line), fitted on the official polygon
    A = np.stack([np.ones_like(poly_cols), poly_cols, poly_rows], 1)
    lonf = np.linalg.lstsq(A, np.array([p[0] for p in poly]), rcond=None)[0]
    latf = np.linalg.lstsq(A, np.array([p[1] for p in poly]), rcond=None)[0]
    samp_v = verts[:, 1] * BAND + 1.5
    line_v = verts[:, 0] * BAND + 1.5
    Av = np.stack([np.ones_like(samp_v), samp_v, line_v], 1)
    lon_v, lat_v = Av @ lonf, Av @ latf

    d1 = np.array([direc[0][3], direc[0][4]], float)
    d2 = np.array([direc[1][3], direc[1][4]], float)
    u = d2 - d1
    L = float(np.hypot(*u)); u /= L
    # official files carry integer Samp/Line (MINX clicks integer pixels); round before writing
    samp_v = np.round(samp_v)
    line_v = np.round(line_v)
    d2_new = np.round(np.array([samp_v[0], line_v[0]]) + L * u)

    out = []
    for line_txt in open(official, encoding="latin-1"):
        if line_txt.startswith("POLYGON"):
            break
        out.append(line_txt.rstrip("\n"))
    out.append("POLYGON      Lon       Lat   Blk  Samp  Line")
    n = len(verts)
    for i in range(n + 1):                                    # closed: last row repeats the first
        k = 0 if i == n else i
        out.append(f"{i + 1:5d}  {lon_v[k]:9.4f} {lat_v[k]:9.4f}  {blk:2d}  {samp_v[k]:5.0f} {line_v[k]:5.0f}")
    out.append("DIRECTION  Lon       Lat   Blk  Samp  Line")
    out.append(f"    1  {lon_v[0]:9.4f} {lat_v[0]:9.4f}  {blk:2d}  {samp_v[0]:5.0f} {line_v[0]:5.0f}")
    out.append(f"    2  {lonf[0] + lonf[1] * d2_new[0] + lonf[2] * d2_new[1]:9.4f} "
               f"{latf[0] + latf[1] * d2_new[0] + latf[2] * d2_new[1]:9.4f}  {blk:2d}  {d2_new[0]:5.0f} {d2_new[1]:5.0f}")
    outf = res / f"ai_input_{tag}.txt"
    outf.write_text("\n".join(out) + "\n", encoding="latin-1")

    ai_mask = rasterize(verts, (NROW, NCOL))
    inter = np.logical_and(ai_mask, off_mask).sum(); union = np.logical_or(ai_mask, off_mask).sum()
    qc = {"case": case, "front": front, "thr": thr, "eps": eps, "vertices": int(n), "mask_px": int(npix),
          "IoU_block": float(inter / union) if union else float("nan"), "official_px": int(off_mask.sum()),
          "p1_shift_blocks": float(np.hypot(*(verts[0] - p1_off))), "file": str(outf), **aux}
    json.dump(qc, open(res / f"ai_input_{tag}_qc.json", "w"), indent=1)
    ov = np.zeros((NROW, NCOL, 3), np.uint8)
    ov[..., 0] = off_mask * 255
    ov[..., 2] = ai_mask * 255
    yy, xx = np.nonzero(off_mask | ai_mask)
    cv2.imwrite(str(res / f"ai_input_{tag}_overlay.png"),
                ov[max(0, yy.min() - 4):yy.max() + 5, max(0, xx.min() - 4):xx.max() + 5])
    print(json.dumps(qc))


if __name__ == "__main__":
    main()
