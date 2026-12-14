#!/usr/bin/env python3
"""Blind audit of what the detector finds: a shuffled gallery of detections on the An true colour, for a reader who
does not know whether each one matches a digitised plume.

Three groups, --n each, drawn at random (seeded) from the standard evaluation's detection table
(product_<tags>_strip_dets.csv of product_validate_strip.py):
  unmatched, library block    no official plume overlaps the detection (IoU <= 0.3) in a block that was digitised
  unmatched, neighbour block  the same in a block next to a digitised one, where the library holds no record
  matched                     the detection overlaps an official plume (IoU > 0.3)
The reader sorts every tile into one of five classes.  key.csv (which tile is which) is written beside the gallery
and is not to be opened before the reading is done; audit_score.py joins it to the answers.

Outputs (in --out):
  tiles/<id>.jpg       one tile per detection (512 px): the true colour around the polygon, the polygon outlined
  sheets/sheet_NN.png  the same tiles --cols x --rows at --px (default 3 x 3 at 512 px), numbered, for a quick read
  gallery.html         the tiles in random order with buttons; answers stay in the browser and can be copied out
  key.csv              id -> orbit, block, rank, group, score, IoU, gate

usage: python audit_gallery.py --tags v2,nb,v2c,nbc --n 70
"""
import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import autochain as A  # noqa: E402
import compare_plume_files as C  # noqa: E402
import det_lib as D  # noqa: E402
from product_validate_strip import load_product  # noqa: E402

LABELS = ["clear smoke plume", "thin or diffuse smoke", "partly smoke (too large, or mixed with other things)", "not smoke (cloud, shadow, surface)", "cannot tell"]
ZH = ["清楚的烟羽", "薄或弥散的烟", "部分是烟（过大或混入了别的）", "不是烟（云、阴影、地表）", "无法判断"]
GROUPS = ("unmatched, library block", "unmatched, neighbour block", "matched")


def polygon(rows, orbit, blk, rank):
    """(sample, line) of a detection at 275 m: from the product row, else from the polygon table of its input file."""
    r = rows[(orbit, int(blk))]
    v = r["polygons"][rank - 1] if rank - 1 < len(r["polygons"]) else None
    if v is None or len(v) < 3:
        d = [x for x in r["dets"] if "error" not in x and int(x["rank"]) == rank]
        _h, poly, _dir, _res = C.parse(d[0]["file"])
        v = np.asarray(poly, float)[:, 3:5]
    return np.asarray(v, float)


def tile(rgb, poly, size=512, margin=0.3, minimum=160, stretch=False):
    """The true colour around a polygon (x = sample, y = line) on a square canvas, the polygon outlined in yellow.
    stretch: the window's own 1-99 percentiles stretched to 0-255 (dark scenes are otherwise unreadable)."""
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = poly[:, 0].min(), poly[:, 1].min(), poly[:, 0].max(), poly[:, 1].max()
    side = int(np.clip(max(x1 - x0, y1 - y0, minimum) * (1 + 2 * margin), 32, W))     # a square about the polygon's centre
    c0 = int(np.clip(round((x0 + x1) / 2 - side / 2), 0, W - side))
    r0 = int(np.clip(round((y0 + y1) / 2 - side / 2), 0, max(H - side, 0)))            # a block is 512 lines: a taller window is cut at its edge
    r1 = min(r0 + side, H)
    crop = rgb[r0:r1, c0:c0 + side]
    if stretch:
        lo, hi = np.percentile(crop, [1, 99])
        crop = np.clip((crop.astype(float) - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8) if hi > lo else crop
    canvas = Image.new("RGB", (side, side), (40, 40, 40))
    canvas.paste(Image.fromarray(np.ascontiguousarray(crop)), (0, 0))
    k = size / side
    canvas = canvas.resize((size, size), Image.LANCZOS)
    pts = [((x - c0) * k, (y - r0) * k) for x, y in poly]
    ImageDraw.Draw(canvas).line(pts + [pts[0]], fill=(255, 255, 0), width=2)
    return canvas


def page(items):
    js = ("const L=" + json.dumps(LABELS) + ";const Z=" + json.dumps(ZH) + ";const ITEMS=" + json.dumps(items) + ";"
          "let A=JSON.parse(localStorage.getItem('plumeAudit')||'{}');const g=document.getElementById('grid');"
          "ITEMS.forEach(t=>{const c=document.createElement('div');c.className='card';"
          "c.innerHTML='<div class=id>'+t.id+'</div><div class=pair><figure><img src='+t.src+'><figcaption>原图</figcaption></figure>'+(t.src2?'<figure><img src='+t.src2+'><figcaption>拉伸（暗场景）</figcaption></figure>':'')+'</div>'"
          "+L.map((l,i)=>'<label><input type=radio name='+t.id+' value='+i+(A[t.id]==i?' checked':'')+'>'+l+' &nbsp;'+Z[i]+'</label>').join('');"
          "g.appendChild(c)});"
          "g.addEventListener('change',e=>{A[e.target.name]=+e.target.value;localStorage.setItem('plumeAudit',JSON.stringify(A));count()});"
          "function count(){document.getElementById('done').textContent=Object.keys(A).length}"
          "function exp(){const o=document.getElementById('out');o.value='id,label\\n'+Object.keys(A).sort().map(k=>k+','+L[A[k]]).join('\\n');o.select()}"
          "count();")
    return ("<!doctype html><html><head><meta charset=utf-8><title>Smoke plume audit</title><style>"
            "body{font-family:system-ui,sans-serif;margin:16px;background:#f3f3f3}h1{font-size:20px;margin:4px 0 8px}"
            ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:14px}"
            ".card{background:#fff;border-radius:8px;padding:8px;box-shadow:0 1px 3px #0003}.pair{display:flex;gap:8px}figure{margin:0;flex:1;min-width:0}.card img{width:100%;display:block}figcaption{font-size:11px;color:#666;text-align:center}"
            ".id{font-weight:700;margin:4px 0}.card label{display:block;font-size:13px;margin:2px 0 0 18px}"
            "#bar{position:sticky;top:0;background:#fff;padding:8px 12px;margin:0 -16px 12px;box-shadow:0 1px 4px #0002}textarea{width:100%;height:70px;font-family:monospace}"
            "</style></head><body><h1>检测盲审：黄框围住的是烟羽吗？</h1>"
            f"<div id=bar>已答 <b id=done>0</b> / {len(items)}（答案保存在本浏览器里，可以分次做） "
            "<button onclick=exp()>导出答案</button>（粘贴到对话框里即可）<textarea id=out></textarea></div><div class=grid id=grid></div>"
            "<script>" + js + "</script></body></html>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="v2,nb,v2c,nbc"); ap.add_argument("--n", type=int, default=70); ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--min-score", type=float, default=0.5); ap.add_argument("--out", default=str(A.OUT / "audit"))
    ap.add_argument("--stretch", action="store_true", help="also write every tile with a contrast stretch (tiles_stretch/, sheets_stretch/; the page shows both)")
    ap.add_argument("--only", default=None, help="comma-separated tile ids for the stretched set (default: all)")
    ap.add_argument("--cols", type=int, default=3); ap.add_argument("--rows", type=int, default=3); ap.add_argument("--px", type=int, default=512, help="tiles per sheet and their size")
    a = ap.parse_args()
    out = Path(a.out); (out / "tiles").mkdir(parents=True, exist_ok=True); (out / "sheets").mkdir(exist_ok=True)
    det = pd.read_csv(A.OUT / f"product_{a.tags.replace(',', '+')}_strip_dets.csv", dtype={"orbit": str})
    det["orbit"] = det.orbit.str.zfill(6); det["blk"] = det.blk.astype(int); det["rank"] = det["rank"].astype(int)
    lib = set(load_product("v2"))
    det["library"] = [(o, b) in lib for o, b in zip(det.orbit, det.blk)]
    pick = []
    for g in GROUPS:
        m = det["any"] > 0.3 if g == "matched" else (det["any"] <= 0.3) & (det.score >= a.min_score) & det.library.eq(g.endswith("library block"))
        pick.append(det[m].sample(min(a.n, int(m.sum())), random_state=a.seed + GROUPS.index(g)).assign(group=g))
    pick = pd.concat(pick).sample(frac=1, random_state=a.seed).reset_index(drop=True)     # shuffled: the tile id tells nothing
    pick["id"] = [f"{i + 1:03d}" for i in range(len(pick))]
    rows = load_product(a.tags)
    recs = pick.to_dict("records")
    for k, r in enumerate(recs):
        f = out / "tiles" / f"{r['id']}.jpg"
        if not f.exists():
            tile(np.asarray(D.image_of(r["orbit"], r["blk"], cache=True)), polygon(rows, r["orbit"], r["blk"], r["rank"])).save(f, quality=88)
        if (k + 1) % 20 == 0:
            print(f"{k + 1}/{len(recs)} tiles", flush=True)
    tiles = [Image.open(out / "tiles" / f"{r['id']}.jpg").resize((a.px, a.px), Image.LANCZOS) for r in recs]
    for f in (out / "sheets").glob("sheet_*.png"):
        f.unlink()
    per = a.cols * a.rows
    for s0 in range(0, len(tiles), per):
        sheet = Image.new("RGB", (a.cols * a.px, a.rows * a.px))
        for k, im in enumerate(tiles[s0:s0 + per]):
            sheet.paste(im, ((k % a.cols) * a.px, (k // a.cols) * a.px))
            x, y = (k % a.cols) * a.px, (k // a.cols) * a.px
            ImageDraw.Draw(sheet).rectangle((x, y, x + 46, y + 15), fill=(0, 0, 0)); ImageDraw.Draw(sheet).text((x + 5, y + 2), recs[s0 + k]["id"], fill=(255, 255, 0))
        sheet.save(out / "sheets" / f"sheet_{s0 // per + 1:02d}.png")
    if a.stretch:
        (out / "tiles_stretch").mkdir(exist_ok=True); (out / "sheets_stretch").mkdir(exist_ok=True)
        sel = [r for r in recs if not a.only or r["id"] in a.only.split(",")]
        for f in (out / "sheets_stretch").glob("sheet_*.png"):
            f.unlink()
        for s0 in range(0, len(sel), per):
            sheet = Image.new("RGB", (a.cols * a.px, a.rows * a.px))
            for k, r in enumerate(sel[s0:s0 + per]):
                f = out / "tiles_stretch" / f"{r['id']}.jpg"
                if not f.exists():
                    tile(np.asarray(D.image_of(r["orbit"], r["blk"], cache=True)), polygon(rows, r["orbit"], r["blk"], r["rank"]), stretch=True).save(f, quality=88)
                x, y = (k % a.cols) * a.px, (k // a.cols) * a.px
                sheet.paste(Image.open(f).resize((a.px, a.px), Image.LANCZOS), (x, y))
                ImageDraw.Draw(sheet).rectangle((x, y, x + 46, y + 15), fill=(0, 0, 0)); ImageDraw.Draw(sheet).text((x + 5, y + 2), r["id"], fill=(255, 255, 0))
            sheet.save(out / "sheets_stretch" / f"sheet_{s0 // per + 1:02d}.png")
        print(f"{len(sel)} stretched tiles -> {out / 'sheets_stretch'}", flush=True)
    pick.drop(columns=["library"]).to_csv(out / "key.csv", index=False)
    items = []
    for r in recs:                                                        # the stretched rendering goes beside the original where it exists
        f2 = out / "tiles_stretch" / f"{r['id']}.jpg"
        items.append({"id": r["id"], "src": "data:image/jpeg;base64," + base64.b64encode((out / "tiles" / f"{r['id']}.jpg").read_bytes()).decode(),
                      **({"src2": "data:image/jpeg;base64," + base64.b64encode(f2.read_bytes()).decode()} if f2.exists() else {})})
    (out / "gallery.html").write_text(page(items), encoding="utf-8")
    print(f"{len(pick)} tiles ({', '.join(f'{g}: {int((pick.group == g).sum())}' for g in GROUPS)}) -> {out}  [gallery.html, sheets/, tiles/, key.csv]", flush=True)


if __name__ == "__main__":
    main()
