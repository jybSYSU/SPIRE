#!/usr/bin/env python3
"""Why are the big official plumes not in the product?  The decomposition behind the cause table, under the whole-plume criterion.

Input is the standard validation's table (product_validate_strip.py --tags v2[,nb]: one row per official plume with its
score against the detections of every block it touches, n_missing = touched blocks without a product run).  For the plumes
of at least --min-km2:
  detected                       a detection of a touched block matches the WHOLE polygon (IoU > 0.3 on the 1.1 km grid)
  not detected, inside one block (or >= 90 % of its area inside it: running the neighbour cannot save such a plume, the
                                 part in its own block was missed): from the detector's raw proposals of that block on the
                                 in-block part (score > 0.2; cache det/rawcache_<tag>, made by plume_rescore.py --cache,
                                 or computed with --model):
        low_score                a proposal matches the whole polygon but scores 0.2-0.5
        suppressed               such a proposal scores > 0.5 but NMS / the inside rule / the top-30 cut dropped it
        fragments                no proposal matches, together they cover >= 30 % of the polygon
        not_seen                 together they cover < 30 %
  not detected, crossing a block edge (more than 10 % of its area outside its block):
        x_neighbour_not_run      a block the polygon touches has no product run
        x_fragments_found        every touched block was run and the detections together cover the plume (oracle merge > 0.3): stitching is all that is missing
        x_cut_at_edge            every touched block was run, even together they do not cover it: in each block the plume is a fragment at the image edge
The cause names starting with x_ are properties of the block-by-block pipeline, not of the detector; the strip experiment
(xblock_strip_test.py) measures what detecting on stitched strips recovers of them.

usage: python bigplume_causes.py --strip-csv results_auto/product_v2+nb_strip.csv --cache det/rawcache_v2 [--model ckpt] [--sel-dir DIR]
       --sel-dir writes <cause>.csv selections for xblock_gallery.py (orbit, blk, km2, frac_in) of the cross-block causes.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402
import det_lib as D  # noqa: E402
from bigplume_diag import grid_of_mask  # noqa: E402
from plume_rescore import read_cache  # noqa: E402
from product_validate_strip import grid  # noqa: E402

SIZES = [1000, 2000, 5000, 1e12]
LABELS = ["1-2k", "2-5k", ">5k"]
ORDER = ["detected", "low_score", "not_seen", "fragments", "suppressed", "no_cache", "x_neighbour_not_run", "x_fragments_found", "x_cut_at_edge"]
INNER = ORDER[1:6]
CROSS = ORDER[6:]


def raw_rows(model, cache, orbit, blk, polys):
    """(cause, best IoU, score of that proposal, highest score among matching proposals, union coverage) per polygon, from the
    raw proposals (score > 0.2) of the block: cache if there is one, else the model (then the cache is written)."""
    f = Path(cache) / f"O{orbit}-B{blk:03d}.npz" if cache else None
    if f is not None and f.exists():
        res, _boxes, masks = read_cache(f)
    elif model is not None:
        import torch
        import plume_rescore as P
        img = np.ascontiguousarray(D.image_of(orbit, blk))
        with torch.inference_mode():
            _G, _res, _boxes, _FG, _fs, c = P.run_block(model, img)
        res, masks = c[1], np.unpackbits(c[3], axis=-1)[..., :2048].astype(bool) if len(c[1]) else np.zeros((0, 512, 2048), bool)
        if f is not None:
            f.parent.mkdir(parents=True, exist_ok=True); np.savez(f, res=c[1], boxes=c[2], masks=c[3])
    else:
        return [("no_cache", np.nan, np.nan, np.nan, np.nan)] * len(polys)
    G = np.stack([grid_of_mask(m) for m in masks]) if len(res) else None
    out = []
    for poly in polys:
        g = grid(np.asarray(poly, float), (0, 0, 512, 2048))
        if G is None:
            out.append(("not_seen", 0.0, 0.0, 0.0, 0.0)); continue
        inter = (G & g).sum((1, 2)); ious = inter / np.maximum((G | g).sum((1, 2)), 1)
        bi = int(np.argmax(ious)); ok = ious > 0.3
        cov = float((G[inter > 0].any(0) & g).sum() / max(int(g.sum()), 1))
        if ok.any() and res[ok].max() > 0.5:
            cause = "suppressed"
        elif ok.any():
            cause = "low_score"
        elif cov >= 0.3:
            cause = "fragments"
        else:
            cause = "not_seen"
        out.append((cause, float(ious[bi]), float(res[bi]), float(res[ok].max()) if ok.any() else 0.0, cov))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strip-csv", default=str(PATHS.OUT / "product_v2+nb_strip.csv"), help="output of product_validate_strip.py")
    ap.add_argument("--min-km2", type=float, default=1000.0); ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--edge-share", type=float, default=0.9, help="a plume crossing an edge with at least this share of its area inside its block is diagnosed like one inside a block")
    ap.add_argument("--cache", default=None, help="directory of raw proposals (plume_rescore.py --cache), e.g. <chain home>/det/rawcache_v2")
    ap.add_argument("--model", default=None, help="checkpoint: compute the raw proposals of the blocks without a cache (GPU)")
    ap.add_argument("--out", default=None, help="CSV (default: <strip-csv without _strip>_causes.csv)"); ap.add_argument("--report", default=None)
    ap.add_argument("--sel-dir", default=None, help="write <cause>.csv selections for xblock_gallery.py")
    ap.add_argument("--before", default=None, help="an earlier standard table or cause table (product_validate_strip.py / bigplume_causes.py): report, per earlier cause, how many plumes are detected now")
    a = ap.parse_args()
    s = pd.read_csv(a.strip_csv, dtype={"orbit": str}); s["orbit"] = s.orbit.str.zfill(6)
    df = s[s.km2 >= a.min_km2].copy()
    df["size"] = pd.cut(df.km2, SIZES, labels=LABELS)
    hit = df.nogate_any > a.iou
    df["cause"] = np.where(hit, "detected", None)
    model, need = None, {}
    inner = (~df.cross_block) | (df.frac_in >= a.edge_share)                 # diagnosed like a plume inside one block
    for (o, b), d in df[~hit & inner].groupby(["orbit", "blk"]):
        need[(o, int(b))] = d
    lab = {(r["orbit"], r["blk"]): r for r in D.load_index(None)}
    for k, d in need.items():
        if not a.cache or not (Path(a.cache) / f"O{k[0]}-B{k[1]:03d}.npz").exists():
            if model is None:
                if not a.model:
                    break
                import torch
                model, _ck = D.load_checkpoint(a.model, torch.device("cuda")); model.eval()
    for (o, b), d in need.items():                                     # plumes inside one block: ask the detector's raw output
        if not a.cache and not a.model:
            break
        r = lab[(o, b)]
        polys = [np.asarray(r["plumes"][int(j)]["poly"], float) for j in d.j]            # rasterised on the block canvas: the in-block part
        for j, (cause, bi, bs, mx, cov) in zip(d.j, raw_rows(model, a.cache, o, b, polys)):
            df.loc[d.index[d.j == j], ["cause"]] = cause
            df.loc[d.index[d.j == j], ["raw_best_iou", "raw_best_score", "raw_max30", "raw_cov20"]] = [bi, bs, mx, cov]
    x = (~hit) & ~inner                                                # plumes crossing a block edge: what the block-by-block pipeline did with them
    df.loc[x & (df.n_missing > 0), "cause"] = "x_neighbour_not_run"
    df.loc[x & (df.n_missing == 0) & (df.nogate_union > a.iou), "cause"] = "x_fragments_found"
    df.loc[x & (df.n_missing == 0) & (df.nogate_union <= a.iou), "cause"] = "x_cut_at_edge"
    df.loc[df.cause.isna(), "cause"] = "no_cache"
    df["cause"] = pd.Categorical(df.cause, [c for c in ORDER if (df.cause == c).any()]); df["inner"] = inner
    out = a.out or a.strip_csv.replace("_strip.csv", "_causes.csv"); df.to_csv(out, index=False)
    report(df, a, a.report or out.replace(".csv", ".txt"), out)
    if a.sel_dir:
        Path(a.sel_dir).mkdir(parents=True, exist_ok=True)
        for c in CROSS:
            d = df[df.cause == c]
            d[["orbit", "blk", "j", "km2", "frac_in", "n_blocks", "n_missing"]].assign(group=c).to_csv(Path(a.sel_dir) / f"{c}.csv", index=False)
        print("selections:", Path(a.sel_dir), flush=True)


def report(df, a, dest, out=None):
    lines = []
    def say(s=""):
        print(s, flush=True); lines.append(s)
    pct = lambda n, m: f"{100 * n / max(m, 1):3.0f}%"
    miss = df.cause != "detected"
    say(f"== official plumes >= {a.min_km2:.0f} km2: n {len(df)} | product whole-plume x every touched block (IoU > {a.iou}, score > 0.5): detected {int((~miss).sum())} ({pct((~miss).sum(), len(df))}), not detected {int(miss.sum())}")
    inb, cro = miss & df.inner, miss & ~df.inner
    say(f"   not detected, inside one block: {int(inb.sum())} ({pct(inb.sum(), miss.sum())} of the misses), of which {int((inb & df.cross_block).sum())} touch the edge with >= {100 * a.edge_share:.0f}% of their area inside -- the detector"
        " (raw proposals with score > 0.2):")
    for c in INNER:
        n = int((df.cause == c).sum())
        if n:
            e = df[df.cause == c]
            extra = f" | median score of the matching proposal {e.raw_best_score.median():.2f} | raw union covers {100 * e.raw_cov20.median():.0f}%" if c in ("low_score", "fragments") and e.raw_best_score.notna().any() else ""
            say(f"      {c:18s} n {n:4d} ({pct(n, miss.sum())} of the misses, {pct(n, len(df))} of all) | " + " ".join(f"{l} {int((e['size'] == l).sum())}" for l in LABELS) + f" | train {int((e.split == 'train').sum())} / held-out {int((e.split != 'train').sum())}{extra}")
    say(f"   not detected, crossing a block edge: {int(cro.sum())} ({pct(cro.sum(), miss.sum())} of the misses) -- the block-by-block pipeline:")
    for c in CROSS:
        n = int((df.cause == c).sum())
        if n:
            e = df[df.cause == c]
            say(f"      {c:18s} n {n:4d} ({pct(n, miss.sum())} of the misses, {pct(n, len(df))} of all) | " + " ".join(f"{l} {int((e['size'] == l).sum())}" for l in LABELS)
                + f" | in-block part found by its own block: {pct(int((e.nogate_clip > a.iou).sum()), n)} | median in-block share {100 * e.frac_in.median():.0f}%")
    say("\n   n by cause (rows) and official area (columns):")
    say(pd.crosstab(df.cause, df["size"]).to_string())
    say("\n   detected share by area: " + " | ".join(f"{l}: {pct(int(((df['size'] == l) & ~miss).sum()), int((df['size'] == l).sum()))} (n {int((df['size'] == l).sum())})" for l in LABELS))
    if a.before and Path(a.before).resolve() != Path(out).resolve():
        b = pd.read_csv(a.before, dtype={"orbit": str}); b["orbit"] = b.orbit.str.zfill(6)
        was = "detected" if "cause" in b else "nogate_any"
        if was != "detected":
            b["cause"] = np.where(b.nogate_any > a.iou, "detected", "not detected")
        m = df.reset_index().merge(b[["orbit", "blk", "j", "cause"]].rename(columns={"cause": "earlier"}), on=["orbit", "blk", "j"], how="left")
        now = m.cause.astype(str) == "detected"
        say(f"\n== compared with {Path(a.before).name} ({int(m.earlier.notna().sum())} of {len(m)} plumes in both tables): earlier cause -> detected now")
        for c, e in m.groupby("earlier"):
            say(f"      {str(c):20s} n {len(e):4d} | detected now {100 * (e.cause.astype(str) == 'detected').mean():3.0f}%")
        both = m.earlier.notna()
        say(f"   detected then {100 * (m.earlier[both] == 'detected').mean():.0f}% -> now {100 * now[both].mean():.0f}% | newly detected {int(((m.earlier != 'detected') & now & both).sum())}, newly missed {int(((m.earlier == 'detected') & ~now & both).sum())}")
    Path(dest).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
