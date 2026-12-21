#!/usr/bin/env python3
"""Score a reading of the audit gallery (audit_gallery.py): what share of each group the reader took for smoke, and
what that means for the precision of the product.

usage: python audit_score.py --dir results_auto/audit --answers answers.csv
   answers.csv: lines "id,label" as the gallery's export button gives (or "id,index").

Three groups are scored separately because an unmatched detection means different things in a digitised block (the
operator saw the scene and did not digitise this: likely a false alarm or a fragment) and in a neighbour block (the
library holds nothing there: likely a plume nobody digitised).  The product's precision is then re-estimated by
counting every unmatched detection as smoke with the share its group got; the intervals are binomial (Wilson).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths as PATHS  # noqa: E402
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

A = PATHS.OUT
LABELS = ["clear smoke plume", "thin or diffuse smoke", "partly smoke (too large, or mixed with other things)", "not smoke (cloud, shadow, surface)", "cannot tell"]
GROUPS = ("unmatched, library block", "unmatched, neighbour block", "matched")


def wilson(k, n):
    if not n:
        return (np.nan, np.nan)
    z, p = 1.96, k / n
    return (100 * (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n),
            100 * (p + z * z / (2 * n) + z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(A / "audit")); ap.add_argument("--answers", required=True); ap.add_argument("--tags", default=None)
    a = ap.parse_args()
    key = pd.read_csv(Path(a.dir) / "key.csv", dtype={"orbit": str, "id": str})
    ans = {}
    for line in open(a.answers, encoding="utf-8"):
        if "," in line:                                                    # "id,label" as the gallery's export button gives it
            i, v = line.strip().split(",", 1); ans[i] = v
    key["label"] = [ans.get(str(i).strip().zfill(3), "").strip() for i in key.id]
    def cls(v):
        return int(v) if v.isdigit() else (LABELS.index(v) if v in LABELS else -1)
    key["c"] = key.label.map(cls)
    done = key[key.c >= 0]
    L = [f"== audit: {len(done)} of {len(key)} tiles read ({Path(a.answers).name})"]
    share = {}
    for g in GROUPS:
        q = done[done.group == g]; n = len(q)
        if not n:
            continue
        smoke = int((q.c <= 1).sum()); part = int((q.c == 2).sum()); notsmoke = int((q.c == 3).sum()); dont = int((q.c == 4).sum())
        lo, hi = wilson(smoke, n - dont)
        share[g] = (smoke / max(n - dont, 1), smoke / max(n, 1), (smoke + part) / max(n - dont, 1))
        L.append(f"   {g:28s} n {n:3d}: smoke {smoke:3d}, partly {part:3d}, not smoke {notsmoke:3d}, cannot tell {dont:3d}"
                 f" | smoke among the decidable {100 * smoke / max(n - dont, 1):3.0f}% [{lo:3.0f}, {hi:3.0f}] (n {n - dont}), of all {100 * smoke / n:3.0f}%")
    if a.tags and len(share) == 3:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from product_validate_strip import load_product
        det = pd.read_csv(A / f"product_{a.tags.replace(',', '+')}_strip_dets.csv", dtype={"orbit": str})
        det["blk"] = det.blk.astype(int); det["orbit"] = det.orbit.str.zfill(6)
        lib = set(load_product("v2"))
        unm = det["any"] <= 0.3
        N = {"matched": int((~unm).sum()),
             "unmatched, library block": int((unm & np.array([(o, int(b)) in lib for o, b in zip(det.orbit, det.blk)])).sum()),
             "unmatched, neighbour block": int((unm & np.array([(o, int(b)) not in lib for o, b in zip(det.orbit, det.blk)])).sum())}
        n = sum(N.values())
        L.append(f"   product {a.tags}: {n:,} detections ({N['matched']:,} matched, {N['unmatched, library block']:,} unmatched in library blocks, {N['unmatched, neighbour block']:,} in neighbour blocks)")
        L.append(f"   share of all detections a reader would call smoke, by the group shares (smoke + partly at half weight)")
        for name, k in (("smoke only", 0), ("cannot tell counted as not smoke", 1), ("smoke + partly", 2)):
            v = sum(N[g] * share[g][k] for g in GROUPS) / n
            L.append(f"      {name:32s} {100 * v:5.1f}%   [" + ", ".join(f"{g.split(',')[0].split()[0]} {100 * N[g] * share[g][k] / n:4.1f}" for g in GROUPS) + " points]")
        L.append(f"   for comparison: against the library, {100 * N['matched'] / n:.1f}% of the detections match a digitised plume")
    print("\n".join(L), flush=True)
    Path(a.answers).with_name(Path(a.answers).stem + "_score.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
