#!/usr/bin/env python3
"""Across-the-track summary of a calipso_compare.py table: per intersection, the intersections both sources share, and
all the intersections of each source (2026-12-22).

Same rule as the manuscript: dominant aerosol layer of the nearest profile, a point within 5 km of the track counts as
inside when its wind-corrected height lies within 50 m of the layer's base and top, points whose nearest profile has no
aerosol layer are not counted, every point of a detection file counts once.  With --events (the table given to
calipso_compare.py --events, one row per event in the order of the events) the intersections are also summarised by
the class of their block.

usage: python calipso_x_summary.py results_auto/calipso_compare_x0811.csv [--dist 5] [--events events.csv] [--out report.txt]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import paths as PATHS  # noqa: E402

TOL = 0.05


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("table"); ap.add_argument("--dist", type=float, default=5.0); ap.add_argument("--events", default=None); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    P = pd.read_csv(a.table if Path(a.table).exists() else PATHS.OUT / a.table)
    U = P.drop_duplicates(["rule", "src", "det_file", "pt"])
    Q = {}
    for src in ("automatic", "official"):
        q = U[(U.rule == "dominant") & (U.src == src) & (U.dist > 0) & (U.dist <= a.dist) & U.cal_top.notna()].copy()
        q["inside"] = (q.wwnd >= 1000 * (q.cal_base - TOL)) & (q.wwnd <= 1000 * (q.cal_top + TOL))
        Q[src] = q
    cls = None
    if a.events:                                                     # calipso_compare.py numbers its events in the order of (granule, profile)
        t = pd.read_csv(a.events if Path(a.events).exists() else PATHS.OUT / a.events, dtype={"orbit": str})
        t["profile"] = t.profile.astype(int)
        cls = t.drop_duplicates(["granule", "profile"]).sort_values(["granule", "profile"]).reset_index(drop=True)["where"].to_dict()
    ev = {s: q.groupby("event")["inside"].agg(["count", "sum", "mean"]) for s, q in Q.items()}
    shared = sorted(set(ev["automatic"].index) & set(ev["official"].index))
    L = [f"== {a.table}: points within {a.dist:g} km of the track, dominant layer, tolerance {1000 * TOL:.0f} m",
         f"   intersections: automatic {len(ev['automatic'])}, official {len(ev['official'])}, shared {len(shared)}",
         "", "   event | automatic inside/points (share) | official inside/points (share)" + (" | block" if cls else "")]
    for e in sorted(set(ev["automatic"].index) | set(ev["official"].index)):
        c = []
        for s in ("automatic", "official"):
            r = ev[s].loc[e] if e in ev[s].index else None
            c.append(f"{int(r['sum']):4d}/{int(r['count']):<4d} ({100 * r['mean']:5.1f}%)" if r is not None else "   --           ")
        L.append(f"   E{int(e):03d} | {c[0]} | {c[1]}" + (f" | {cls.get(int(e), '?')}" if cls else ""))

    def block(name, sel_a, sel_o):
        if not sel_a and not sel_o:
            return
        L.append("")
        L.append(f"   {name}")
        for s, sel in (("automatic", sel_a), ("official", sel_o)):
            q = Q[s][Q[s].event.isin(sel)]
            if not len(q):
                continue
            pe = q.groupby("event")["inside"].mean()
            L.append(f"      {s:9s} pooled {int(q['inside'].sum()):4d}/{len(q):<4d} = {100 * q['inside'].mean():5.1f}% | mean over intersections {100 * pe.mean():5.1f}% | "
                     f"intersections {len(pe)}")

    block(f"shared intersections ({len(shared)})", shared, shared)
    block("all intersections of each source", list(ev["automatic"].index), list(ev["official"].index))
    if cls:
        for k in ("digitised", "neighbour", "library orbit"):
            ea = [e for e in ev["automatic"].index if cls.get(int(e)) == k]
            eo = [e for e in ev["official"].index if cls.get(int(e)) == k]
            block(f"class {k}: shared {len(set(ea) & set(eo))}, automatic {len(ea)}, official {len(eo)}", ea, eo)
    text = "\n".join(L)
    print(text)
    if a.out:
        open(a.out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
