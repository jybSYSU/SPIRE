#!/usr/bin/env python3
"""Two-stage candidate verifier for fire-driven plume detection (trained by train_verifier.py).

Stage 1 (appearance + shape, every candidate)  -> p(plume)
Stage 2 (stage-1 top-k + MINX replica physics)  -> final score
Features are shared by training and inference; `rank` runs the full pipeline on a candidate list.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths as PATHS  # noqa: E402
from pathlib import Path

import joblib
import numpy as np

MODEL = PATHS.WEIGHTS / "verifier.pkl"
KINDS = ("point", "box12", "box25", "box45", "amg")   # prompt kinds (one-hot); amg = SAM's unprompted masks
S1 = ["sam", "log_area", "elong", "onesided", "log_length", "log_width", "n_cells", "fire_dist", "smoke", "smoke_out", "agree", "unet_frac", "n_fires_in", "log_frp"] + \
      [f"k_{k}" for k in KINDS] + ["smoke_p10", "ring_smoke", "solidity", "elev_scan"]      # the last ones: rows without them carry NaN
S2 = ["s1"] + S1 + ["elev_frac", "h0_km", "h0_mad", "cams", "pass1"]        # stage 2 sees everything
GOOD = 0.3
# monotonic constraints (sign per feature of S1 / S2; 0 = free): the physical priors the models may not unlearn —
# smoke inside (+), smoke continuing outside the boundary (-), U-Net agreement (+), elevated stereo points (+)
MONO1 = dict(smoke=1, smoke_out=-1, agree=1, unet_frac=1, smoke_p10=1, ring_smoke=-1, elev_scan=1)
MONO2 = dict(s1=1, smoke=1, agree=1, elev_frac=1, cams=1, pass1=1, smoke_p10=1, ring_smoke=-1, elev_scan=1)


def monotonic(names, mono):
    """sklearn monotonic_cst list for a feature list (None when unconstrained)."""
    return None if not mono else [mono.get(n, 0) for n in names]


def load(path=MODEL):
    return joblib.load(path)


def feat1(c):
    return [c.get("sam", 0) or 0, np.log1p(c.get("area") or 0), c.get("elong") or 0, c.get("onesided") or 0, np.log1p(c.get("length") or 0), np.log1p(c.get("width") or 0),
            c.get("n_cells") or 0, c.get("fire_dist") or 0, c.get("smoke") or 0, c.get("smoke_out") or 0, c.get("agree") or 0, c.get("unet_frac") or 0,
            c.get("n_fires_in") or 0, np.log1p(c.get("frp") or 0)] + [1.0 if c.get("kind") == k else 0.0 for k in KINDS] + \
            [np.nan if c.get(k) is None else c[k] for k in ("smoke_p10", "ring_smoke", "solidity", "elev_scan")]


def stage2_feats(c, s1):
    """Everything known about a candidate once it has its physics: the stage-1 features, the stage-1 score,
    and the MINX replica zero-wind physics."""
    d = dict(zip(S1, feat1(c)))
    d.update(s1=s1, elev_frac=c["elev_frac"] if c.get("elev_frac") is not None else np.nan,
             h0_km=(c["h0_med"] or 0) / 1000 if c.get("h0_med") is not None else np.nan,
             h0_mad=c["h0_mad"] if c.get("h0_mad") is not None else np.nan,
             cams=c["cams"] if c.get("cams") is not None else np.nan,
             pass1=c["pass1"] if c.get("pass1") is not None else np.nan)
    return d


def feat2(c, s1, names=None):
    d = stage2_feats(c, s1)
    return [d[n] for n in (names or S2)]


def score(model, X):
    """p(class) for a classifier, the prediction for a regressor (both trained by train_verifier.py)."""
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.predict(X)


def rank(cands, model, top=30, physics=None):
    """Stage-1 scores for all candidates; physics on the top-k (through `physics(cand)` if given); stage-2
    scores.  Each candidate gets 's1' and (if in the top-k and with physics) 's2'.  Returns the top-k list
    sorted by s2 (candidates whose physics failed last)."""
    if not cands:
        return []
    s1 = score(model["m1"], np.array([feat1(c) for c in cands], float))
    for c, p in zip(cands, s1):
        c["s1"] = float(p)
    order = np.argsort(-s1)
    topk = [cands[i] for i in order[:top]]
    for c in topk:
        if c.get("elev_frac") is None and physics is not None:
            c.update(physics(c))
    done = [c for c in topk if c.get("elev_frac") is not None]
    if done:
        for c, p in zip(done, score(model["m2"], np.array([feat2(c, c["s1"]) for c in done], float))):
            c["s2"] = float(p)
    topk.sort(key=lambda c: -(c.get("s2") if c.get("s2") is not None else -np.inf))
    return topk
