# Model weights

SPIRE 1.1 uses the detector of SPIRE 1.0, `det_rcnn_best_v2.pt`; it was not retrained. The file is not in this public repository: by the authors' decision of December 2026 it is added when the manuscript is submitted. It is part of the authors' archival package, where it is covered by the top-level `MANIFEST.txt`.

| File | Size | SHA-256 | Role |
|---|---:|---|---|
| `det_rcnn_best_v2.pt` | 176,229,530 bytes | `b93f0e6cd99d62be623e5238a8c2b09ece367d5dab31652d532eb1bd66955a5c` | Mask R-CNN smoke plume detector used by `code/auto_rcnn.py` (`--model`; default: this directory) |
| `verifier.pkl` | 2,006,017 bytes | `4017fbd8c96c3e2aeaa1be160613aab386e679fcaaf30e74957d025973e4751d` | verifier of the earlier two-stage chain (`code/verifier.py`); not used by SPIRE 1.0 or 1.1 |

Once obtained, place `det_rcnn_best_v2.pt` inside this directory (`weights/`) or point `MISR_WEIGHTS` to the directory that holds it, and verify the SHA-256 digest before running `code/auto_rcnn.py`. Without the file the chain cannot run; the scoring tools and the tables in `evaluation/` need no model (only the diagnostic tools that run the detector again do: `lowthr_run.py`, `area_threshold_check.py`, `plume_rescore.py`, `cal_look.py`, `bigplume_*.py`).
