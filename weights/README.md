# Model Weights

Trained detector weights are **not** stored directly in this Git repository and will be published separately (via GitHub Releases / Zenodo) after manuscript submission.

## Expected Files for SPIRE v1.0

| File | Size | SHA-256 | Role |
|---|---:|---|---|
| `det_rcnn_best_v2.pt` | 176,229,530 bytes (~168 MiB) | `b93f0e6cd99d62be623e5238a8c2b09ece367d5dab31652d532eb1bd66955a5c` | Mask R-CNN smoke plume detector used in `auto_rcnn.py` |
| `verifier.pkl` | 2,006,017 bytes (~1.9 MiB) | `4017fbd8c96c3e2aeaa1be160613aab386e679fcaaf30e74957d025973e4751d` | Legacy physical verifier (earlier two-stage chain; unused by `auto_rcnn.py`) |

Once obtained, place `det_rcnn_best_v2.pt` inside this directory (`weights/`) or point `MISR_WEIGHTS` to the directory containing it, and verify the SHA-256 digest before running `code/auto_rcnn.py`.
