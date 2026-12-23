# SPIRE

> **SPIRE** — Stereo Plume Injection-height Retrieval Engine; formerly released as `misr_smoke_chain`. This release replaces the fixed score threshold of the earlier products by an area-adaptive one, corrects the selection of the active fires, and ships the evaluation code with which its numbers were computed.

**Citation.** If you use SPIRE or its outputs, please cite: Jin, Y., Huang, H., Liu, J., Shi, Y., Li, S., Li, L., Zhang, Y., Deng, Y., & Lei, W. (2026). *SPIRE: An open pipeline for automated smoke plume detection, transport direction, and wind-corrected stereo height retrieval from MISR* (software, v1). Manuscript in preparation for *Environmental Modelling & Software*.

**Licence.** BSD 3-Clause (`LICENSE`). Third-party notices are collected in the top-level `NOTICE.md`; the stereo core in `code/minx_python/` keeps the Caltech/JPL licence of MINX (`code/minx_python/LICENSE.txt`, `code/minx_python/NOTICE.md`).

**Model weights.** The detector is `det_rcnn_best_v2.pt` (it was not retrained). The weight file is not in the public repository: by the authors' decision of December 2026 it is added when the manuscript is submitted. Its size and SHA-256 digest are in `weights/README.md`.

Fully automatic smoke plumes in MISR imagery: where the plumes are, how high they are, and which way the wind carries them.
For one MISR block the chain

1. **detects** plumes with a Mask R-CNN on the red-green-blue true colour of the nadir (An) camera (275 m, 512 lines x 2048 samples);
2. **finds the source and the transport direction** of every plume from the active fires of the day (MODIS on Terra or Aqua) and the plume's axis;
3. **retrieves heights** with a Python replica of the stereo wind-corrected height of MISR INteractive eXplorer (MINX): for points on a 1.1 km grid inside the polygon, image patches are matched in the forward and aft cameras along the epipolar lines, combined into a height above the terrain, and corrected for the wind along the direction line.

Nothing is drawn by hand. The detector was trained on the polygons of the official MINX smoke-plume digitisations (MISR Plume Height Project, 2008-2011 and 2017-2018), and the whole chain is evaluated against them (section 8).

## 1. What changed from the fixed-threshold release

1. **Operating point.** A candidate is kept when its detector score is above 0.3 and its polygon is smaller than 500 km², or above 0.5 otherwise (`--tau 0.3 --area-tau 0.3/0.5 --area-cut 500`). The fixed-threshold products kept scores above 0.5 only. Over the complete library this raises the share of digitised plumes found from 58.7 % to 69.3 % and lowers the share of detections that match a digitised plume from 57.7 % to 46.8 % (section 8). The detector, the containment exception to the non-maximum suppression and the height stage are unchanged.
2. **Fire selection.** Every active fire that lies in the block (with a margin of 40 samples and 40 lines) is taken into account. The original fire selection first dropped the fires farther than 3 degrees in longitude or in latitude from the mean position of the block; a block is about 560 km wide, so beyond about 32 degrees of latitude this removed the fires near its cross-track edges (in 16.5 % of the library blocks and 13.1 % of the neighbour blocks the list of fires differs; `evaluation/fire_rule_blocks_v11.txt`). `--fire-prefilter 3.0` gives the earlier rule again. On the library the correction adds and removes no detection and leaves every outline unchanged (`evaluation/fire_rule_changes_v11.txt`); recall, catalogue-match precision and F1 with their intervals are those of the products made before the correction, and the other numbers of section 8 change by at most 12 matched pairs, 0.2 m or one unit of the last printed digit (`evaluation/fire_rule_effect_v11.txt`).
3. **Evaluation code.** The package now holds the code with which its numbers were computed. The whole-plume scoring of the fixed-threshold package (`product_validate_strip.py`) lacked the correction for the column stagger between neighbouring blocks with which the released fixed-threshold numbers had been computed: run on the fixed-threshold products, it gives 36 % instead of 42.5 % for the plumes crossing a block edge. The corrected scoring is included, and `areav1_gate_audit.py` reproduces the intervals released with the fixed-threshold products before it computes anything else.
4. **Failure states.** A detection for which the height stage finds no grid point inside the polygon, or no retrieved point, is kept in the output with that status (`no_grid_points`, `no_retrieved_points`; `below_gate` for fewer than three wind-corrected heights, `ok` otherwise). In the fixed-threshold products 495 such detections raised an exception and were absent from the evaluation tables. No detection of the products of this release carries an exception.
5. **One source.** The package is built by a script from the developers' working tree, applying a fixed list of substitutions (the absolute paths of the development machine become the variables of `paths.py`). The fixed-threshold package had been assembled by hand, and a few corrections existed in the public copy only or in the working copy only.
6. **Tools.** Added `product_audit.py` (a product against its list of blocks), `product_reconcile.py` (two products detection by detection), `areav1_gate_audit.py` (the operating points against each other, with intervals), `fire_rule_changes.py` (what the fire selection changed), `month_report.py` (a month without a reference) and the tools of the threshold study (`lowthr_*.py`, `area_threshold_check.py`). `paths.py` is imported as `PATHS` (the name `P` is a local variable in several modules). `rerun_heights_tf.py`, the repair script of the terrain-writer fix of November 2026, is not carried forward; it remains in the earlier fixed-threshold release.

## 2. Contents

```
code/                 the chain and its evaluation tools (flat Python modules; paths.py holds every location)
code/minx_python/     the replica of MINX's stereo core (minxpy), with the licence of the original (LICENSE.txt, NOTICE.md)
weights/              README.md with the sizes and SHA-256 of the model files (the files follow when the manuscript is submitted)
LICENSE               BSD 3-Clause
NOTICE.md             third-party notices
examples/             the output of one block (O053750-B087) and its row
evaluation/           the tables of the manuscript: detection, heights, blind readings, four-group experiment, July 2021, CALIOP.
                      The public repository holds the reports, audits and summaries; the row-level tables (82 MB) are in the
                      authors' archival package (evaluation/README.md says which)
requirements.txt      the packages and versions the products were made with
MANIFEST.txt          sha256 and size of every file of the package it is in
```

## 3. Requirements

Python 3.10 with the packages of `requirements.txt` (numpy, pandas, OpenCV, PyTorch with torchvision, Pillow, pyhdf, joblib, scikit-learn, scipy, tqdm, matplotlib).
`auto_rcnn.py` needs a GPU with CUDA for the detector and takes about 1.3 GB of its memory per process. With four to six processes on the development machine, the middle 80 % of the 2,703 library blocks that were run again for this release took 8-42 s each (median 19 s, at most 158 s).

## 4. Configuration

Every location is an environment variable; the defaults are the layout of the machine the chain was developed on.

| variable | default | holds |
|---|---|---|
| `MISR_L1B2` | `/mnt/nas/16T_new/MISR_smoke_high/misr_9cam_all` | one directory per orbit (`<orbit>/`) with the nine `MISR_AM1_GRP_TERRAIN_GM_P<path>_O<orbit>_<camera>_F03_0024.hdf` files and the geometry file `MISR_AM1_GP_GMP_P<path>_O<orbit>_F03_0013.hdf`; the AGP files in `agp/MISR_AM1_AGP_P<path>_F01_24.hdf` |
| `MISR_FIRES` | `/mnt/nas/16T/wildfire` | `MODIS/<year>.csv`: the yearly CSV of the MODIS active-fire product, one fire per line with `latitude, longitude, acq_date` (UTC date), `acq_time` (UTC, hhmm), `satellite` (`Terra` or `Aqua`), `frp`, `confidence`, `daynight` |
| `MISR_CHAIN_HOME` | `/mnt/ssd2/minx_auto` | results (`results_auto/`) and caches (`det/rgb/`: the true colour of every block seen) |
| `MISR_WEIGHTS` | `<package>/weights` | the detector |
| `MISR_PROJECT` | `/mnt/nas/16T/jupyter/MISR_smoke_high/PlumeHeightProject` | the official MINX library and its index: evaluation only |
| `CALIPSO_DIR` | `/mnt/nas/16TA` | CALIPSO 5 km aerosol profile products: independent check only |
| `MISR_MINXPY` | `<package>/code/minx_python` | the stereo core |
| `MISR_MODELS`, `MISR_TERRAIN` | `/mnt/ssd2/models`, `/mnt/ssd2/MISR_smoke_high/minx_test/TERRAIN` | models and terrain of the earlier chains (not used by the current chain) |

Example: `MISR_L1B2=/data/misr MISR_FIRES=/data/fires MISR_CHAIN_HOME=/data/chain python code/auto_rcnn.py ...`
An empty `MISR_CHAIN_HOME` is enough to start: its directories are made as needed, and an explicit `--blocks` list needs no library index.

## 5. Running

```
python code/auto_rcnn.py --orbit 053750 --block 87 --tau 0.3 --area-tau 0.3/0.5 --area-cut 500 --gate 3     # one block
python code/auto_rcnn.py --product --blocks list.txt --tau 0.3 --area-tau 0.3/0.5 --area-cut 500 --gate 3 --tag myrun --part 0/4 --resume
python code/month_report.py --product results_auto/product_myrun_p*.jsonl --month 2021-07 --out-prefix results_auto/myrun   # one line per detection and the month's summary
```

- `--tau`, `--area-tau`, `--area-cut`: the score thresholds below and above the given polygon area (km²). The rule is applied to the unrounded score before the non-maximum suppression; `--tau 0.5` alone is the operating point of the fixed-threshold products.
- `--gate`: the least number of wind-corrected heights a detection needs to count as a plume with a height (3).
- `--contain 0.8/1.5`: an exception to the non-maximum suppression that keeps the whole extent of a large plume when a dense piece of it scores higher (on by default; `--contain 0` switches it off). As under the fixed threshold, a piece counts as dense only if it scores above 0.5.
- `--fire-prefilter DEG`: the fire selection of the products up to December 2026 (3.0 reproduces them). Default: every fire of the block.
- The fires come from MODIS on Terra within an hour of the block, or else from Aqua within three hours.
- `--part i/n` splits a list into parts that can run in parallel; `--resume` continues a part.
- An orbit is six digits (`053750`), a block 1-180. The date and time of a block follow from its orbit number (Terra repeats its orbit every 16 days) and the path likewise; nothing else is needed as input.

## 6. Outputs

Per block, one row in `results_auto/rcnn_<tag>.jsonl` (or `product_<tag>_p<i>.jsonl` in product mode) with, per detection: the polygon (sample, line at 275 m), the detector score, the area of the polygon, the transport azimuth, the source (longitude, latitude), the number of wind-corrected and zero-wind heights, their medians in metres above the terrain, the status (`ok`, `below_gate`, `no_grid_points`, `no_retrieved_points`) and whether it passes the gate.
Per plume, in `results_auto/O<orbit>-B<block>_<tag>/p<nn>/`: a MINX input file (polygon, direction line), a CSV with every point that has a height (longitude, latitude, terrain, height without and with wind correction, the along- and across-wind components) and a map; per block a block map.
`product_report.py` collects the rows into one line per plume and a GeoJSON of the polygons, with a summary by month (blocks run, detections, gate pass rate, heights). `month_report.py` makes the summary of one month without a manual reference from the product rows alone (blocks run, errors, detections by number of wind-corrected heights, height distribution, gate rate by fire association).
These are automated detections, not manually verified plumes: 46.8 % of them match a digitised plume of the library.

## 7. Example

`examples/` holds block 87 of orbit 053750 (25 January 2010, 08:36 UTC, path 174): 14 detections, 10 of them with a score of 0.5 or more (these are the 10 detections of the earlier fixed-threshold example, with the same polygons, scores and heights) and 4 added by the lower threshold (26, 37, 240 and 351 km²); 13 pass the height gate; 1,826 points of which 635 have a wind-corrected height. The row is `examples/O053750-B087_row.jsonl`. The command is the first one of section 5.

## 8. How it performs

Against the official MINX library, 42,881 digitised plumes in 16,415 blocks, with the products of this code at the released operating point (area-adaptive thresholds; `evaluation/v11_gate_audit.md`):

| | Fixed threshold 0.5 | **SPIRE** | 95 % interval of SPIRE, dates resampled |
|---|---|---|---|
| plumes detected (intersection over union > 0.3 with a digitised plume) | 58.7 % | **69.3 %** | 68.2 - 70.3 |
| plumes detected with at least three wind-corrected heights | 54.1 % | **62.4 %** | 61.3 - 63.5 |
| digitised plumes crossing a block edge detected | 42.5 % | **55.8 %** | 54.0 - 57.5 |
| digitised plumes inside one block detected | 60.7 % | **71.0 %** | 69.9 - 72.2 |
| digitised plumes of at least 1000 km2 detected | 62.2 % | **63.5 %** | 60.1 - 66.9 |
| digitised plumes smaller than 50 km2 detected | 39.4 % | **54.0 %** | paired gain 14.6 [13.9, 15.3] points |
| plumes detected in held-out test set (365 blocks, 110 unseen orbits, n = 1,214) | 64.6 % | **72.7 %** | 66.2 - 79.5 |
| detections that match a digitised plume | 57.7 % | **46.8 %** | 45.9 - 47.7 |
| detections that match, at the three-height gate | 63.9 % | **56.4 %** | 55.4 - 57.5 |
| detections matching manual catalogue in held-out test set (n = 1,758 at 0.5, 2,735 at SPIRE) | 51.9 % | **41.6 %** | 37.5 - 46.1 |
| F1 without the gate / with the gate | 58.2 % / 58.6 % | **55.9 % / 59.3 %** | 55.2 - 56.5 / 58.6 - 59.9 |

The paired gain in recall is 10.6 points [10.2, 11.0] (4,553 plumes gained, none lost); it is largest for the smallest plumes (14.6 points below 50 km²) and for the plumes crossing a block edge (13.2 points [12.3, 14.3]), and zero above 2,000 km², where the threshold stays at 0.5.

Heights, 38,541 matched pairs (36,567 with a valid height difference) against MINX: median difference +27 m [24, 30], centred median absolute deviation (MAD) 102 m [100, 104], 80.4 % [79.7, 81.0] within 250 m. For the detections above 0.5 alone (27,972 pairs) the values are those of the fixed threshold: +28 m [25, 31], 98 m [96, 101], 81.4 % [80.7, 82.1]. For the added detections (0.3-0.5; 8,595 pairs): +22 m [17, 27], 115 m [111, 119], 77.2 % [76.1, 78.1] within 250 m.
Transport direction: within 15 degrees of the operator's line for 82.3 % [81.6, 82.8] of the pairs, within 30 degrees for 92.2 % [91.8, 92.6] (n = 38,530); for the added detections 75.3 % and 88.2 %.

July 2021, a month without a manual reference (`evaluation/v11_2021_07_summary.txt`): of 4,415 candidate blocks in 401 orbits, one orbit lacks MISR imagery and the other 4,404 blocks ran with no block-level or detection-level error. SPIRE holds 5,659 detections there, the 3,238 of the fixed threshold (same scores and outlines) and 2,421 added ones; 3,439 (60.8 %) pass the height gate (fixed threshold: 2,336, 72.1 %), with a median gated height of 789 m (interquartile range 539-1,235 m; fixed threshold: 800 m, 561-1,200 m). Detections with an active fire inside the polygon (3,095) or near it (421) pass the gate in 80.1 % and 83.6 % of the cases (median 754 m and 799 m), those without a fire (2,143) in 28.4 % (median 1,157 m); among the added detections 45.5 % pass the gate (753 m).

What these numbers mean and do not mean:

- The reference is MINX itself. The comparison measures agreement with the operators' digitisations, not truth. Of the 83,890 detections in the whole-plume tables (81,506 in the library blocks and 2,384 in neighbouring blocks around plumes crossing an edge), 46.8 % match a digitised plume; that is a lower bound on the share that is smoke.
- Two blind readings were made by a single reader. In the first (210 detections of the fixed-threshold operating point: 70 matched, 70 unmatched in a digitised block, 70 in an undigitised neighbouring block) the reader identified smoke in 94.1 % [86, 98] (64/68) of the decidable matched detections, 86.0 % [75, 93] (49/57) of the decidable unmatched detections in digitised blocks and 83.1 % [72, 91] (49/59) in neighbouring blocks; 26 of the 210 could not be judged. In the second (200 detections with scores between 0.3 and 0.5, 25 in every class of size and score) 162 of the 194 decidable tiles were smoke: 96 % below 50 km², 91 % at 50-100 km², 90 % at 100-500 km² and 58 % from 500 km² (6 could not be judged). Applying these shares by class of size and score, with the rule of `lowthr_rules.py`, gives 91.5 % smoke among the 81,506 detections of the library blocks (90.7 % at 0.5 and above, 92.9 % among the added ones; last table of `evaluation/v11_gate_audit.md`). The second reading was made before the thresholds were chosen and is what they were chosen on; no independent reading of the finished product has been made, and inter-rater reliability is not established.
- The chain works block by block. A plume that straddles the boundary between two MISR blocks is cut; 55.8 % of these plumes are found, against 71.0 % of those inside one block.
- The products of this release hold the 59,511 detections of the fixed-threshold products (495 of them had raised an exception there) and 42,121 added ones (`evaluation/01_spire_v11_audit.json`, `detection_census_1_0_against_1_1`). Of the library detections added by the lower threshold, 61.8 % [61.2, 62.3] pass the height gate (83.1 % [82.7, 83.4] of those above 0.5); below 50 km² 47.6 %, at 100-500 km² 74.1 %. Nothing changed above 500 km², where the threshold stays at 0.5. A score is stored rounded to three decimals; 74 added detections read 0.500 (their unrounded score lies between 0.4995 and 0.5) and are counted with the added ones everywhere.
- Scored profile by profile along the lidar track of the 22 digitised blocks it crosses (715 profiles; `evaluation/calipso_track/`): the detections of SPIRE lie on 11 of the 70 profiles where CALIOP classified a smoke layer (15.7 %; 8 of them inside a gated detection) and on 4 of the 136 clear profiles (2.9 %); the digitised polygons of MINX on 4 (5.7 %) and 2 (1.5 %). Within 2.75 km of an outline the shares are 27.1 % against 11.4 % over smoke and 4.4 % against 1.5 % over clear profiles. The fixed threshold gave 12.9 % (18.6 %) over smoke. Resampling the ten overpasses with smoke profiles gives wide intervals: 6-31 % for SPIRE and 0-16 % for MINX without the tolerance. Of the 30 points of SPIRE within 5 km of the track over smoke profiles, 60 % lie inside the lidar's aerosol layer (MINX: 49 points, 92 %). Both cover a small part of what the lidar sees along its track.
- In 277 blocks of 2017 and 2018 where the lidar saw smoke and nobody digitised a plume, SPIRE holds 91 detections (34 at 0.5 and above, as the fixed threshold; `evaluation/01_spire_v11_audit.json`), and they lie on the lidar track in 8 blocks (fixed threshold: 4): on 4 of the 968 profiles where the lidar saw smoke (0.4 %; fixed threshold: 2) and on none of the 750 clear profiles (as in the fixed-threshold products). The four blocks of the fixed threshold hold one plume from fires that the lidar confirms with a smoke layer 0.2-1.5 km high (the chain's heights there are mostly 0.9-1.4 km) and three false alarms: on bare blue ice of the Greenland ice sheet, on a road and a shoreline, and on a dark gap in a cumulus field. The four blocks added in this release hold detections scoring 0.35-0.48; read from quick-look images, not blind, three are fragments of cumulus clouds (one of them passes the height gate) and one a small bright patch at the edge of a cloud deck under which the lidar saw smoke, without a usable height. Elsewhere these blocks show haze, smoke inside cloud systems and high layers rather than single plumes, which the chain does not map. The gate of three heights does not remove such false alarms, so the chain is meant for blocks with fires, as it was run.
- Height differences come primarily from transport direction, not from plume extent. On 18,961 single-block digitised plumes passing all five controlled configurations (4,388 independent orbits; 95 % orbit-clustered bootstrap intervals), running `minxpy` directly on unchanged manual input files reproduces archived MINX to +26.2 m [23.8, 28.4] median offset and 73.2 m [71.2, 75.1] MAD (`OO - official`). Relative to `MM`, replacing only the extent (`AM - MM`) shifts height by 11.5 m [10.8, 12.1] MAD; replacing only the direction (`MA - MM`) by 32.2 m [31.2, 33.2] MAD; and replacing both (`AA - MM`) by 53.5 m [52.2, 54.8] MAD. Binned by the product's automatic direction error, `MA - MM` MAD rises from 25.3 m (≤5°) to 38.2 m (5–15°), 62.7 m (15–30°), and 119.7 m (>30°, 4.0 % of plumes). This experiment keeps the matched set of the fixed-threshold operating point.
- An independent check against CALIPSO is small. The candidate table (22 digitised blocks crossed by the lidar in June-August of 2017 and 2018; 29 candidate profiles in 18 overpasses; CALIPSO passes 16-18 minutes after Terra) leaves SPIRE and manual MINX 4 blocks with points of both within 5 km of the lidar track where the lidar saw an aerosol layer (`O099109-B034, O099124-B035, O099182-B034, O099342-B034`; points inside the layer with a tolerance of 50 m; `evaluation/calipso_compare_v11.txt`): SPIRE places 78/100 (78.0 %) pooled points there, 87.6 % with every block weighted equally (13/14, 8/9, 13/13, 44/64), manual MINX 156/168 (92.9 %) and 92.2 %. With the fifth block that each has on its own (O098629-B036, SPIRE 16/39 = 41.0 %; O098851-B035, MINX 56/65 = 86.2 %) the shares are 94/139 (67.6 %) and 78.3 % against 212/233 (91.0 %) and 91.0 %. For the fixed threshold the values were 77/99 (77.8 %) and 87.3 %, and 93/138 (67.4 %) and 78.0 %. One block is one intersection: the candidate profiles of a block are counted once (O099342-B034 has two of them, `E24` and `E25`, which earlier releases counted as two intersections). Four blocks cannot establish the vertical accuracy; they show that the automatic heights fall within the lidar's layers in these cases, less often than the manual ones. The same two tests on every block of the library orbits that the lidar track crosses (9,320 blocks, 286,695 lidar profiles; the blocks without a product row were run for this, tags `calx17`, `calx08`, `calx08b`) are in `evaluation/` (`calipso_crossings_lib*_complete.csv`, `calipso_compare_lib*_summary.txt`, `calipso_blind_lib*_b{0,10}.txt`).
- The numbers of this section are those of the corrected products. In the 4,852 blocks that were run again (4,831 with a different list of fires) the correction leaves the 16,115 detections in place with the same outlines; 28 of them newly pass the height gate and 17 cease to; the source fire moved by more than 1 km for 763 and the axis of the polygon turned by more than 15 degrees for 139; the wind-corrected median height of a detection is unchanged to within 100 m in 99.6 % of the cases (`evaluation/fire_rule_changes_v11.txt`). Evaluated with the same code before and after, recall, catalogue-match precision and F1 are identical with their intervals; the number of matched pairs with a valid height difference rises from 36,555 to 36,567, and no other number of this section moves by more than 0.2 m or one unit of its last digit (`evaluation/fire_rule_effect_v11.txt`).
- Run with this code at the fixed threshold 0.5 (detections with a stored score above 0.5), the plumes found are 59.0 % [57.8, 60.2] against 58.7 % released for the fixed threshold: the 49,803 library and 9,213 neighbouring detections of the fixed-threshold products that did not raise an exception are all there again with the same score and outline, and the 139 plumes gained (none lost) are matched by detections that had raised an exception in the fixed-threshold products.

## 9. Reproducing the fixed-threshold operating point

`--tau 0.5` with `--fire-prefilter 3.0` runs the operating point and the fire selection of the fixed-threshold products; the detection and height stages are the same code. The intervals and audit released with the fixed-threshold products are in `evaluation/` (`ci_v2+nb+v2c+nbc_date_stagger.txt`, `01_spire_v1_audit.json`); on the fixed-threshold products of the archival package `areav1_gate_audit.py` computes these intervals again before it turns to the area-adaptive operating point.

## 10. Evaluation tools (need the official library)

The scoring modes and the evaluation tools read the index of the official MINX library, `results_auto/library_index.json`: one row per digitised file. Build it once from the library with `python code/library_index.py` (the library is not part of this package; the build lists 85,750 files and took 28 minutes on a busy network disk). Without it the chain still runs; only the scoring is unavailable.

`product_validate_strip.py --tags <tags>` scores a product against the library, plume by plume over all the blocks it touches (a later tag's rows replace an earlier tag's rows for the same block); `ci_bootstrap.py --tags <tags> --pairs ...` adds intervals with whole dates resampled; `product_validate.py --tag <tags> --pairs ...` matches block by block and writes the table of the height and direction pairs; `areav1_gate_audit.py` sets two operating points against each other on the same plumes; `product_audit.py` checks a product against its list of blocks; `product_reconcile.py` compares two products detection by detection; `fire_rule_changes.py` reports what a changed setting did to the blocks that were run again; `product_report.py` and `month_report.py` summarise a product; `bigplume_causes.py --strip-csv ...` sorts the missed large plumes by cause; `fourgroup_test.py` separates the effect of the automatic extent from that of the automatic direction on the heights; `audit_gallery.py` / `audit_score.py` build and score a blind reading of detections; `lowthr_run.py`, `lowthr_rules.py`, `lowthr_height.py` and `area_threshold_check.py` are the tools of the threshold study; `calipso_scan.py`, `calipso_collocations.py`, `calipso_orbits.py`, `calipso_compare.py` and `terra_blocks.py` find and compare with CALIPSO overpasses; `calipso_blind.py` scores the chain profile by profile along the lidar track (it needs the CALIPSO granules, not only their index); `cal_gallery.py`, `cal_look.py` and `cal_curtain.py` draw such blocks.
The tables in `evaluation/` are described in `evaluation/README.md`.

## 11. Provenance

`MANIFEST.txt` lists every file with its sha256. The code is the state of the developers' working tree of 21 December 2026, built with the substitutions described in section 1, item 5; the detector is unchanged. Run from an empty working directory on 20 blocks of the library whose list of fires is the same under both rules (180 detections), the code reproduces the rows archived for those blocks in every field except the output directory and the run time, and all 540 per-detection files and the 20 block maps byte for byte; the summary of each block differs only in the output directory stored in its file paths and in one added key. Sixteen of the blocks that were run again for this release were run a second time from the package: identical rows (`evaluation/cleanroom_check_v11.txt`). Its scoring tools reproduce the archived tables of these products byte for byte and the intervals released with the fixed-threshold products. The public repository is https://github.com/jybSYSU/SPIRE (release tag `v1`). It holds the code, the example and the reports of `evaluation/`; the row-level tables and the detector are in the authors' archival package, which is deposited when the manuscript is submitted. `code/minx_python/` carries the Caltech/JPL licence of MINX and a notice of how it was ported; the rest of the package is under the BSD 3-Clause licence (`LICENSE`).
