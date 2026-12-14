# SPIRE 1.0

> **SPIRE** — Stereo Plume Injection-height Retrieval Engine; formerly released as `misr_smoke_chain`. The code and all reported evaluation numbers are unchanged.

**Citation.** If you use SPIRE or its outputs, please cite: Jin, Y., Huang, H., Liu, J., Shi, Y., Li, S., Li, L., Zhang, Y., Deng, Y., & Lei, W. (2026). *SPIRE: An open pipeline for automated smoke plume detection, transport direction, and wind-corrected stereo height retrieval from MISR* (software, v1.0). Manuscript in preparation for *Environmental Modelling & Software*.

**Licence.** BSD 3-Clause (`LICENSE`). The stereo core in `code/minx_python/` keeps the Caltech/JPL licence of MINX (`code/minx_python/LICENSE.txt`, `NOTICE.md`).

**Model weights.** The trained detector is **not** in this repository. It will be released via GitHub Releases / Zenodo once the manuscript is submitted; until then, request it from the corresponding author (see `weights/README.md` for file names, sizes and SHA-256).

Fully automatic smoke plumes in MISR imagery: where the plumes are, how high they are, and which way the wind carries them.
For one MISR block the chain

1. **detects** plumes with a Mask R-CNN on the red-green-blue true colour of the nadir (An) camera (275 m, 512 lines x 2048 samples);
2. **finds the source and the transport direction** of every plume from the active fires of the day (MODIS on Terra or Aqua) and the plume's axis;
3. **retrieves heights** with a Python replica of the stereo wind-corrected height of MISR INteractive eXplorer (MINX): for points on a 1.1 km grid inside the polygon, image patches are matched in the forward and aft cameras along the epipolar lines, combined into a height above the terrain, and corrected for the wind along the direction line.

Nothing is drawn by hand. The detector was trained on the polygons of the official MINX smoke-plume digitisations (MISR Plume Height Project, 2008-2011 and 2017-2018), and the whole chain is evaluated against them (section 7).

## 1. Contents

```
code/                 the chain and its evaluation tools (flat Python modules; paths.py holds every location)
code/minx_python/     the replica of MINX's stereo core (minxpy), with the licence of the original (LICENSE.txt, NOTICE.md)
weights/              README.md with the file names, sizes and SHA-256 of the model files
                      (det_rcnn_best_v2.pt, the detector, and verifier.pkl of the earlier chain);
                      the files themselves are released separately, see above
LICENSE               BSD 3-Clause
examples/             the output of one block (O053750-B087) and its row
requirements.txt      the packages and versions the product was made with
MANIFEST.txt          sha256 of every file
```

## 2. Requirements

Python 3.10 with the packages of `requirements.txt` (numpy, pandas, OpenCV, PyTorch with torchvision, Pillow, pyhdf, joblib, scikit-learn, scipy, tqdm).
`auto_rcnn.py` needs a GPU with CUDA for the detector. One block takes about 40 s on the development machine when it is otherwise busy.

## 3. Configuration

Every location is an environment variable; the defaults are the layout of the machine the chain was developed on.

| variable | default | holds |
|---|---|---|
| `MISR_L1B2` | `/mnt/nas/16T_new/MISR_smoke_high/misr_9cam_all` | one directory per orbit (`<orbit>/`) with the nine `MISR_AM1_GRP_TERRAIN_GM_P<path>_O<orbit>_<camera>_F03_0024.hdf` files and the geometry file `MISR_AM1_GP_GMP_P<path>_O<orbit>_F03_0013.hdf`; the AGP files in `agp/MISR_AM1_AGP_P<path>_F01_24.hdf` |
| `MISR_FIRES` | `/mnt/nas/16T/wildfire` | `MODIS/<year>.csv`: the yearly CSV of the MODIS active-fire product, one fire per line with `latitude, longitude, acq_date` (UTC date), `acq_time` (UTC, hhmm), `satellite` (`Terra` or `Aqua`), `frp`, `confidence`, `daynight` |
| `MISR_CHAIN_HOME` | `/mnt/ssd2/minx_auto` | results (`results_auto/`) and caches (`det/rgb/`: the true colour of every block seen) |
| `MISR_WEIGHTS` | `<package>/weights` | the model files |
| `MISR_PROJECT` | `.../PlumeHeightProject` | the official MINX library and its index: evaluation only |
| `CALIPSO_DIR` | `/mnt/nas/16TA` | CALIPSO 5 km aerosol profile products: independent check only |
| `MISR_MINXPY`, `MISR_MODELS`, `MISR_TERRAIN` | inside the package / development machine | the stereo core; models and terrain of the earlier chains |

Example: `MISR_L1B2=/data/misr MISR_FIRES=/data/fires MISR_CHAIN_HOME=/data/chain python code/auto_rcnn.py ...`

## 4. Running

```
python code/auto_rcnn.py --orbit 053750 --block 87 --tau 0.5 --gate 3            # one block
python code/auto_rcnn.py --product --blocks list.txt --tag myrun --part 0/1      # a list of blocks: "orbit blk" per line
python code/product_report.py --tag myrun --out plumes.csv                        # one line per plume
```

- `--tau`: detector score threshold (0.5 for the product). `--gate`: the least number of wind-corrected heights a detection needs to count as a plume with a height (3).
- `--contain 0.8/1.5`: an exception to the non-maximum suppression that keeps the whole extent of a large plume when a dense piece of it scores higher (on by default; `--contain 0` switches it off).
- `--part i/n` splits a list into parts that can run in parallel; `--resume` continues a part.
- An orbit is six digits (`053750`), a block 1-180. The date and time of a block follow from its orbit number (Terra repeats its orbit every 16 days) and the path likewise; nothing else is needed as input.
- The fires come from MODIS on Terra within an hour of the block, or else from Aqua within three hours.

## 5. Outputs

Per block, one row in `results_auto/rcnn_<tag>.jsonl` (or `product_<tag>_p<i>.jsonl` in product mode) with, per detection: the polygon (sample, line at 275 m), the detector score, the area, the transport azimuth, the source (longitude, latitude), the number of wind-corrected and zero-wind heights, their medians in metres above the terrain, and whether it passes the gate.
Per plume, in `results_auto/O<orbit>-B<block>_<tag>/p<nn>/`: a MINX input file (polygon, direction line), a CSV with every point that has a height (longitude, latitude, terrain, height without and with wind correction, the along- and across-wind components) and a map; per block a block map.
Also one detail file per plume in `results_costvol/` (every point of the retrieval, before the summary).
`product_report.py` collects the rows into one line per plume.
For a product outside the MINX library, give it the explicit product and candidate list:
```
python code/product_report.py --product-jsonl product.jsonl --candidate-blocks candidate_blocks.csv.gz --out plumes.csv
```
This also writes `plumes_monthly.csv`. Months come from each processed row's UTC time and must match the candidate `period`; only `executable` candidates count in the denominator. Zero-detection and not-yet-processed blocks remain visible, and block errors are distinguished from individual retrieval errors. Repeat `--product-jsonl` in replacement order when a repaired product supersedes earlier rows. These are automated detections, not manually verified plumes.
The directories under `MISR_CHAIN_HOME` are created as needed; an empty one is enough to start.

## 6. Example

`examples/` holds block 87 of orbit 053750 (25 January 2010, 08:36 UTC, path 174): 10 detections, 9 of them with a height, 1,279 points of which 520 have a wind-corrected height (median 2.1 km above the terrain).

## 7. How it performs

Against the official MINX library, 42,881 digitised plumes in 16,415 blocks (the product of this code, detector v2, tau 0.5, scored with the geometry-corrected rescoring):

| | value | 95 % interval, dates resampled |
|---|---|---|
| plumes detected (intersection over union > 0.3 with a digitised plume) | 58.7 % | 57.5 - 59.9 |
| plumes detected with at least three wind-corrected heights | 54.1 % | 52.9 - 55.3 |
| detections that match a digitised plume | 57.7 % | 56.7 - 58.7 |
| detections that match, at the three-height gate | 63.9 % | 62.8 - 65.0 |
| digitised plumes crossing a block edge detected | 42.5 % | 40.9 - 44.2 |
| digitised plumes inside one block detected | 60.7 % | 59.5 - 62.0 |
| digitised plumes of at least 1000 km2 detected | 62.2 % | 58.8 - 65.5 |
| plumes detected in blocks never used for training | 64.6 % | 57.6 - 71.8 |

Heights, 28,961 matched pairs (27,918 with a valid height difference) against MINX: median difference +28 m [25, 31], median absolute deviation 98 m [96, 101], 81.4 % [80.7, 82.1] within 250 m.
Transport direction: within 15 degrees of the operator's line for 84.5 % of the plumes, within 30 degrees for 93.4 %.

What these numbers mean and do not mean:

- The reference is MINX itself. The comparison measures agreement with the operators' digitisations, not truth. In a blind reading of 210 sampled detections (70 matched to a digitised plume, 70 unmatched in a digitised block, 70 in an undigitised neighbouring block) the author took for smoke 94 % of the matched detections, 86 % of the unmatched ones in digitised blocks and 83 % of those in neighbouring blocks, among the tiles they could judge (26 of 210 could not be judged). Applied to all detections, 83-91 % are smoke, so 57 % is a lower bound on precision: most unmatched detections are plumes that nobody digitised, or pieces of digitised ones. This reading is by one reader, who is also an author; a second reading by an AI assistant was far more conservative (63 %, 70 %, 77 %) and agreed with the author on 78 % of the tiles both could judge.
- The chain works block by block. A plume that straddles the boundary between two MISR blocks is cut; this is the largest single cause of missed large plumes (267 of the 511 missed plumes of at least 1000 km2).
- Small and thin plumes (under 50 km2) are detected less than half the time (39 %).
- Height differences come from the direction, not from the extent. On 18,961 digitised plumes (every plume of one block with a detected counterpart, keeping those where each variant yields at least three heights), taking the automatic extent with the operator's direction changed the height by a median absolute 11 m; taking the operator's extent with the automatic direction, by 32 m; taking both automatic inputs, by 53 m. The direction contribution grows with the error of the automatic direction: with the operator's extent held fixed, the median absolute height change is 25 m where the automatic direction is within 5 degrees of the operator's line, 38 m within 5-15 degrees, 63 m within 15-30 degrees, and 120 m beyond 30 degrees (4 % of the plumes).
- An independent check against CALIPSO is small. Of the 24 lidar smoke runs that fall inside the MISR swath of 18 overpasses, the chain gives heights along the lidar track in 5 (MINX in 4). In the six runs where both have points, 76 % of the chain's points within 5 km of the track lie inside the lidar's aerosol layer (MINX: 91 %). CALIPSO passes about 18 minutes after MISR.
- Scored along the lidar track of the 16 overpasses that cross digitised blocks, profile by profile (22 blocks, 715 profiles): the chain's detections cover 13 % of the 70 profiles where CALIOP saw smoke, MINX's digitised polygons 7 % (19 % and 13 % with a 2.75 km tolerance); over clear profiles 3 % and 1.5 %. The intervals by overpass are wide (4-29 % and 0-20 %). The lidar curtain is 90 m wide, so both cover only a small part of what the lidar sees; the chain is not narrower than MINX and covers hardly more clear profiles than MINX.
- In 277 blocks where the lidar saw smoke and nobody digitised a plume (local data of 2017 and 2018), the chain's detections lie on the lidar track in four blocks. One holds three plumes from fires that the lidar confirms with a smoke layer 0.2-1.5 km high; the chain's heights there are mostly 0.9-1.4 km. The other three are false alarms: on bare blue ice of the Greenland ice sheet, on a road and a shoreline, and on a dark gap in a cumulus field. Elsewhere these blocks show haze, smoke inside cloud systems and high-altitude layers rather than single plumes, which the chain does not map. The gate of three heights does not remove such false alarms, so the chain is meant for blocks with fires, as it was run.

## 8. Evaluation tools (need the official library)

The scoring modes and the evaluation tools read the index of the official MINX library, `results_auto/library_index.json`: one row per digitised file. Build it once from the library with `python code/library_index.py` (the library is not part of this package; the build lists 85,750 files and took 28 minutes on a busy network disk). Without it the chain still runs; only the scoring is unavailable.

`product_validate_strip.py --tags <tags>` scores a product against the library, plume by plume over all the blocks it touches; `ci_bootstrap.py --tags <tags>` adds intervals with whole dates resampled; `bigplume_causes.py --strip-csv ...` sorts the missed large plumes by cause; `fourgroup_test.py` separates the effect of the automatic extent from that of the automatic direction on the heights; `audit_gallery.py` / `audit_score.py` build and score a blind reading of detections; `calipso_scan.py`, `calipso_collocations.py`, `calipso_orbits.py`, `calipso_compare.py` and `terra_blocks.py` find and compare with CALIPSO overpasses; `calipso_blind.py` scores the chain profile by profile along the lidar track (it needs the CALIPSO granules, not only their index); `cal_gallery.py` draws the blocks of that test with every lidar profile coloured by what the lidar saw and the chain's detections outlined; `cal_look.py` shows one block at full resolution with every response of the detector, `cal_curtain.py` one block beside the lidar curtain along it.

## 9. Provenance

`MANIFEST.txt` lists every file with its sha256, regenerated on 11 December 2026 when the package was renamed to `SPIRE`. The code is the state of 30 November 2026, plus the 4 December 2026 fire-selection patches (documented below) and the terrain-fix verification scripts added on 11 December 2026. Run on the example block, both from the development layout and from an empty working directory, it reproduces the product row of that block exactly (scores, areas, polygons, number of heights, median heights, azimuths). `code/minx_python/` carries the Caltech/JPL licence of MINX and a notice of how it was ported; the rest of the package is under the BSD 3-Clause licence (`LICENSE`). The public repository is https://github.com/jybSYSU/SPIRE (release tag `v1.0`).

Local 2021 pilot patches on 4 December 2026: explicit `--blocks` in product mode no longer requires the library training index, and fire selection uses precise block coordinates without the fixed three-degree longitude prefilter that dropped valid high-latitude fires. The 2010 O053750-B087 fire-selection regression is unchanged (279 fires); O114544-B038 recovers two valid fires at 65.6°N. Empty retrieval results at block edges now return zero-height summaries instead of raising `IndexError`, both when no 1.1 km grid point falls inside the polygon and when geometry filtering removes every point. These patches change the local working copy, not the reported 1.0 evaluation numbers.
