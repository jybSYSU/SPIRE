# Tables of the evaluation of SPIRE

Every number quoted in the README and in the manuscript is in these files. They were made with the code of this package from the products of the released operating point (the four tags `areav1,areav1nb,v11fx,v11fxnb`: all 16,415 library blocks and their 16,440 neighbour blocks; a later tag's rows replace an earlier tag's rows for a block) and from the products of the fixed threshold (`v2,nb,v2c,nbc`), with the same seed for the bootstraps (20261130 for the library tables, 2,000 resamples over whole dates). `01_spire_v11_audit.json` is an independent audit that recomputes the unchanged sections from the source files and embeds the gate audit.

**Public repository and archival package.** The public repository holds the reports, audits and summaries of this folder. The row-level tables (one row per plume, detection, profile, point or tile; 65 files, 243 MB) are in the authors' archival package only, which is deposited when the manuscript is submitted; they are marked "archival" below. Everything quoted in the README and in the manuscript is in the public files.

Reference: 42,881 digitised plumes in 16,415 blocks (the official MINX library, 2008-2011 and 2017-2018; not part of this package). `n` counts differ between tables because the tables answer different questions; the "whole plume" tables score a digitised plume against every block it touches, the "block by block" tables pair it with the detection of one block.

## SPIRE against the fixed threshold

| file | holds |
|---|---|
| `v11_gate_audit.md`, `v11_gate_audit.json` | the audit of the two operating points on the same plumes: recall, precision and F1 with and without the height gate, overall and for never-trained blocks, large plumes, plumes inside one block and plumes crossing a block edge; the paired gain by class of plume with its date-clustered interval; heights and transport directions of the matched pairs for all detections, for the detections at 0.5 and above and for the added ones; the product by score band (status, height gate, size, share matching a digitised plume, estimated share that is smoke) |
| `ci_areav1+areav1nb+v11fx+v11fxnb_date.txt` | the intervals of the standard tool (`ci_bootstrap.py`) for the products of this release: detection quantities, F1, heights and directions of the matched pairs; clusters are whole dates |
| `ci_v2+nb+v2c+nbc_date_stagger.txt` | the same for the published fixed-threshold products; `areav1_gate_audit.py` reproduces these before it computes anything else |
| `product_areav1+areav1nb+v11fx+v11fxnb_strip.csv` (archival) | one row per digitised plume and block it touches (42,881 rows): official area, the part inside the block, whether it crosses an edge, the training split, and the best intersection over union with a detection of that block, without a height gate and with gates of 2, 3 and 5 wind-corrected points |
| `product_areav1+areav1nb+v11fx+v11fxnb_strip_dets.csv` (archival) | one row per detection of the whole-plume tables (83,890 rows: 81,506 in library blocks and 2,384 in neighbouring blocks within the evaluation windows of plumes crossing an edge): score, number of wind-corrected points, best intersection over union with a digitised plume of its own block and of any block |
| `product_areav1+areav1nb+v11fx+v11fxnb_strip_ge0p5.csv`, `..._ge0p5_dets.csv` (archival) | the same two tables with the detections of a stored score above 0.5 only (51,303 rows): they must give the result of the fixed-threshold products again |
| `product_areav1+areav1nb+v11fx+v11fxnb_strip.txt`, `..._ge0p5.txt` | the printed reports of the two tables |
| `plumes_v11.csv` (archival) | the matched pairs, block by block (38,541 rows): for every digitised plume and the detection of its block that overlaps it, the intersection over union, the score, the gate, the median wind-corrected heights of the detection and of the digitised plume, their difference `dh`, the difference `daz` between the automatic azimuth and the operator's line, and whether the pair is the best of the plume |
| `product_v2+nb+v2c+nbc_strip.csv`, `product_v2+nb+v2c+nbc_strip_dets.csv`, `plumes_v2v2c.csv` (archival) | the published fixed-threshold tables (50,896 detections; 28,961 pairs) |
| `01_spire_v1_audit.json` | the audit of the fixed-threshold numbers |
| `01_spire_v11_audit.json` | the audit of the SPIRE numbers: the sections that this release leaves unchanged (training splits, the controlled configurations) recomputed from the sources and equal to the fixed-threshold audit; July 2021 (with the candidates of the month); the CALIOP comparisons along and across the track; the gate audit embedded; the detections of the fixed-threshold products, exceptions included, against those of this release block by block; the fire rules compared over every block |
| `fire_rule_blocks_v11.txt` | the two rules of the fire selection compared over every library and neighbour block (16,415 and 16,440): how many blocks get a different list of fires, where the added fires lie, by latitude and by year |
| `fire_rule_changes_v11.txt`, `fire_rule_changes_v11.json` (archival: per block) | what the corrected selection of the active fires did to the 4,852 blocks that were run again (`fire_rule_changes.py`) |
| `product_v11fx_audit_final.json`, `product_v11fxnb_audit_final.json` | the two rerun products against their lists of blocks (`product_audit.py`) |
| `fire_rule_effect_v11.txt` | what the correction changed in the numbers of the audit: the products as they were before the correction (the tags `areav1,areav1nb`) and the corrected products (the four tags), both evaluated with the code of this package, compared leaf by leaf in `v11_gate_audit.json`: recall, catalogue-match precision and F1 with their intervals are identical; 130 of the 710 numeric leaves differ (the number of gated detections and of matched pairs with a height, by at most 12; no point estimate by more than 0.2 m or 0.2 percentage points) |
| `cleanroom_check_v11.txt` | the checks of the code of this package against the archive: run from an empty working directory, it reproduces the rows of 20 blocks (180 detections) in every field except the output directory and the run time and their 560 per-detection files and block maps byte for byte; the rows of 16 of the blocks run again for the correction; the sample of `verify_release.sh` |

Score bands follow the rule of the operating point, not the stored score. A score is stored rounded to three decimals; 74 added detections (51 in library and 23 in neighbouring blocks) read 0.500 although their unrounded score lies between 0.4995 and 0.5, and are counted with the added detections.

## Blind readings (one reader)

| file | holds |
|---|---|
| `answers_user.csv` (archival: the labels tile by tile), `answers_user_score.txt` | the reading of 210 detections of the fixed threshold (70 matched to a digitised plume, 70 unmatched in a digitised block, 70 in an undigitised neighbouring block; 12 December 2026): the labels and the shares of smoke among the decidable tiles with Wilson intervals; the tiles were read on 30 November and 1 December 2026 |
| `lowthr_200_answers_user.csv` (archival: the labels tile by tile), `lowthr_200_answers_user_score.txt`, `lowthr_200_answers_user_breakdown.txt` | the reading of 200 detections with scores between 0.3 and 0.5 that match no digitised plume of their block (25 in every class of size and score), read on 12 December 2026, before the thresholds were chosen |
| `lowthr_height_pilot_v1.txt` | the height stage run on 2,000 added detections below 500 km² that match a digitised plume (13 December 2026): gate rate and agreement with the manual height |
| `lowthr_rules_v2.txt` | working points read off the detections rebuilt at 0.3 on the in-block plumes: what each threshold rule would keep, match and find (`lowthr_rules.py`); the released rule is the line "0.5, but 0.3 below 500 km2" |

## Height differences come from the transport direction (controlled configurations)

| file | holds |
|---|---|
| `fourgroup_p0.csv` ... `fourgroup_p5.csv` (archival) | the controlled configurations of 22,522 single-block digitised plumes with a matched detection: heights, point counts, azimuths and coverage for the official MINX input file run through `minxpy` (`OO`), the manual extent and direction (`MM`), the automatic extent (`AM`), the automatic direction (`MA`) and both automatic (`AA`); the common set of 18,961 plumes passes the gate in all five |
| `direction_outlier_profile.json`, `direction_outlier_by_elong.csv`, `direction_outlier_by_fire.csv` | the plumes whose automatic direction errs by more than 30 degrees: elongation, area, fire association, stereo reversal |

These configurations were run with the detections of the fixed threshold; this release changes neither the detector nor the direction or the height stage, and they were not run again.

## July 2021 (no manual reference)

| file | holds |
|---|---|
| `v11_2021_07_summary.txt`, `v11_2021_07_summary.json` | the month under this release (`month_report.py`): blocks, errors, detections by number of wind-corrected points, by score band and by fire association, height distribution |
| `plumes_v11_2021_07.csv` (archival) | one line per detection of the month under this release (5,659 rows; `added` marks the detections of the lower threshold) |
| `plumes_2021_07.csv` (archival) | one line per detection of the earlier run of the month at the fixed threshold (3,238 rows) |

## CALIPSO

| file | holds |
|---|---|
| `calipso_compare_v11.csv` (archival), `calipso_compare_v11.txt` (its report) | the comparison with CALIOP Level-2 5 km aerosol profiles (release 4.51): for every MISR point of SPIRE and of the digitised plumes within 20 km of the lidar track, the distance to the track, the aerosol layers of the nearest lidar profile, the layer the point is compared with under two rules, and whether the point lies inside it: `dominant` takes the layer with the largest load (extinction times thickness; a rule of the lidar alone) and is the rule quoted, `nearest` the layer nearest in altitude to the MISR height (reported for comparison only). In the summary lines of the report `inside the lidar's aerosol layer` is given as the share of the points and as the mean over the intersections of the share of each intersection (before 21 December 2026 the line printed the second alone, labelled "of the points"); the numbers that the README and the manuscript quote are in `01_spire_v11_audit.json` (`caliop`). `inside any lidar feature, cloud included` is another quantity (inside the nearest layer of any kind, aerosol or cloud), given as the share of the points that have such a feature nearby |
| `calipso_compare.csv` (archival), `calipso_compare.txt` (its report) | the same for the fixed threshold, archived with the fixed-threshold products: older layout, and its summary line prints the mean over the intersections under the label "of the points" (the pooled shares are in `01_spire_v1_audit.json`) |
| `calipso_compare_v11_cases.csv` | the candidate table of 28 November 2026: 29 candidate profiles in 18 overpasses (June-August 2017 and 2018), with the time gap to Terra |
| `calipso_track/digitised_22blocks_v1_1.csv` (archival), `.txt` | `calipso_blind.py` along the lidar track of the 22 digitised blocks it crosses (715 profiles): the lidar class of every profile and whether it lies inside a detection of SPIRE or a digitised polygon; `_buffer10px` counts a profile as covered within 10 pixels (2.75 km) of an outline; `_points.csv` lists the height points within 5 km of the track with the lidar class of the nearest profile |
| `calipso_track/digitised_22blocks_v1_0.csv` (archival), `.txt`, `..._buffer10px.csv` (archival), `.txt`, `_points.csv` (archival) | the same for the fixed threshold |
| `calipso_track/undigitised_277blocks_v1_1.csv` (archival), `.txt`, `_points.csv` (archival) | the same for 277 blocks of 2017 and 2018 where the lidar saw smoke and no plume was digitised (9,564 profiles), SPIRE (the blocks were run again for this release) |
| `calipso_track/undigitised_277blocks_v1_0.csv` (archival), `.txt`, `_points.csv` (archival) | the same for the fixed threshold |
| `calipso_crossings_lib1718_complete.csv`, `calipso_crossings_lib0811_complete.csv`, `calipso_crossings_lib0811g25_complete.csv` | the blocks of the library orbits that the CALIPSO track crosses (campaign of 22 December 2026): one row per block, with the granule, the profile in the middle of the crossing, the time gap and the cross-track distance; 2017-2018 within 20 min (1,887 blocks), 2008-2011 within 20 min (5,092) and within 25 min (7,433; 2009 falls in this class). `calipso_crossings.py` |
| `calipso_compare_lib1718_w6_summary.txt`, `calipso_compare_lib0811_summary.txt`, `calipso_compare_lib0811g25_complete_summary.txt` (their `.txt` reports; `.csv` and `_cases.csv` archival) | the across-the-track comparison on these blocks (`calipso_x_prefilter.py` keeps the blocks with a point within 15 km of the track line, then `calipso_compare.py`), next to the six blocks of the candidate table; `calipso_x_summary.py` writes the summaries |
| `calipso_blind_lib1718_b{0,10}.txt`, `calipso_blind_lib0811_b{0,10}.txt`, `calipso_blind_lib0811g25_complete_b{0,10}.txt` (`.csv` and `_points.csv` archival) | the along-the-track comparison on these blocks (`calipso_blind.py --min-score 0 --official`), without and with a buffer of 10 pixels |
| `product_calx17_p*.jsonl`, `product_calx08_p*.jsonl`, `product_calx08b_p*.jsonl` (archival) | the product rows of the blocks run for this campaign (1,510 + 5,020 + 2,341 blocks; the released operating point, release code) |

Lidar classes: `smoke` (a layer CALIOP classified as smoke, optical-depth proxy at least 0.3), `other aerosol` (an aerosol layer of another subtype above that proxy), `thin aerosol`, `cloud only`, `clear`, `blind`. CALIOP classifies much smoke of fire regions as polluted dust, so `other aerosol` is smoke part of the time.
