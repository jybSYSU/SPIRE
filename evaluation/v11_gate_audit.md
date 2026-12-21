# v11 gate audit: SPIRE 1.0 (0.5) against the area-adaptive operating point

generated 2026-12-21 07:18; bootstrap over date clusters, 2000 resamples, seed 20261130; 27.1 s
SPIRE 1.0 numbers reproduced by this code: **yes, all**

## Detection (whole plume x every block it touches, IoU > 0.3)

| quantity | SPIRE 1.0 (0.5) | v11, above 0.5 only | v11, all production detections |
|---|---|---|---|
| recall, no gate: all official plumes | 58.7 [57.5, 59.9] | 59.0 [57.8, 60.2] | 69.3 [68.2, 70.3] |
| recall, no gate: never-trained blocks | 64.6 [57.6, 71.8] | 65.0 [58.0, 72.1] | 72.7 [66.2, 79.5] |
| recall, no gate: >= 1000 km2 | 62.2 [58.8, 65.5] | 62.2 [58.8, 65.5] | 63.5 [60.1, 66.9] |
| recall, no gate: inside one block | 60.7 [59.5, 62.0] | 60.8 [59.6, 62.0] | 71.0 [69.9, 72.2] |
| recall, no gate: crossing a block edge | 42.5 [40.9, 44.2] | 45.1 [43.4, 46.8] | 55.8 [54.0, 57.5] |
| recall, gate >= 3: all official plumes | 54.1 [52.9, 55.3] | 54.1 [52.9, 55.3] | 62.4 [61.3, 63.5] |
| recall, gate >= 3: >= 1000 km2 | 59.5 [56.3, 62.8] | 59.5 [56.3, 62.8] | 60.7 [57.5, 63.9] |
| precision, no gate | 57.7 [56.7, 58.7] | 57.6 [56.6, 58.6] | 46.8 [45.9, 47.7] |
| precision, gate >= 3 | 63.9 [62.8, 65.0] | 63.9 [62.8, 65.0] | 56.4 [55.4, 57.5] |
| precision, no gate, never-trained blocks | 51.9 [47.5, 56.7] | 51.8 [47.3, 56.6] | 41.6 [37.5, 46.1] |
| F1, no gate | 58.2 [57.5, 58.9] | 58.3 [57.6, 59.0] | 55.9 [55.2, 56.5] |
| F1, gate >= 3 | 58.6 [57.9, 59.3] | 58.6 [57.9, 59.3] | 59.3 [58.6, 59.9] |

plumes 42881 / 42881 / 42881; detections of the library blocks 50896 / 51303 / 83890; plumes touching a block without a product run: 4 / 4 / 4

## Per official plume

above 0.5 against SPIRE 1.0: 139 plumes with a different outcome

| stratum | n | SPIRE 1.0 found | new point found | gained | lost |
|---|---:|---:|---:|---:|---:|
| all:  | 42881 | 25157 (58.7%) | 29710 (69.3%) | 4553 | 0 |
| edge: False | 37992 | 23078 (60.7%) | 26984 (71.0%) | 3906 | 0 |
| edge: True | 4889 | 2079 (42.5%) | 2726 (55.8%) | 647 | 0 |
| area km2: <50 | 12197 | 4804 (39.4%) | 6582 (54.0%) | 1778 | 0 |
| area km2: 50-100 | 10892 | 6513 (59.8%) | 7764 (71.3%) | 1251 | 0 |
| area km2: 100-200 | 9620 | 6595 (68.6%) | 7494 (77.9%) | 899 | 0 |
| area km2: 200-500 | 6666 | 4870 (73.1%) | 5355 (80.3%) | 485 | 0 |
| area km2: 500-1k | 2160 | 1538 (71.2%) | 1660 (76.9%) | 122 | 0 |
| area km2: 1-2k | 849 | 604 (71.1%) | 622 (73.3%) | 18 | 0 |
| area km2: >2k | 497 | 233 (46.9%) | 233 (46.9%) | 0 | 0 |
| split: train | 38331 | 22400 (58.4%) | 26503 (69.1%) | 4103 | 0 |
| split: val | 3336 | 1973 (59.1%) | 2325 (69.7%) | 352 | 0 |
| split: test | 1214 | 784 (64.6%) | 882 (72.7%) | 98 | 0 |

with the height gate (>= 3 wind-corrected points): SPIRE 1.0 23201 (54.1%), new point 26750 (62.4%)

## Recall of the two operating points on the same plumes, and the paired gain (date-clustered 95 %)

| stratum | n | SPIRE 1.0 | new point | gain, points [95 %] | gained / lost plumes | new point with the height gate |
|---|---:|---:|---:|---|---:|---:|
| all official plumes | 42881 | 25157 (58.7%) | 29710 (69.3%) | 10.6 [10.2, 11.0] | 4553 / 0 | 62.4% |
| inside one block | 37992 | 23078 (60.7%) | 26984 (71.0%) | 10.3 [9.9, 10.7] | 3906 / 0 | 64.6% |
| crossing a block edge | 4889 | 2079 (42.5%) | 2726 (55.8%) | 13.2 [12.3, 14.3] | 647 / 0 | 44.9% |
| <50 km2 | 12197 | 4804 (39.4%) | 6582 (54.0%) | 14.6 [13.9, 15.3] | 1778 / 0 | 45.4% |
| 50-100 km2 | 10892 | 6513 (59.8%) | 7764 (71.3%) | 11.5 [10.8, 12.1] | 1251 / 0 | 63.0% |
| 100-200 km2 | 9620 | 6595 (68.6%) | 7494 (77.9%) | 9.3 [8.7, 10.0] | 899 / 0 | 71.4% |
| 200-500 km2 | 6666 | 4870 (73.1%) | 5355 (80.3%) | 7.3 [6.6, 7.9] | 485 / 0 | 76.3% |
| 500-1k km2 | 2160 | 1538 (71.2%) | 1660 (76.9%) | 5.6 [4.7, 6.6] | 122 / 0 | 73.3% |
| 1-2k km2 | 849 | 604 (71.1%) | 622 (73.3%) | 2.1 [1.2, 3.1] | 18 / 0 | 70.2% |
| >2k km2 | 497 | 233 (46.9%) | 233 (46.9%) | 0.0 [0.0, 0.0] | 0 / 0 | 44.3% |
| split train | 38331 | 22400 (58.4%) | 26503 (69.1%) | 10.7 [10.3, 11.1] | 4103 / 0 | 62.1% |
| split val | 3336 | 1973 (59.1%) | 2325 (69.7%) | 10.6 [9.3, 11.8] | 352 / 0 | 63.3% |
| split test | 1214 | 784 (64.6%) | 882 (72.7%) | 8.1 [6.1, 10.0] | 98 / 0 | 69.9% |
## Heights and directions of the matched pairs (block by block)

| set | n (heights) | bias, m | MAD, m | MedAE, m | within +-250 m | dir <=15 deg | dir <=30 deg |
|---|---:|---|---|---|---|---|---|
| SPIRE 1.0: all matched pairs | 27918 | 28 [25, 31] | 98 [96, 101] | - | 81.4 [80.7, 82.1] | 84.5 [83.9, 85.1] | 93.4 [93.0, 93.8] |
| v11, all detections: all matched pairs | 36567 | 27 [24, 30] | 102 [100, 104] | - | 80.4 [79.7, 81.0] | 82.3 [81.6, 82.8] | 92.2 [91.8, 92.6] |
| SPIRE 1.0: one per official plume | 23738 | 29 [25, 32] | 98 [95, 100] | - | 81.5 [80.7, 82.2] | 84.7 [84.1, 85.3] | 93.4 [93.0, 93.8] |
| v11, all detections: one per official plume | 27541 | 28 [25, 31] | 100 [98, 102] | - | 80.6 [79.9, 81.2] | 82.8 [82.2, 83.4] | 92.4 [92.0, 92.9] |
| v11, pairs of the detections above 0.5 | 27972 | 28 [25, 31] | 98 [96, 101] | 100 [98, 102] | 81.4 [80.7, 82.1] | 84.5 [83.9, 85.1] | 93.4 [93.1, 93.8] |
| v11, pairs of the added detections (0.3-0.5) | 8595 | 22 [17, 27] | 115 [111, 119] | 115 [112, 119] | 77.2 [76.1, 78.1] | 75.3 [74.2, 76.3] | 88.2 [87.4, 89.0] |
| v11, added detections that pass the height gate | 7678 | 24 [19, 28] | 111 [107, 115] | 111 [108, 115] | 78.6 [77.5, 79.6] | 78.4 [77.2, 79.6] | 90.5 [89.7, 91.3] |

## The product by score band

| blocks | score band | detections | pass the height gate | status ok / below gate / no grid / no retrieved / error | matched with a digitised plume | estimated smoke share (single reader) |
|---|---|---:|---|---|---|---|
| library | >= 0.5 | 50191 | 41696 (83.1% [82.7, 83.4]) | 41696 / 8207 / 188 / 100 / 0 | 29008 (57.8%) | 90.7% |
| library | 0.3-0.5 | 31315 | 19343 (61.8% [61.2, 62.3]) | 19343 / 11520 / 308 / 144 / 0 | 9376 (29.9%) | 92.9% |
| neighbour | >= 0.5 | 9320 | 5316 (57.0% [56.0, 58.0]) | 5316 / 3900 / 56 / 48 / 0 | - | - |
| neighbour | 0.3-0.5 | 10806 | 3990 (36.9% [36.0, 37.8]) | 3990 / 6576 / 133 / 107 / 0 | - | - |

height gate by detection size (polygon area; Wilson 95 %):

| blocks | score band | <50 | 50-100 | 100-500 | >=500 |
|---|---|---|---|---|---|
| library | >= 0.5 | n / gated % [95 %] | 8041 / 70.4 [69.4, 71.4] | 15850 / 80.1 [79.5, 80.8] | 22831 / 88.2 [87.8, 88.6] | 3469 / 92.2 [91.3, 93.1] |
| library | 0.3-0.5 | n / gated % [95 %] | 9291 / 47.6 [46.6, 48.6] | 10168 / 60.4 [59.4, 61.3] | 11856 / 74.1 [73.3, 74.9] |
| neighbour | >= 0.5 | n / gated % [95 %] | 1987 / 50.6 [48.4, 52.8] | 3302 / 57.0 [55.3, 58.7] | 3498 / 59.4 [57.8, 61.0] | 533 / 65.9 [61.7, 69.8] |
| neighbour | 0.3-0.5 | n / gated % [95 %] | 3763 / 29.9 [28.5, 31.4] | 3578 / 37.6 [36.0, 39.2] | 3465 / 43.8 [42.2, 45.5] |

height gate of the library detections: matched with a digitised plume of their own block against unmatched (Wilson 95 %); the height pilot of 12-13 held matched detections only:

| score band | all: n / gated % | matched: n / gated % | unmatched: n / gated % | by size, matched / unmatched gated % |
|---|---|---|---|---|
| >= 0.5 | 50191 / 83.1 [82.7, 83.4] | 29008 / 91.9 [91.5, 92.2] | 21183 / 71.1 [70.4, 71.7] | <50: 82.6 / 60.6 (n 3582/4459); 50-100: 89.6 / 69.1 (n 8542/7308); 100-500: 94.7 / 76.5 (n 14605/8226); >=500: 96.3 / 84.4 (n 2279/1190) |
| 0.3-0.5 | 31315 / 61.8 [61.2, 62.3] | 9376 / 83.4 [82.6, 84.1] | 21939 / 52.5 [51.9, 53.2] | <50: 68.8 / 42.2 (n 1895/7396); 50-100: 81.9 / 51.5 (n 2963/7205); 100-500: 90.5 / 64.0 (n 4518/7338) |

score bands follow the rule of the operating point, not the stored score: 51 of the 109 library detections that read 0.500 are not among the rows of SPIRE 1.0 and count as added; 23 of the 47 neighbour detections that read 0.500 are not among the rows of SPIRE 1.0 and count as added (a score is stored rounded to three decimals; these have 0.4995 <= score < 0.5).


estimated smoke share = lowthr_rules.py's rule: a matched detection counts as smoke with the reader's 64/68, an unmatched one above 0.5 with 49/57, an added one with the reader's share of its size x score band (25 tiles each).

