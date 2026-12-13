# Benchmark summary — run 2026-12-12 / 13

## Runs and folders

| Step | Script | Run name | Outputs | Status |
|---|---|---|---|---|
| 1 | `scripts/04a_run_benchmark.py` (full, default args) | `20261212_223630` | `results/raw_logs/20261212_223630/`, `results/summary_tables/20261212_223630/` | OK, 102 runs, exit 0 (22:36 → 02:17) |
| 2 | `scripts/04b_measure_startup.py` (live models, 5 repeats, warm cache, primed) | `startup_20261213_021713` | `results/raw_logs/startup_20261213_021713/startup/`, `results/summary_tables/startup_20261213_021713/` | OK, 60 child processes, exit 0 |
| 3 | `scripts/05_generate_plots.py` | (newest 04a run + newest 04b run) | `results/figures/20261212_223630/` (14 charts) | OK, exit 0 |

Hardware: Windows 11, RTX 3060 Ti (8 GB), AMD 6-core / 12-thread CPU, 15.9 GB RAM, Python 3.14.8, torch 2.15.0+cu132. Git commit `3c2ee84`.
A first 04a attempt (`20261212_223459`) was stopped by request a few minutes in and its partial logs deleted; it is not part of these results.

## What failed

Nothing crashed: all three scripts exited 0, and every identifier reported 0 errors.

**One wrong number in a summary table (fixed):** `exhaustive.csv` gave `same_top1` for **orb as 0.0, but the true value is 0.99**. One of ORB's 2000 plain crops had no answer, so pandas read its `top1_id` column as float (`128.0`). `scripts/04a_run_benchmark.py:480` compared the ids as strings, so `"128.0" != "128"` and no row ever matched. I recomputed it from the raw logs: 99 of the 100 crops agree. The sift row (0.98) was correct. **Fixed:** `exhaustive_table` in `scripts/04a_run_benchmark.py` now compares the ids as numbers, and I corrected the orb row of `results/summary_tables/20261212_223630/exhaustive.csv` by hand (`same_top1` 0.0 → 0.99); nothing else in the file changed.

## identifiers.csv — identifier only, 2000 corrupted crops (95% bootstrap range)

| Identifier | Device | Top-1 [95% CI] | Top-5 | Name Top-1 | Warm median / p95 ms | Load + first call ms | Peak GPU MB |
|---|---|---|---|---|---|---|---|
| sift | cpu | **0.977** [0.969, 0.983] | 0.998 | 0.998 | 95.1 / 183.2 | 939 + 189 | – |
| orb | cpu | 0.945 [0.934, 0.955] | 0.989 | 0.994 | 29.2 / 77.7 | 264 + 286 | – |
| dinov3 | cuda | 0.890 [0.877, 0.904] | 0.976 | 0.967 | 11.4 / 12.5 | 500 + 243 | 94 |
| dinov3_cpu | cpu | 0.890 [0.877, 0.904] | 0.976 | 0.967 | 36.0 / 39.9 | 82 + 73 | – |
| radio_cpu | cpu | 0.854 [0.838, 0.869] | 0.971 | 0.954 | 266.9 / 324.0 | 511 + 324 | – |
| radio | cuda | 0.853 [0.837, 0.868] | 0.971 | 0.954 | 12.2 / 12.4 | 1340 + 60 | 396 |
| ocr | cpu | 0.608 [0.588, 0.631] | 0.649 | 0.756 | 98.1 / 221.9 | 436 + 243 | – |
| phash | cpu | 0.591 [0.570, 0.611] | 0.739 | 0.635 | **0.87** / 0.90 | 12 + 9 | – |
| sift_exhaustive | cpu | 0.95 [0.90, 0.99] (n=100) | 1.000 | 0.98 | 18 249 / 47 649 | 557 + 41 789 | – |
| orb_exhaustive | cpu | 0.92 [0.86, 0.97] (n=100) | 1.000 | 1.00 | 6 158 / 14 009 | 64 + 11 401 | – |

**Shortlist recall** (how often the right card is in the FAISS vote shortlist): sift 0.998 and orb 0.990. Of the misses, sift has 0.2% never shortlisted and 2.2% shortlisted but beaten by another card; orb has 1.1% and 4.5%. So most remaining errors happen in the RANSAC re-ranking step, not in the shortlist.

Compared with 2026-12-08: accuracy is the same to 3 decimals for every identifier (same crops, deterministic models), and warm latency is a little lower across the board (e.g. sift 104 → 95 ms, dinov3 15.3 → 11.4 ms, radio_cpu 353 → 267 ms).

## exhaustive.csv — shortlist vs exhaustive, same 100 crops

| Shortlist | Baseline | Shortlist Top-1 | Exhaustive Top-1 | Diff [95% CI] | Same Top-1 | Only exh. right | Only shortlist right | ms shortlist → exhaustive | Speed-up |
|---|---|---|---|---|---|---|---|---|---|
| orb | orb_exhaustive | 0.91 | 0.92 | +0.01 [0.00, 0.03] | **0.99** (corrected, see above) | 1 | 0 | 26.6 → 6 158 | **232×** |
| sift | sift_exhaustive | 0.95 | 0.95 | 0.00 [0.00, 0.00] | 0.98 | 0 | 0 | 99.4 → 18 249 | **184×** |

The shortlist costs at most one card in 100 and runs about 200× faster.

## pipelines.csv — detector + identifier, 1500 held-out scenes, 14 338 cards

| Detector | Identifier | Recall | E2E Top-1 [95% CI] | E2E Top-5 | Top-1 on found cards | Confident on non-cards | Detect / identify-per-card / total median ms | Total p95 ms | FPS | Startup ms | Peak GPU MB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo_obb | orb | 0.996 | **0.583** [0.562, 0.605] | 0.619 | 0.585 | 0.10 | 66.7 / 21.9 / 236.2 | 909.1 | 4.2 | 1562 | 20 |
| yolo_obb | dinov3 | 0.996 | 0.410 [0.395, 0.424] | 0.538 | 0.411 | 0.00 | 45.0 / 11.4 / 153.9 | 298.6 | 6.5 | 1551 | 104 |
| yolo_obb | phash | 0.996 | 0.174 [0.167, 0.180] | 0.233 | 0.175 | 0.15 | 53.6 / 0.9 / 62.3 | 115.6 | 16.0 | 1370 | 20 |
| classical | orb | 0.098 | 0.070 [0.064, 0.075] | 0.074 | 0.710 | 0.41 | 17.9 / 13.4 / 26.4 | 112.7 | 37.9 | 200 | – |
| classical | dinov3 | 0.098 | 0.056 [0.052, 0.061] | 0.070 | 0.577 | 0.00 | 14.1 / 12.8 / 26.0 | 63.5 | 38.4 | 255 | 94 |
| classical | phash | 0.098 | 0.023 [0.021, 0.026] | 0.033 | 0.238 | 0.13 | 13.8 / 0.9 / 14.8 | 26.4 | 67.7 | 63 | – |

Detector on its own (`detectors.csv`): yolo_obb has precision 0.999, **recall 0.996** [0.995, 0.997] (up from 0.930 on 2026-12-08 thanks to the NMS-IoU change in `3c2ee84`), mean IoU 0.936, a 53 ms median, and no detections on the 77 card-free scenes. classical has precision 0.827, recall 0.098, IoU 0.883, a 14 ms median, and false detections on 3.9% of the empty scenes.

Compared with 2026-12-08, the better YOLO recall raises end-to-end Top-1: yolo+orb 0.555 → 0.583, yolo+dinov3 0.395 → 0.410, yolo+phash 0.174 (unchanged). Even with almost every card found, identification on real scene crops (overlaps, sleeves, glare) stays the bottleneck: on found cards, Top-1 is 0.585 for orb and 0.411 for dinov3, against 0.945 and 0.890 on the isolated 03c crops.

### By card height and crop orientation (added 2026-12-13)

`pipelines.csv` now also splits accuracy by the card's height in the frame and by how the detector's crop is turned. I backfilled the two new raw-log columns (`card_height_px`, `orientation`) into this run by re-running only the detectors on the same 1,500 scenes; the matches were identical (14,282 for yolo_obb, 1,405 for classical) and no existing column changed. The bands are set in `benchmark.yaml` (`evaluation.card_height_bands_px`).

| yolo_obb + | <150 px (n=7,520) | 150–190 (n=2,786) | 190–300 (n=3,376) | 300+ (n=600) | Upright crop (n=7,040) | Turned crop (n=7,242) |
|---|---|---|---|---|---|---|
| orb | 44.6% | 64.1% | 79.4% | **89.0%** | 58.7% | 58.4% |
| dinov3 | 29.0% | 47.2% | 58.9% | 64.7% | 56.0% | 26.7% |
| phash | 18.0% | 19.1% | 16.1% | 11.2% | 35.4% | 0.0% |

n = cards found and identified ("scanned") in that band; Top-1 is on those found cards. 49% of yolo_obb's crops come out turned (nearly all upside down), because `warp_card` picks the crop's top edge from geometry only. classical: 51% upright; orb 57% → 89% from <150 px to 300+ px. Charts: `pipeline_accuracy_by_size` and `pipeline_accuracy_by_orientation`.

## Sweeps (Top-1, plain → strongest level)

| Identifier | Blur 15 | Glare 0.6 | Occlusion 0.3 | Tilt 35° |
|---|---|---|---|---|
| sift | 0.977 → 0.915 | → 0.978 | → 0.962 | → 0.975 |
| orb | 0.945 → 0.840 | → 0.910 | → 0.920 | → 0.938 |
| dinov3 | 0.890 → 0.871 | → 0.883 | → 0.813 | → 0.883 |
| radio | 0.853 → 0.759 | → 0.849 | → 0.727 | → 0.845 |
| ocr | 0.608 → 0.107 | → 0.593 | → 0.426 | → 0.570 |
| phash | 0.591 → 0.589 | → 0.389 | → **0.073** | → 0.589 |

Top-5 (`sweeps_top5.csv`) follows the same pattern. The foundation models keep Top-5 at or above 0.92 at every level.

## startup_cold_summary.csv — fresh process to first result (median of 5, warm file cache)

| Model | Device | Imports ms | Device init ms | Load ms | First call ms | Startup ms [min–max] | Warm median ms | RAM the model adds MB | Peak RAM MB | GPU peak MB |
|---|---|---|---|---|---|---|---|---|---|---|
| classical | cpu | 2149 | 0 | 1 | 39 | **2190** [2171–2233] | 14.0 | 20 | 621 | – |
| phash | cpu | 2126 | 0 | 16 | 202 | 2350 [2347–2376] | 0.8 | 24 | 616 | – |
| orb | cpu | 2139 | 0 | 156 | 213 | 2514 [2496–2540] | 105.8 | 302 | 894 | – |
| ocr | cpu | 2156 | 0 | 440 | 245 | 2844 [2803–2871] | 69.3 | 91 | 710 | – |
| sift | cpu | 2158 | 0 | 558 | 166 | 2904 [2848–2976] | 158.2 | 1152 | 1774 | – |
| yolo_obb | cuda | 2154 | 87 | 182 | 2392 | 4815 [4794–4829] | 12.9 | 1084 | 1794 | 41 |
| dinov3_cpu | cpu | 2145 | 0 | 3560 | 40 | 5758 [5748–5797] | 35.7 | 293 | 885 | – |
| dinov3 | cuda | 2156 | 86 | 3603 | 196 | 6043 [6011–6070] | 11.4 | 591 | 1299 | 94 |
| radio_cpu | cpu | 2141 | 0 | 3986 | 240 | 6391 [6378–6416] | 259.3 | 700 | 1596 | – |
| radio | cuda | 2140 | 88 | 4064 | 157 | 6456 [6425–6637] | 12.7 | 885 | 1714 | 396 |

The Python interpreter itself adds about 51 ms to every row. Imports (torch, faiss, …) cost about 2.15 s whatever the model.

Is the GPU worth starting? dinov3 on the GPU costs +286 ms of startup and saves 24.3 ms per card, so it pays off after **12 cards**. radio costs +65 ms and saves 247 ms per card, so it pays off after **1 card**.

Warm latencies here are measured in a separate process with only 20 warm calls, so they differ from 04a's (e.g. orb 106 vs 29 ms, sift 158 vs 95 ms). Use 04a's numbers for steady-state latency and 04b's for cold startup and RAM.

## Figures (`results/figures/20261212_223630/`)

identifier_accuracy_vs_latency, identifier_latency_spread, identifier_top1_vs_top5, sweeps_top1, sweeps_top5, corruption_effects, exhaustive_vs_shortlist, shortlist_misses, pipeline_accuracy, pipeline_accuracy_by_size, pipeline_accuracy_by_orientation, pipeline_latency_breakdown, pipeline_latency_vs_cards, startup, startup_cold, memory_cold.
Note: `exhaustive_vs_shortlist` and `shortlist_misses` don't use the `same_top1` column, so the bug never affected them.
