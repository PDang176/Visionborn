<!-- markdownlint-configure-file { "MD024": { "siblings_only": true } } -->

# Visionborn pipeline breakdown

This document covers how each card-recognition pipeline runs, which files it creates and uses, how its output is scored, and how the pipelines compare on speed and accuracy on this machine.

**Measured on:** AMD Ryzen (Zen 3), 12 threads, **CPU only**. torch is `2.15.0+cpu`, so the RTX 3060 Ti is unused. Python 3.14, OpenCV 5.0, FAISS 1.16. Measured 2026-11-17.

**Measured with:** 150 reference cards (every ~22nd non-location card). Each card was shrunk to a given height and then rectified back to 360×503, which simulates a card that many pixels tall in a 1080p frame. A synthetic 1080p table of 5 cards was also run through the detector. These images are clean: no glare, blur, sleeves or perspective tilt. Real webcam footage will score lower; measuring that is the job of `04_run_benchmark.py` and the corruption sweeps (not written yet, §8).

---

## 1. Overview

```text
camera frame (1920x1080)
  -> Stage 1: detector        finds each card, warps it upright to 360x503     (src/detection/)
  -> Stage 2: identifier      rectified crop -> ranked catalog card ids          (src/identification/)
  -> CardDatabase             id -> simple_name, image_path                      (src/utils/db.py)
```

Every detector returns `DetectedCard`s (`src/detection/base.py`) and every identifier returns an `IdentificationResult` (`src/identification/base.py`), so any detector can be paired with any identifier. A full pipeline is therefore **detector + identifier**, for example `classical + orb`.

| Stage | Option | Status | Time per card (median) |
| --- | --- | --- | --- |
| Detector | `classical` | Done | ~8 ms per frame |
| Detector | `yolo_obb` | Not written | — |
| Identifier | `phash` | Done | ~1 ms |
| Identifier | `orb` | Done | ~30 ms |
| Identifier | `dinov3` | Done | ~44 ms |
| Identifier | `sift` | Done | ~80–105 ms |
| Identifier | `ocr` | Done | ~110 ms |
| Identifier | `radio` | Done | ~365 ms |
| Identifier | `orb_exhaustive` | Done (baseline) | ~8 s |
| Identifier | `sift_exhaustive` | Done (baseline) | ~14–20 s |

At 30 fps, each frame has a **33 ms budget**. Only the detector and pHash fit within it, so `03b_live_sandbox.py` identifies in a background process and reuses the latest labels between passes (§7).

---

## 2. Files: what exists and what it does

### 2.1 Scripts (`scripts/`), run in order

| File | What it does | Creates |
| --- | --- | --- |
| `01_ingest_catalog.py` | Reads the card catalog JSON, downloads every card image and writes the SQLite catalog | `data/lorcana_cards.db`, `data/images/<set>/*.jpg` |
| `02_build_indices.py` | Turns every reference image into the lookup index each identifier searches (`--index phash/sift/orb/dinov3/radio/all`) | everything in `data/indices/` (§2.4) |
| `03a_capture_video.py` | Records evaluation footage. **Commented out** until it is reworked for the new pipeline | — |
| `03b_live_sandbox.py` | Live (webcam) or still-image debugger: `--mode detector / identifier / full` | nothing (on-screen only) |
| `04_run_benchmark.py` | Planned benchmark harness. **Empty** | planned: `results/raw_logs/`, `results/summary_tables/` |
| `05_generate_plots.py` | Planned accuracy, latency and sweep charts. **Empty** | planned: `results/figures/` |

### 2.2 Library code (`src/`)

| File | What it does |
| --- | --- |
| `detection/base.py` | `BaseDetector` interface and the `DetectedCard(rectified_crop, quad_points, confidence, metadata)` output |
| `detection/classical.py` | `ClassicalDetector`: CLAHE + Canny + contour filtering + perspective warp (§4) |
| `detection/yolo_obb.py` | Planned learned detector. **Empty** |
| `identification/base.py` | `BaseIdentifier` interface and the `IdentificationResult(predicted_ids, scores, metadata)` output; `top1_id` and `top1_score` helpers |
| `identification/ocr.py` | `OCRIdentifier`: reads the name banner with RapidOCR and fuzzy-matches it against card names |
| `identification/phash.py` | `PHashIdentifier`: 64-bit perceptual hash plus Hamming-distance search |
| `identification/features.py` | `FeatureIdentifier(algorithm="sift"/"orb", search="shortlist"/"exhaustive")`: keypoints, FAISS shortlist, RANSAC verification. Also holds `create_detector` and `build_global_index`, which `02_build_indices.py` reuses so queries and the index always match |
| `identification/foundation.py` | `FoundationIdentifier(model_name="dinov3"/"radio")`: ViT embedding plus exact cosine search. Also holds `build_embedding_index` and `meta_path`, which `02_build_indices.py` reuses |
| `utils/config.py` | Loads the three YAML configs; `ProjectConfig.path()` / `resolve_path()` resolve paths against the repo root |
| `utils/db.py` | `CardDatabase`: loads the whole SQLite catalog into memory, read-only. Provides `get_by_id`, `get_by_name`, `all_records`, `resolve_image_path` |
| `evaluation/harness.py`, `evaluation/metrics.py`, `utils/corruptions.py`, `utils/device.py`, `utils/timer.py` | Planned. **Empty** |

### 2.3 Configs (`configs/`)

| File | Holds |
| --- | --- |
| `paths.yaml` | Database, image, index and model paths, plus the index file names |
| `benchmark.yaml` | Runtime device/fp16, detector settings and every identifier's thresholds (§5), plus corruption sweep levels |
| `camera.yaml` | Rectified size (360×503, aspect 0.7159), OCR crop boxes and camera profiles (`usb_webcam_1080p`, `iphone_16`) |

### 2.4 Generated data (not in git)

| File | Made by | Size | Used by |
| --- | --- | --- | --- |
| `data/allCards.json` | downloaded by hand | — | `01` (input) and tests (card types) |
| `data/lorcana_cards.db` | `01` | — | everything: `cards(id, simple_name, image_path)` |
| `data/images/<set>/<number>_<sha1>.jpg` | `01` | 948 MB | `02`, tests |
| `data/indices/phash_table.npz` | `02 --index phash` | 41 KB | `phash`: ids plus a 64-bit hash per card |
| `data/indices/sift.pkl` | `02 --index sift` | 263 MB | `sift`, `sift_exhaustive`: keypoints and 128-byte descriptors per card (RANSAC) |
| `data/indices/sift.faiss` + `sift.ids.npy` | `02 --index sift` | 231 + 7 MB | `sift` shortlist: IVF index over all ~1.68 M descriptors, plus row → card id |
| `data/indices/orb.pkl` | `02 --index orb` | 101 MB | `orb`, `orb_exhaustive`: keypoints and 32-byte binary descriptors per card |
| `data/indices/orb.faiss` + `orb.ids.npy` | `02 --index orb` | 67 + 7 MB | `orb` shortlist: binary IVF index, plus row → card id |
| `data/indices/dinov3.faiss` + `.ids.npy` + `.meta.json` | `02 --index dinov3` | 5.2 MB | `dinov3`: 3,365 × 384-d embeddings, exact inner product |
| `data/indices/radio.faiss` + `.ids.npy` + `.meta.json` | `02 --index radio` | 31 MB | `radio`: 3,365 × 2304-d embeddings, exact inner product |

Every index records the settings it was built with: the `.npz` stores `hash_size`, the `.pkl` header stores detector, keypoints and size, and `.meta.json` stores model, input size, target size and dim. On load, an identifier compares those settings with the current config. If they don't match, it refuses to load and names the `02_build_indices.py` command that rebuilds the index.

### 2.5 Models (`models/`)

| Path | What | Used by |
| --- | --- | --- |
| `det.onnx`, `cls.onnx`, `rec.onnx` | RapidOCR text detection, angle classification and recognition (16 MB total) | `ocr` |
| `dinov3/` | DINOv3 ViT-S/16 (86 MB), fine-tuned for MTG/Pokémon card retrieval with augmentations (blur, perspective, color). 224×224 input, 384-d CLS embedding | `dinov3` |
| `radio/` | NVIDIA RADIOv2.5-B (393 MB) plus its own model code (`hf_model.py` etc.). General-purpose, not card-tuned | `radio` |
| `yolo_obb_best.pt` | Planned YOLO OBB weights. **Missing** | `yolo_obb` |

### 2.6 Tests (`tests/`)

| File | Checks |
| --- | --- |
| `test_db.py` | Catalog loads deterministically and read-only; records are complete and immutable; lookups work; every image exists |
| `test_ocr_crops.py` | OCR reads an exact reference crop; the title box lines up in every set and for locations (writes `results/test_ocr_crops/name_crops.png`); ≥90% Top-1 at 503 and 300 px |
| `test_homography.py`, `test_indices.py` | Commented out until reworked |
| `test_corruptions.py` | Empty |

---

## 3. Setup pipeline

### `01_ingest_catalog.py`: catalog → database + images

1. Reads `data/allCards.json`.
2. Keeps each card's `id`, `simpleName` and full-size image URL.
3. Downloads the images, 8 at a time, skipping ones already on disk.
4. Writes `data/lorcana_cards.db` with the single table `cards(id, simple_name, image_path)`.

Result: 3,365 cards (one image returns 404 Not Found on the server) and 2,652 distinct names. A re-run with images present takes a few seconds; a first download takes several minutes.

### `02_build_indices.py`: reference images → lookup indices

Every reference scan is first resized to 360×503, so each index describes exactly what the detector hands identifiers. Location scans are already portrait (sideways), matching the detector's warp, so they are used as-is.

| `--index` | What it computes per card | Build time |
| --- | --- | --- |
| `phash` | 64-bit DCT hash | ~10 s |
| `sift` | ≤500 SIFT keypoints, then trains and fills an IVF-4096 8-bit scalar-quantized index | ~1.5 min |
| `orb` | ≤500 ORB keypoints, then trains and fills a binary IVF-4096 index | ~1 min |
| `dinov3` | 384-d CLS embedding, batches of 16 | not timed (≈ 3,365 × ~40 ms on CPU) |
| `radio` | 2304-d summary embedding, batches of 16 | not timed (≈ 3,365 × ~350 ms on CPU, so tens of minutes) |

---

## 4. Stage 1: detectors

### `classical`: contour detector (`src/detection/classical.py`)

#### How it runs

1. Shrinks the frame to 960 px wide for the search. Cards are still cut from the full-resolution frame.
2. Applies CLAHE (local contrast equalization) to the LAB lightness channel.
3. Gaussian blur → grayscale → Canny edges, plus a dilated-then-eroded copy that bridges small gaps in outlines.
4. Fits a minimum-area rotated rectangle to each contour and keeps it only if:
   - its area is 1–90% of the frame;
   - its aspect ratio is within 0.15 of 0.716;
   - its rectangularity is at least 0.9.
5. Keeps the largest of each set of nested outlines.
6. Orders the corners TL, TR, BR, BL (rotating sideways cards upright), then applies a perspective warp to 360×503.

**Output:** `DetectedCard(rectified_crop, quad_points, confidence=1.0, metadata={bbox, area_ratio, rectangularity})`, largest card first.

**Time:** ~8 ms per 1080p frame (~24 ms without the 960 px search). The time barely changes with the number of cards.

**Scoring:** none yet. `confidence` is always 1.0. Detector accuracy (IoU against labelled corners, recall) belongs in the planned harness.

#### Limits

- It needs a plain, contrasting background. Touching cards or busy wood grain can merge or be missed.
- On small cards (~180 px tall), the outline can include a few pixels of table. That shifts pHash noticeably.

### `yolo_obb` (not written)

This is planned as an Ultralytics YOLO oriented-box model with the same `DetectedCard` output. It needs trained weights, and a CUDA build of torch to be fast.

---

## 5. Stage 2: identifiers, and how each is scored

All identifiers take a 360×503 BGR crop and return `IdentificationResult`:

- `predicted_ids`: up to `top_k` card ids, best first.
- `scores`: one number per id in [0, 1], higher is better. **The formula is different for every identifier, so scores are not comparable across identifiers.**
- `metadata["confident"]`: the identifier's own yes/no on whether Top-1 can be trusted. The sandbox draws Top-1 green when true and orange with "?" when false.

| Identifier | Ranked by | `score` | `confident` when | Threshold in `benchmark.yaml` |
| --- | --- | --- | --- | --- |
| `ocr` | Levenshtein edit distance of name (low = good) | 1 − distance ÷ longer name length | best distance ≤ 5 **and** not tied with another name | `ocr.max_edit_distance: 5` |
| `phash` | Hamming distance of 64-bit hash (low = good) | 1 − bits ÷ 64 | best distance ≤ 14 bits | `phash.max_hamming_distance: 14` |
| `sift` / `orb` | RANSAC inlier count (high = good) | min(1, inliers ÷ 50) | any card reached ≥ 8 inliers; cards below 8 aren't returned at all | `features.min_inliers: 8` |
| `dinov3` / `radio` | Cosine similarity of embeddings (high = good) | cosine similarity | Top-1 ≥ 0.80 | `foundation.<model>.min_similarity: 0.80` |

### 5.1 `ocr`: read the name (`src/identification/ocr.py`)

1. Crops the name banner (`camera.yaml → ocr_regions.title_box`; locations use `location_title_box`).
2. Upscales the crop 3× and adds a 15 px border.
3. Runs RapidOCR (local ONNX) for detection, angle classification and recognition. The detector input is capped at 960 px.
4. Normalizes the text to the catalog's `simple_name` format, for example `ARIEL 3 4 On Human Legs` → `ariel on human legs`.
5. Ranks every name by edit distance. If only the start of a name was read, it is also compared against that many leading words, at a cost of +1 edit.

**Files:** `models/*.onnx` and the database. No index.

**Time:** ~107 of ~110 ms is RapidOCR.

**Strengths:** independent of the card art and glare on it.

**Weaknesses:**

- Collapses below ~250 px card height, because the version subtitle becomes unreadable. A bare name then ties every version of that character.
- A few full-art frames print the name outside the title box.
- It can never tell reprints apart.

### 5.2 `phash`: whole-card perceptual hash (`src/identification/phash.py`)

1. Converts the crop to grayscale.
2. Takes a DCT and keeps the signs of the 8×8 low-frequency coefficients against their median, giving 64 bits.
3. Computes the Hamming distance to all 3,365 hashes in one NumPy operation.

**Files:** `phash_table.npz`.

**Time:** ~1 ms.

**Strengths:** by far the fastest and smallest.

**Weaknesses:**

- **Sensitive to crop alignment.** A 180 px card cut 7 px too wide moved 12 bits and matched the wrong card, which was reported as confident.
- It will also be sensitive to glare, sleeves and lighting.

### 5.3 `sift` / `orb`: local keypoints + geometric verification (`src/identification/features.py`)

1. Detects up to 500 keypoints on grayscale: SIFT has 128-float descriptors (L2 distance), ORB has 256-bit descriptors (Hamming distance).
2. **Candidates** (`features.search`):
   - `shortlist` (default): each query descriptor finds its nearest neighbour among all ~1.68 M reference descriptors in the FAISS IVF index (`nprobe` 2 of 4096 clusters). Each neighbour votes for its card, and the 10 most-voted cards go on.
   - `exhaustive` (`sift_exhaustive` / `orb_exhaustive`): every card goes on. This needs only the `.pkl` and is the ground truth the shortlist approximates.
3. **Verification** per candidate: k=2 brute-force matching, Lowe's ratio test (0.75), then a RANSAC homography (5 px) if at least 10 matches survive. Candidates are ranked by inliers, with ratio-test survivors breaking ties.

**Files:** `<algo>.pkl` + `<algo>.faiss` + `<algo>.ids.npy` (exhaustive mode uses only the `.pkl`).

| Time split | Detect + describe | Shortlist search | Verify 10 cards | Total |
| --- | --- | --- | --- | --- |
| SIFT | ~22 ms | ~20 ms | ~57 ms | ~80–105 ms |
| ORB | ~5 ms | ~4 ms | ~23 ms | ~30 ms |

**Shortlist vs exhaustive:** the shortlist is ~250× faster than exhaustive for ORB and ~150–250× for SIFT, with the same Top-1 accuracy (§6). It contained the true card for 50 of 50 test queries at every setting tried.

**Strengths:**

- RANSAC requires matches to fit one geometric transform, so this is the most principled defence against wrong-but-confident answers.
- Robust to partial occlusion and perspective.

**Weaknesses:**

- Large indices (SIFT ~500 MB).
- SIFT is ~3× slower than ORB.
- Reprints with the same art verify equally well.

### 5.4 `dinov3` / `radio`: foundation-model embeddings (`src/identification/foundation.py`)

1. Resizes the crop to 360×503, then to the model input: DINOv3 224×224 (square, as it was trained), RADIO 320×448 (multiples of its 16 px patch).
2. Converts to RGB [0, 1] and applies the model's mean/std normalization (RADIO normalizes internally).
3. Runs one forward pass. DINOv3 gives `pooler_output`, its final CLS token (384-d). RADIO gives its summary vector (2304-d, its teachers' CLS tokens concatenated).
4. L2-normalizes the vector and searches the exact `IndexFlatIP`, where inner product equals cosine similarity. The search takes well under 1 ms; nearly all the time is the forward pass.

**Device:** `runtime.device: auto` picks CUDA, then MPS, then CPU, with fp16 only on CUDA. **Here it is CPU**, so the timings below are the slow case; a CUDA torch build on the 3060 Ti would be several times faster.

**Files:** `models/<model>/`, `<model>.faiss` + `.ids.npy` + `.meta.json`.

**Strengths:**

- DINOv3 is card-tuned (trained with blur, perspective and colour augmentation), fast enough on CPU (~44 ms), and has a tiny index.
- Neither model depends on text size or keypoints.

**Weaknesses:**

- RADIO is ~8× slower than DINOv3 on CPU, and its index is 6× bigger.
- Start-up is ~5–6 s (model load).
- The 0.80 confidence threshold has **not been validated**. On clean references every Top-1 clears it, but there is no negative test yet (a non-card, or a card not in the catalog) showing that wrong answers fall below it.

---

## 6. Comparison

### 6.1 How the comparison is scored

For each of the 150 sample cards at each simulated height:

- **Top-1:** Top-1's `simple_name` equals the true card's name. Names are compared rather than ids because reprints share a name and often identical art.
- **Top-5:** the true name is anywhere in the top 5.
- **Exact printing:** Top-1 id equals the true id, which is stricter.
- **Confident & wrong:** `confident` was true but Top-1 was wrong. **This is the worst live failure**, because the UI shows a green, wrong label.
- **Latency:** wall-clock time of `identify()` on one crop after one warm-up call; median and p95.
- **Start-up:** time to construct the identifier (load model and index).
- **5-card table:** a synthetic 1080p green table with five 320 px cards, through `classical` and then the identifier; cards named correctly and total identification time.

Exhaustive modes were run on a 12-card sample at 300 and 180 px only, because each query takes 8–40 s.

### 6.2 Accuracy

| Identifier | Top-1 @ 503 / 300 / 180 px | Top-5 @ 180 px | Exact printing @ 300 px | Confident & wrong @ 180 px |
| --- | --- | --- | --- | --- |
| `phash` | 100 / 100 / 100% | 100% | 96.7% | 0% |
| `orb` | 100 / 100 / 100% | 100% | 97.3% | 0% |
| `sift` | 100 / 100 / 100% | 100% | 98.7% | 0% |
| `dinov3` | 100 / 100 / 100% | 100% | 98.0% | 0% |
| `radio` | 100 / 100 / 100% | 100% | 96.7% | 0% |
| `ocr` | 98.7 / 96.7 / 35.3% | 61.3% | 77.3% | 2.7% |
| `orb_exhaustive` (n=12) | — / 100 / 100% | 100% | 91.7% | 0% |
| `sift_exhaustive` (n=12) | — / 100 / 100% | 100% | 100% | 0% |

**Reading this table:** on clean reference crops, every image-based identifier is perfect, so **this test does not separate them**. It only shows that each one works end to end and that OCR depends on card size. The OCR @ 180 px figure swings between runs (48.6% in an earlier run, 35.3% now); treat it as "unusable" rather than as a precise number. Separating the image methods needs real footage and the corruption sweeps (blur, tilt, glare, occlusion) in `benchmark.yaml`.

### 6.3 Latency and cost

| Identifier | Median (p95) per card | Start-up | 5-card table | Index on disk | Fits a 33 ms frame? |
| --- | --- | --- | --- | --- | --- |
| `phash` | 1 ms (2 ms) | 0.03 s | 5/5, 6 ms | 41 KB | Yes, even with 5 cards |
| `orb` | 30 ms (70 ms) | 0.2 s | 5/5, 190 ms | 175 MB | 1 card at the median |
| `dinov3` | 44 ms (50 ms) | 5.5 s | 5/5, 217 ms | 5 MB (+86 MB model) | No |
| `sift` | 80–105 ms (170 ms) | 0.7 s | 5/5, 612 ms | 501 MB | No |
| `ocr` | 110 ms (255 ms) | 0.6 s | 5/5, 701 ms | none (+16 MB models) | No |
| `radio` | 365 ms (380 ms) | 6.0 s | 5/5, 1,855 ms | 31 MB (+393 MB model) | No |
| `orb_exhaustive` | ~8 s (15 s) | 0.1 s | — | 101 MB | No: offline baseline only |
| `sift_exhaustive` | ~14–20 s (20–39 s) | 0.5 s | — | 263 MB | No: offline baseline only |

DINOv3 has the **tightest p95** of the useful options (50 ms, against a 44 ms median). Its cost doesn't depend on image content, unlike SIFT/ORB, whose verification time varies with how many keypoints match.

### 6.4 Summary of trade-offs

| | Best at | Main risk | Use it for |
| --- | --- | --- | --- |
| `phash` | Speed, size | Crop misalignment, glare: confident-wrong at the threshold edge | First pass on well-cropped cards |
| `orb` | Speed with geometric verification | Fewer, weaker keypoints in blur or low light | Default live identifier on CPU |
| `sift` | Strongest keypoint matching | 3× ORB's time, 500 MB index | When ORB fails to verify |
| `dinov3` | Learned robustness to blur, perspective and colour (by training); steady latency | Unvalidated confidence threshold; slow start-up | Strong candidate once corruption tests run; much faster on GPU |
| `radio` | General-purpose features | ~8× DINOv3's cost on CPU for no measured gain | Research comparison; needs GPU |
| `ocr` | Independent of art | Card size ≥ ~250 px required; can't split reprints | Tie-breaker or cross-check on large cards |
| `*_exhaustive` | Ground truth for the shortlist | Seconds per card | Validating shortlist settings offline |

---

## 7. Live use (`03b_live_sandbox.py`)

```text
python scripts/03b_live_sandbox.py --mode detector   --detector classical
python scripts/03b_live_sandbox.py --mode identifier --identifier dinov3
python scripts/03b_live_sandbox.py --mode full       --detector classical --identifier orb
python scripts/03b_live_sandbox.py --mode full       --image tests/images
```

**Modes:**

- `detector` outlines each card and shows a strip of its rectified crops.
- `identifier` identifies whatever is inside the yellow on-screen guide. A second window shows the crop (with the OCR title box for `ocr`) and a panel with the latest pass time, the OCR text, and the top-k names, ids and scores. Top-1 is green when confident and orange otherwise.
- `full` labels each detected card with its Top-1 name and score, and shows detector and last-pass timing.

**How it runs:**

- A `FrameGrabber` thread keeps only the newest camera frame, so lag doesn't build up.
- The camera uses MJPG at 30 fps. On Windows/DirectShow, MJPG must be requested *after* the resolution, or the camera falls back to YUY2 at ~2 fps.
- Identification runs in a separate process (`BackgroundIdentifier`); OCR is limited to half the cores. A new pass starts at most every 0.2 s, and only after the last one finishes.
- In `full` mode, labels follow the nearest card within 150 px between passes.

| Identifier | One pass over 5 cards | Label refresh with 5 cards |
| --- | --- | --- |
| `phash` | ~6 ms | every 0.2 s (the interval cap) |
| `orb` | ~190 ms | ~every 0.2–0.3 s |
| `dinov3` | ~220 ms | ~every 0.25 s (plus ~5 s at start-up) |
| `sift` | ~600 ms | ~every 0.6 s |
| `ocr` | ~700 ms | ~every 0.7 s |
| `radio` | ~1.9 s | ~every 2 s |
| `*_exhaustive` | 40 s – 2 min | not usable live |

**Card size matters most.** Keep each card at least ~300 px tall in a 1080p frame (about a quarter of the frame height). Below ~220 px, OCR loses the version line and pHash becomes sensitive to the detector's crop edges.

---

## 8. Not done yet

- `yolo_obb` detector and its weights.
- `04_run_benchmark.py`, `src/evaluation/*`, `src/utils/{corruptions,timer,device}.py` and `05_generate_plots.py`. These are what will actually separate the image identifiers: real captures, corruption sweeps, per-stage latency logs and plots.
- Validation of each confidence threshold against negatives (non-cards, unknown cards) and corrupted crops.
- A CUDA torch build, to measure `dinov3` and `radio` on the 3060 Ti.
- `03a_capture_video.py`, `test_homography.py` and `test_indices.py` still need reworking; `test_corruptions.py` is empty.
