<!-- markdownlint-configure-file { "MD024": { "siblings_only": true } } -->

# Visionborn pipeline breakdown

This document covers how each card-recognition pipeline runs, which files it creates and uses, how its output is scored, and how the pipelines compare on speed and accuracy on this machine.

**Measured on:** AMD Ryzen (Zen 3), 12 threads, NVIDIA RTX 3060 Ti (8 GB). Python 3.14, OpenCV 5.0, FAISS 1.16, torch `2.15.0+cu132` (CUDA 13.2). Measured 2026-11-17.

- `dinov3` and `radio` run on the **GPU** (CUDA, FP16). `dinov3_cpu` and `radio_cpu` are the same identifiers forced onto the CPU (FP32), for a side-by-side comparison (§6.4). All four were measured back to back in one session with nothing else running.
- Everything else (`classical`, `phash`, `sift`, `orb`, `ocr`, FAISS search) is **CPU-only by design**: OpenCV is not a CUDA build, FAISS is `faiss-cpu`, and RapidOCR uses CPU onnxruntime. Only the PyTorch models can use a GPU.

**Measured with:** 150 reference cards (every ~22nd non-location card). Each card was shrunk to a given height and then rectified back to 360×503, which simulates a card that many pixels tall in a 1080p frame. A synthetic 1080p table of 5 cards was also run through the detector. These images are clean: no glare, blur, sleeves or perspective tilt. Real webcam footage will score lower; measuring that is the job of `04_run_benchmark.py` and the corruption sweeps (not written yet, §9).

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
| Identifier | `dinov3` (GPU) | Done | ~12 ms |
| Identifier | `radio` (GPU) | Done | ~12 ms |
| Identifier | `orb` | Done | ~30 ms |
| Identifier | `dinov3_cpu` | Done (baseline) | ~40 ms |
| Identifier | `sift` | Done | ~80–105 ms |
| Identifier | `ocr` | Done | ~110 ms |
| Identifier | `radio_cpu` | Done (baseline) | ~380 ms |
| Identifier | `orb_exhaustive` | Done (baseline) | ~8 s |
| Identifier | `sift_exhaustive` | Done (baseline) | ~14–20 s |

At 30 fps, each frame has a **33 ms budget**. The detector, pHash and, on the GPU, about two DINOv3 or RADIO cards fit within it. Anything more is too slow to run every frame, so `03b_live_sandbox.py` identifies in a background process and reuses the latest labels between passes (§8).

---

## 2. Files: what exists and what it does

### 2.1 Scripts (`scripts/`), run in order

| File | What it does | Creates |
| --- | --- | --- |
| `01_ingest_catalog.py` | Reads the card catalog JSON, downloads every card image and writes the SQLite catalog | `data/lorcana_cards.db`, `data/images/<set>/*.jpg` |
| `02_build_indices.py` | Turns every reference image into the lookup index each identifier searches (`--index phash/sift/orb/dinov3/radio/all`). Prints which device each model embeds on and frees GPU memory between DINOv3 and RADIO | everything in `data/indices/` (§3) |
| `03a_capture_video.py` | Records evaluation footage. **Commented out** until it is reworked for the new pipeline | — |
| `03b_live_sandbox.py` | Live (webcam) or still-image debugger: `--mode detector / identifier / full`. `--identifier all` runs every live-usable identifier side by side (§8.1) | nothing (on-screen only) |
| `04_run_benchmark.py` | Planned benchmark harness. **Empty** | planned: `results/raw_logs/`, `results/summary_tables/` |
| `05_generate_plots.py` | Planned accuracy, latency and sweep charts. **Empty** | planned: `results/figures/` |

### 2.2 Library code (`src/`)

| File | What it does |
| --- | --- |
| `__init__.py` | Sets `PYTORCH_ENABLE_MPS_FALLBACK=1` before anything imports torch (§6.4) |
| `detection/base.py` | `BaseDetector` interface and the `DetectedCard(rectified_crop, quad_points, confidence, metadata)` output |
| `detection/classical.py` | `ClassicalDetector`: CLAHE + Canny + contour filtering + perspective warp (§5) |
| `detection/yolo_obb.py` | Planned learned detector. **Empty** |
| `identification/base.py` | `BaseIdentifier` interface and the `IdentificationResult(predicted_ids, scores, metadata)` output; `top1_id` and `top1_score` helpers |
| `identification/ocr.py` | `OCRIdentifier`: reads the name banner with RapidOCR and fuzzy-matches it against card names |
| `identification/phash.py` | `PHashIdentifier`: 64-bit perceptual hash plus Hamming-distance search |
| `identification/features.py` | `FeatureIdentifier(algorithm="sift"/"orb", search="shortlist"/"exhaustive")`: keypoints, FAISS shortlist, RANSAC verification. Also holds `create_detector` and `build_global_index`, which `02_build_indices.py` reuses so queries and the index always match |
| `identification/foundation.py` | `FoundationIdentifier(model_name="dinov3"/"radio", device=None/"cpu"/…)`: ViT embedding plus exact cosine search. Gets its device and FP16 setting from `utils/device.py`; `device=` overrides `benchmark.yaml` (the sandbox's `*_cpu` identifiers pass `"cpu"`). Also holds `build_embedding_index` and `meta_path`, which `02_build_indices.py` reuses |
| `utils/config.py` | Loads the three YAML configs; `ProjectConfig.path()` / `resolve_path()` resolve paths against the repo root |
| `utils/db.py` | `CardDatabase`: loads the whole SQLite catalog into memory, read-only. Provides `get_by_id`, `get_by_name`, `all_records`, `resolve_image_path` |
| `utils/device.py` | Where every PyTorch module runs (§6.4): `get_device` (CUDA → Apple MPS → CPU), `supports_fp16` / `autocast` (FP16 on CUDA only), `sync_device` (wait for the GPU before reading a timer), `clear_memory` (free GPU cache between models), `get_hardware_info` (host and GPU specs for logs), `mps_fallback_enabled` |
| `evaluation/harness.py`, `evaluation/metrics.py`, `utils/corruptions.py`, `utils/timer.py` | Planned. **Empty** |

### 2.3 Configs (`configs/`)

| File | Holds |
| --- | --- |
| `paths.yaml` | Database, image, index and model paths, plus the index file names |
| `benchmark.yaml` | Runtime device (`auto`) / FP16, detector settings and every identifier's thresholds (§6), plus corruption sweep levels |
| `camera.yaml` | Rectified size (360×503, aspect 0.7159), OCR crop boxes and camera profiles (`usb_webcam_1080p`, `iphone_16`) |

### 2.4 Catalog data (not in git)

| File | Made by | Size | Used by |
| --- | --- | --- | --- |
| `data/allCards.json` | downloaded by hand (tracked in git) | 9 MB | `01` (input) and tests (card types) |
| `data/lorcana_cards.db` | `01` | 0.5 MB | everything: `cards(id, simple_name, image_path)` |
| `data/images/<set>/<number>_<sha1>.jpg` | `01` | 948 MB | `02`, tests |

The lookup indices built from these are in §3.

### 2.5 Models (`models/`)

| Path | What | Used by |
| --- | --- | --- |
| `det.onnx`, `cls.onnx`, `rec.onnx` | RapidOCR text detection, angle classification and recognition (16 MB total) | `ocr` |
| `dinov3/` | DINOv3 ViT-S/16 (86 MB), fine-tuned for MTG/Pokémon card retrieval with augmentations (blur, perspective, color). 224×224 input, 384-d CLS embedding | `dinov3` |
| `radio/` | NVIDIA RADIOv2.5-B (393 MB) plus its own model code (`hf_model.py` etc.). General-purpose, not card-tuned | `radio` |
| `best.pt` | Lorcana YOLO26 OBB weights from `scripts/02c_train_yolo_obb.py`. **Not trained yet** | `yolo_obb` |

### 2.6 Tests (`tests/`)

`pytest` runs **112 passed, 1 skipped** on this machine. The skip is `test_real_mps_round_trip`, which needs an Apple Silicon GPU; on a Mac, `test_real_cuda_round_trip` is skipped instead.

| File | Checks |
| --- | --- |
| `conftest.py` | Not a test. Imports `src` first so the MPS fallback is set before torch loads. Shared fixtures: `mock_paths` (a `paths.yaml` redirected into a temp folder), `sample_card_crop` / `sample_gray_crop` (synthetic 360×503 cards with the name and collector number inside the OCR boxes) and `temp_db` (a 3-card catalog with the real schema and images) |
| `test_db.py` | Catalog loads deterministically and read-only; records are complete and immutable; lookups work; every image exists |
| `test_device.py` | CUDA → MPS → CPU priority, explicit requests and their errors, the MPS fallback and its warning, FP16 only on CUDA, `sync_device` / `clear_memory` call the right backend, `get_hardware_info` for CUDA, MPS and CPU. Backends are faked so every branch runs on any machine, plus a real round trip on whichever GPU exists |
| `test_indices.py` | Every real index lines up 1-to-1 with the SQLite ids and matches the current config; every loader fails cleanly on a missing, stale or misaligned file (§3.6); `FoundationIdentifier(device="cpu")` forces CPU + FP32, overrides the config, and asking for a missing GPU raises |
| `test_ocr_crops.py` | OCR reads an exact reference crop; the title box lines up in every set and for locations (writes `results/test_ocr_crops/name_crops.png`); ≥90% Top-1 at 503 and 300 px |
| `test_homography.py` | Commented out until reworked |
| `test_corruptions.py` | Empty |

---

## 3. Lookup indices (`data/indices/`)

### 3.1 What an index is and why each identifier needs one

An identifier answers "which of the 3,365 catalog cards is this crop?". Comparing the crop against 3,365 full images at query time would be far too slow, so `02_build_indices.py` does the expensive part once, offline: it turns every reference image into the compact **representation** that identifier compares, and stores them all in an **index** built for fast search.

Each identifier compares a different representation, so each needs its own index:

| Identifier | Compares | Index | Search |
| --- | --- | --- | --- |
| `phash` | one 64-bit fingerprint per card | `phash_table.npz` | brute force, all cards (~1 ms) |
| `sift` / `orb` | up to ~500 local keypoints per card | `<algo>.pkl` (+ `<algo>.faiss` + `<algo>.ids.npy` for the shortlist) | approximate shortlist, then exact geometric check |
| `dinov3` / `radio` | one embedding vector per card | `<model>.faiss` + `.ids.npy` + `.meta.json` | exact cosine search, all cards (<1 ms) |
| `ocr` | the card's name text | none: names come straight from the SQLite catalog | edit distance over 2,652 names |

| File | Size | Rows | Build time |
| --- | --- | --- | --- |
| `phash_table.npz` | 41 KB | 3,365 cards | ~10 s |
| `sift.pkl` | 263 MB | 3,365 cards | ~1.5 min (with `sift.faiss`) |
| `sift.faiss` + `sift.ids.npy` | 231 MB + 7 MB | 1,683,210 descriptors | (part of `--index sift`) |
| `orb.pkl` | 101 MB | 3,365 cards | ~1 min (with `orb.faiss`) |
| `orb.faiss` + `orb.ids.npy` | 67 MB + 7 MB | ~1.68 M descriptors | (part of `--index orb`) |
| `dinov3.faiss` + `.ids.npy` + `.meta.json` | 5.2 MB | 3,365 × 384-d | **~9 s on GPU** (~2 min on CPU) |
| `radio.faiss` + `.ids.npy` + `.meta.json` | 31 MB | 3,365 × 2304-d | **~21 s on GPU** (~19 min on CPU) |

DINOv3/RADIO build times are estimated from the measured throughput of a batch of 16 crops (`build_batch_size`), multiplied out to 3,365 cards.

Before any representation is computed, every reference scan is resized to the rectified size (360×503). That way, each index describes exactly what the detector will hand the identifier at query time. Location scans are already portrait (sideways), matching the detector's warp, so they are used as-is.

### 3.2 `phash_table.npz`: perceptual-hash table

**What it is:** a compressed NumPy archive with three arrays:

- `ids`: `int32`, one SQLite card id per row.
- `hashes`: `uint8`, shape (cards, 64); each row is the card's 64 hash bits stored as 0/1.
- `hash_size`: the hash width it was built with (8 → 8×8 = 64 bits).

**How a hash is made:** the card is converted to grayscale and shrunk, then a 2-D DCT (discrete cosine transform) splits it into frequency components. The 8×8 lowest-frequency coefficients describe the card's overall light/dark layout. Each bit records whether one coefficient is above or below their median. Fine detail, small noise and JPEG artefacts barely change it; a different card changes many bits.

**What it does at query time:** `phash` hashes the crop the same way, compares it with all 3,365 rows in one NumPy operation, and counts differing bits (the Hamming distance). The fewest differing bits wins.

**Why it's used:** it is the cheapest possible whole-card comparison: 41 KB on disk, ~1 ms per query, no model and no search structure (64 bits × 3,365 cards is small enough to check every row). That makes it the baseline for the benchmark and a fast first pass. The price is that a crop shifted by a few pixels, or glare, flips bits too (§6.2).

### 3.3 `sift.pkl` / `orb.pkl`: per-card keypoints and descriptors

**What it is:** a pickled dictionary:

```text
{
  "detector": "SIFT" | "ORB",       # settings the file was built with
  "max_keypoints": 500,
  "target_size": (360, 503),
  "cards": {
    <card id>: {
      "pts":  float32 (n, 7)        # x, y, size, angle, response, octave, class_id per keypoint
      "desc": uint8   (n, 128)      # SIFT: 128 gradient-histogram values per keypoint
              uint8   (n, 32)       # ORB: 256 binary comparisons, packed into 32 bytes
    }, ...
  }
}
```

A **keypoint** is a distinctive spot on the card, such as a corner or a blob of contrast. Its **descriptor** summarises the pixels around it, so the same spot can be found again in another photo, even rotated, scaled or partly covered. SIFT descriptors are richer and compared by L2 (Euclidean) distance. ORB descriptors are binary, compared by Hamming distance, and much cheaper to compute and compare.

**What it does at query time:** this file is the **verification** half of `sift` / `orb`. For each candidate card, the query's descriptors are matched against that card's descriptors, and Lowe's ratio test drops ambiguous matches. RANSAC then checks whether the surviving matches' **positions** (`pts` x, y) fit one consistent perspective transform. Real matches line up geometrically and chance matches don't, so the inlier count is a strong signal that the card really is the same one.

**Why it's used, and why it's stored this way:**

- RANSAC needs keypoint positions, not just descriptors, so the per-card layout must be kept. A flat descriptor index alone can't verify geometry.
- Cards have different numbers of keypoints (usually 500; up to ~503 for SIFT, because OpenCV keeps keypoints tied at the cutoff), so a dictionary of per-card arrays fits better than one rectangular array.
- Keypoints are stored as plain `float32` rows instead of OpenCV `KeyPoint` objects. Millions of Python objects would make the pickle much bigger and slow to load.
- It is the only file `*_exhaustive` mode needs, which makes it the ground truth the shortlist is checked against.

### 3.4 `sift.faiss` / `orb.faiss` + `.ids.npy`: global descriptor index (shortlist)

**What it is:**

- **`<algo>.faiss`:** every reference descriptor from every card (~1.68 M rows) in one FAISS IVF (inverted file) index. The descriptor space is split into 4,096 clusters (`features.index_nlist`), and each descriptor is filed under its nearest cluster centre.
  - SIFT: `IndexIVFScalarQuantizer`, 8-bit, L2 distance. 8-bit storage is lossless here, because SIFT values are already 0–255 (they are stored as `uint8` in the `.pkl`).
  - ORB: `IndexBinaryIVF`, Hamming distance on the 256-bit descriptors.
  - The clustering is trained on a fixed-seed sample of 160,000 descriptors, so rebuilds are identical.
- **`<algo>.ids.npy`:** `int32`, one card id per FAISS row. FAISS only knows row numbers; this file says which card each row's descriptor came from.

**What it does at query time:** this is the **candidate** half of `sift` / `orb` in `shortlist` mode. Each of the query's ~500 descriptors looks up its single nearest neighbour among all 1.68 M reference descriptors, searching only the 2 nearest clusters (`features.index_nprobe`). Each neighbour votes for the card it belongs to, via `.ids.npy`. The 10 most-voted cards (`features.shortlist_size`) go on to RANSAC verification against the `.pkl`.

**Why it's used:** verification is accurate but costs a few milliseconds per card. Running it on all 3,365 cards (`exhaustive` mode) takes 8–20 s per query. One approximate nearest-neighbour search over all descriptors narrows that to 10 cards in 4–20 ms, so `orb` drops to ~30 ms and `sift` to ~80–105 ms. On the test set, the true card was in the shortlist for 50 of 50 queries. Being approximate is fine here, because RANSAC re-checks every shortlisted card exactly.

### 3.5 `dinov3.faiss` / `radio.faiss` + `.ids.npy` + `.meta.json`: embedding indices

**What it is:**

- **`<model>.faiss`:** a FAISS `IndexFlatIP` holding one **embedding** per card: 384 numbers for DINOv3 (its final CLS token), 2,304 for RADIO (its teachers' summary tokens concatenated). Every row is L2-normalized, so inner product equals cosine similarity.
- **`<model>.ids.npy`:** `int32`, the card id of each row.
- **`<model>.meta.json`:** the settings the embeddings were made with: `model`, `input_size` (224×224 or 320×448), `target_size` (360×503) and `dim`.

An **embedding** is a neural network's summary of a whole image as a vector. Visually similar images get vectors pointing in similar directions. DINOv3 here was fine-tuned on trading cards with blur, perspective and colour augmentation, so a blurry or tilted photo of a card should still land close to that card's clean scan.

**What it does at query time:** `dinov3` / `radio` embed the crop (on the GPU), normalize it, and compare it with all 3,365 rows. The highest cosine similarity wins.

**Why it's used, and why it's stored this way:**

- **Exact flat search instead of IVF:** 3,365 vectors is tiny. Checking every row takes well under 1 ms, so an approximate index would add error for no speed gain. Nearly all the identifier's time is the network's forward pass, not the search.
- **`.meta.json`:** an embedding depends on the model and on exactly how the crop was resized before the model saw it. If `benchmark.yaml`'s input size or `camera.yaml`'s rectified size changes, old embeddings no longer match new queries. That wouldn't crash; accuracy would just quietly drop. The sidecar lets the identifier detect this and refuse to load.
- **One index serves every device:** embeddings from FP16 on CUDA, FP32 on Apple MPS or FP32 on CPU differ only by rounding, so there is no separate GPU or CPU index. `dinov3` and `dinov3_cpu` load the same `dinov3.faiss`. The current files were built on the CPU and scored identically when queried from the GPU (§7.2). `.meta.json` deliberately records no device or precision, because neither makes an index stale.

### 3.6 Alignment and staleness checks

Every index row must point at the right card. A misaligned file doesn't crash; it silently reports the wrong card. Three things guard against that:

1. **Rows follow the SQLite catalog.** `02_build_indices.py` walks `CardDatabase.all_records()` in primary-key order, so every per-card index (`phash`, the `.pkl`s, the embedding indices) has each catalog id exactly once, in id order. The global descriptor index's `.ids.npy` repeats each card's id once per descriptor, in the `.pkl`'s card order.
2. **Each file records its build settings, and the loader compares them with the current config:**

   | Index | Records | Refuses to load (`ValueError`) when |
   | --- | --- | --- |
   | `phash_table.npz` | `hash_size` | `phash.hash_size` changed |
   | `<algo>.pkl` | detector, `max_keypoints`, `target_size` | `features.max_keypoints` or the rectified size changed |
   | `<algo>.faiss` + `.ids.npy` | — | row count or row → card order doesn't match the `.pkl` (e.g. one file rebuilt without the other) |
   | `<model>.faiss` + `.meta.json` | model, input size, target size, dim | input size, rectified size or model changed; FAISS row count ≠ `.ids.npy` length |

   A missing file raises `FileNotFoundError`. Every error names the `02_build_indices.py --index …` command that fixes it.
3. **`tests/test_indices.py` checks both directions:**
   - The real files match the live catalog: same ids, same order, no duplicates, correct shapes and dimensions, unit-length embeddings, and keypoints inside the 360×503 crop.
   - Every loader fails cleanly on small temporary indices that are missing, stale or misaligned.

   The keypoint-position check found one corrupt SIFT keypoint (card 3585, x ≈ 5×10²¹) in the earlier build. `sift.pkl` and `sift.faiss` were rebuilt on 2026-11-17 and now pass.

**When to rebuild:**

| You changed | Rebuild |
| --- | --- |
| The catalog (`01_ingest_catalog.py` re-run with new cards) | `--index all` |
| `camera.yaml → rectification` size | `--index all` |
| `phash.hash_size` | `--index phash` |
| `features.max_keypoints` or `features.index_nlist` | `--index sift` and/or `--index orb` |
| `foundation.<model>.input_width/height`, or the model weights | `--index <model>` |
| Thresholds (`max_hamming_distance`, `lowe_ratio`, `min_inliers`, `min_similarity`, `shortlist_size`, `index_nprobe`, …) | nothing: these are read at query time |

---

## 4. Setup pipeline

### `01_ingest_catalog.py`: catalog → database + images

1. Reads `data/allCards.json`.
2. Keeps each card's `id`, `simpleName` and full-size image URL.
3. Downloads the images, 8 at a time, skipping ones already on disk.
4. Writes `data/lorcana_cards.db` with the single table `cards(id, simple_name, image_path)`.

Result: 3,365 cards (one image returns 404 Not Found on the server) and 2,652 distinct names. A re-run with images present takes a few seconds; a first download takes several minutes.

### `02_build_indices.py`: reference images → lookup indices

Builds the files described in §3, one `--index` at a time or all of them. `dinov3` and `radio` embed in batches of 16 on whatever `get_device()` picks. The script prints the device, and frees the model and GPU cache before the next model loads.

---

## 5. Stage 1: detectors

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

This is planned as an Ultralytics YOLO oriented-box model with the same `DetectedCard` output. It needs trained weights. The CUDA torch build it needs to be fast is now installed.

---

## 6. Stage 2: identifiers, and how each is scored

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

### 6.1 `ocr`: read the name (`src/identification/ocr.py`)

1. Crops the name banner (`camera.yaml → ocr_regions.title_box`; locations use `location_title_box`).
2. Upscales the crop 3× and adds a 15 px border.
3. Runs RapidOCR (local ONNX) for detection, angle classification and recognition. The detector input is capped at 960 px.
4. Normalizes the text to the catalog's `simple_name` format, for example `ARIEL 3 4 On Human Legs` → `ariel on human legs`.
5. Ranks every name by edit distance. If only the start of a name was read, it is also compared against that many leading words, at a cost of +1 edit.

**Files:** `models/*.onnx` and the database. No index.

**Time:** ~107 of ~110 ms is RapidOCR (CPU).

**Strengths:** independent of the card art and glare on it.

**Weaknesses:**

- Collapses below ~250 px card height, because the version subtitle becomes unreadable. A bare name then ties every version of that character.
- A few full-art frames print the name outside the title box.
- It can never tell reprints apart.

### 6.2 `phash`: whole-card perceptual hash (`src/identification/phash.py`)

1. Converts the crop to grayscale.
2. Takes a DCT and keeps the signs of the 8×8 low-frequency coefficients against their median, giving 64 bits.
3. Computes the Hamming distance to all 3,365 hashes in one NumPy operation.

**Files:** `phash_table.npz` (§3.2).

**Time:** ~1 ms.

**Strengths:** by far the fastest and smallest.

**Weaknesses:**

- **Sensitive to crop alignment.** A 180 px card cut 7 px too wide moved 12 bits and matched the wrong card, which was reported as confident.
- It will also be sensitive to glare, sleeves and lighting.

### 6.3 `sift` / `orb`: local keypoints + geometric verification (`src/identification/features.py`)

1. Detects up to 500 keypoints on grayscale: SIFT has 128-value descriptors (L2 distance), ORB has 256-bit descriptors (Hamming distance).
2. **Candidates** (`features.search`):
   - `shortlist` (default): each query descriptor finds its nearest neighbour in the global FAISS index (§3.4). Each neighbour votes for its card, and the 10 most-voted cards go on.
   - `exhaustive` (`sift_exhaustive` / `orb_exhaustive`): every card goes on. This needs only the `.pkl` and is the ground truth the shortlist approximates.
3. **Verification** per candidate (§3.3): k=2 brute-force matching, Lowe's ratio test (0.75), then a RANSAC homography (5 px) if at least 10 matches survive. Candidates are ranked by inliers, with ratio-test survivors breaking ties.

**Files:** `<algo>.pkl` + `<algo>.faiss` + `<algo>.ids.npy` (exhaustive mode uses only the `.pkl`).

**Device:** CPU only. OpenCV here has no CUDA support and FAISS is `faiss-cpu` (there is no `faiss-gpu` for Windows), so a GPU doesn't change these numbers.

| Time split | Detect + describe | Shortlist search | Verify 10 cards | Total |
| --- | --- | --- | --- | --- |
| SIFT | ~22 ms | ~20 ms | ~57 ms | ~80–105 ms |
| ORB | ~5 ms | ~4 ms | ~23 ms | ~30 ms |

**Shortlist vs exhaustive:** the shortlist is ~250× faster than exhaustive for ORB and ~150–250× for SIFT, with the same Top-1 accuracy (§7). It contained the true card for 50 of 50 test queries at every setting tried.

**Strengths:**

- RANSAC requires matches to fit one geometric transform, so this is the most principled defence against wrong-but-confident answers.
- Robust to partial occlusion and perspective.

**Weaknesses:**

- Large indices (SIFT ~500 MB).
- SIFT is ~3× slower than ORB.
- Reprints with the same art verify equally well.

### 6.4 `dinov3` / `radio`: foundation-model embeddings (`src/identification/foundation.py`)

1. Resizes the crop to 360×503, then to the model input: DINOv3 224×224 (square, as it was trained), RADIO 320×448 (multiples of its 16 px patch).
2. Converts to RGB [0, 1] and applies the model's mean/std normalization (RADIO normalizes internally).
3. Runs one forward pass. DINOv3 gives `pooler_output`, its final CLS token (384-d). RADIO gives its summary vector (2304-d, its teachers' CLS tokens concatenated).
4. L2-normalizes the vector and searches the exact `IndexFlatIP` (§3.5), where inner product equals cosine similarity. The search takes well under 1 ms; nearly all the time is the forward pass.

**Device** (`src/utils/device.py`): with `runtime.device: auto`, `get_device()` picks the best backend the machine has.

| Machine | Device | Precision | Notes |
| --- | --- | --- | --- |
| Windows + NVIDIA (this PC) | `cuda` | FP16 (autocast) | Needs a CUDA torch build; torch 2.15 is only published for `cu132`; `uv sync` installs it from that index (see `pyproject.toml`) |
| Apple Silicon Mac | `mps` | FP32 | The standard PyPI torch that `uv sync` installs includes MPS. Any op without an MPS kernel runs on the CPU instead of crashing, because `src/__init__.py` sets `PYTORCH_ENABLE_MPS_FALLBACK=1` before torch is imported. `get_device()` warns if it's off |
| Anything else | `cpu` | FP32 | — |

- Setting `device: cuda` or `mps` explicitly raises an error if that backend is missing, rather than quietly falling back to the CPU.
- FP16 is CUDA-only (`supports_fp16`). On the 150-card test it gave the same Top-1 as FP32 on the CPU.
- Measured on this PC: peak GPU memory is ~130 MB for DINOv3 and ~640 MB for RADIO, so both fit easily in 8 GB, even together.

**GPU vs CPU side by side:** passing `device="cpu"` (or choosing `dinov3_cpu` / `radio_cpu` in the sandbox) forces the CPU, the same way `search="exhaustive"` gives the `sift` / `orb` baseline. It uses the same model, index and code; only the device and precision change.

| | `dinov3` (GPU, FP16) | `dinov3_cpu` (FP32) | `radio` (GPU, FP16) | `radio_cpu` (FP32) |
| --- | --- | --- | --- | --- |
| Median (p95) per card | 11.8 ms (12.9 ms) | 39.7 ms (44.5 ms) | 12.3 ms (13.2 ms) | 378 ms (415 ms) |
| GPU speed-up | **3.4×** | — | **31×** | — |
| 5 cards in a row | 62 ms | 186 ms | 62 ms | 1,922 ms |
| Embed the catalog (`02 --index …`) | ~9 s | ~2 min | ~21 s | ~19 min |
| Top-1 @ 503 / 300 / 180 px | 100 / 100 / 100% | 100 / 100 / 100% | 100 / 100 / 100% | 100 / 100 / 100% |
| Exact printing @ 300 / 180 px | 98.0 / 94.7% | 98.0 / 94.7% | 96.7 / 95.3% | 96.7 / 95.3% |
| Peak GPU memory | ~130 MB | — | ~640 MB | — |

- **The GPU erases the difference between the models.** On the CPU, RADIO's bigger network (2304-d output, 320×448 input) costs ~10× DINOv3. On the GPU both finish in ~12 ms, because what remains is mostly the fixed cost of resizing, copying the crop to the GPU and launching the work, not the model itself.
- **Accuracy is identical:** every Top-1 and exact-printing figure matches between FP16 on the GPU and FP32 on the CPU.

**Files:** `models/<model>/`, `<model>.faiss` + `.ids.npy` + `.meta.json`.

**Strengths:**

- On the GPU, both run at ~12 ms per card, so about two cards fit in a 33 ms frame.
- On the GPU, RADIO is no slower than DINOv3; on the CPU it is ~10× slower (see the side-by-side table).
- DINOv3 is card-tuned (trained with blur, perspective and colour augmentation) and has a tiny index.
- Neither model depends on text size or keypoints.

**Weaknesses:**

- `identify()` embeds one crop per forward pass, so 5 cards take ~5× as long (~62 ms on the GPU). `extract_embeddings()` already accepts a batch, so batching all cards in a frame is an easy future speed-up.
- Start-up is ~1–4 s on the GPU (model load; the first model also pays CUDA initialization), ~5–6 s on the CPU.
- RADIO's index is 6× bigger than DINOv3's.
- The 0.80 confidence threshold has **not been validated**. On clean references every Top-1 clears it, but there is no negative test yet (a non-card, or a card not in the catalog) showing that wrong answers fall below it.

---

## 7. Comparison

### 7.1 How the comparison is scored

For each of the 150 sample cards at each simulated height:

- **Top-1:** Top-1's `simple_name` equals the true card's name. Names are compared rather than ids because reprints share a name and often identical art.
- **Top-5:** the true name is anywhere in the top 5.
- **Exact printing:** Top-1 id equals the true id, which is stricter.
- **Confident & wrong:** `confident` was true but Top-1 was wrong. **This is the worst live failure**, because the UI shows a green, wrong label.
- **Latency:** wall-clock time of `identify()` on one crop after one warm-up call; median and p95. GPU timings call `sync_device()` before and after, so they include all queued GPU work.
- **Start-up:** time to construct the identifier (load model and index).
- **5-card table:** a synthetic 1080p green table with five 320 px cards, through `classical` and then the identifier; cards named correctly and total identification time. The `dinov3` / `radio` rows (GPU and `_cpu`) time 5 sequential `identify()` calls, as the sandbox's background process makes them.

Exhaustive modes were run on a 12-card sample at 300 and 180 px only, because each query takes 8–40 s.

### 7.2 Accuracy

| Identifier | Top-1 @ 503 / 300 / 180 px | Top-5 @ 180 px | Exact printing @ 300 px | Confident & wrong @ 180 px |
| --- | --- | --- | --- | --- |
| `phash` | 100 / 100 / 100% | 100% | 96.7% | 0% |
| `orb` | 100 / 100 / 100% | 100% | 97.3% | 0% |
| `sift` | 100 / 100 / 100% | 100% | 98.7% | 0% |
| `dinov3` (GPU, FP16) | 100 / 100 / 100% | 100% | 98.0% | 0% |
| `dinov3_cpu` (FP32) | 100 / 100 / 100% | 100% | 98.0% | 0% |
| `radio` (GPU, FP16) | 100 / 100 / 100% | 100% | 96.7% | 0% |
| `radio_cpu` (FP32) | 100 / 100 / 100% | 100% | 96.7% | 0% |
| `ocr` | 98.7 / 96.7 / 35.3% | 61.3% | 77.3% | 2.7% |
| `orb_exhaustive` (n=12) | — / 100 / 100% | 100% | 91.7% | 0% |
| `sift_exhaustive` (n=12) | — / 100 / 100% | 100% | 100% | 0% |

**Reading this table:** on clean reference crops, every image-based identifier is perfect, so **this test does not separate them**. It only shows that each one works end to end, that FP16 on the GPU costs no accuracy, and that OCR depends on card size. The OCR @ 180 px figure swings between runs (48.6% in an earlier run, 35.3% now); treat it as "unusable" rather than as a precise number. Separating the image methods needs real footage and the corruption sweeps (blur, tilt, glare, occlusion) in `benchmark.yaml`.

### 7.3 Latency and cost

| Identifier | Median (p95) per card | Start-up | 5-card table | Index on disk | Fits a 33 ms frame? |
| --- | --- | --- | --- | --- | --- |
| `phash` | 1 ms (2 ms) | 0.03 s | 5/5, 6 ms | 41 KB | Yes, even with 5 cards |
| `dinov3` (GPU) | 12 ms (13 ms) | ~4 s | 5/5, ~62 ms | 5 MB (+86 MB model) | ~2 cards |
| `radio` (GPU) | 12 ms (13 ms) | ~1–6 s | 5/5, ~62 ms | 31 MB (+393 MB model) | ~2 cards |
| `orb` | 30 ms (70 ms) | 0.2 s | 5/5, 190 ms | 175 MB | 1 card at the median |
| `dinov3_cpu` | 40 ms (45 ms) | 5.5 s | 5/5, 186 ms | 5 MB (+86 MB model) | No |
| `sift` | 80–105 ms (170 ms) | 0.7 s | 5/5, 612 ms | 501 MB | No |
| `ocr` | 110 ms (255 ms) | 0.6 s | 5/5, 701 ms | none (+16 MB models) | No |
| `radio_cpu` | 378 ms (415 ms) | 6.0 s | 5/5, 1,922 ms | 31 MB (+393 MB model) | No |
| `orb_exhaustive` | ~8 s (15 s) | 0.1 s | — | 101 MB | No: offline baseline only |
| `sift_exhaustive` | ~14–20 s (20–39 s) | 0.5 s | — | 263 MB | No: offline baseline only |

Start-up is cold (first load in a fresh process). The GPU's ~4 s for DINOv3 includes CUDA initialization; RADIO measured ~1 s only because it loaded second, after CUDA was already up.

On the GPU, DINOv3 and RADIO are now the **fastest identifiers after pHash**, and they have the tightest p95 of the useful options. Their cost doesn't depend on image content, unlike SIFT/ORB, whose verification time varies with how many keypoints match.

### 7.4 Summary of trade-offs

| | Best at | Main risk | Use it for |
| --- | --- | --- | --- |
| `phash` | Speed, size | Crop misalignment, glare: confident-wrong at the threshold edge | First pass on well-cropped cards |
| `dinov3` | Learned robustness to blur, perspective and colour (by training); fast, steady latency on GPU | Unvalidated confidence threshold; 3.4× slower on CPU (`dinov3_cpu`) | Default live identifier on a GPU machine (CUDA or Apple Silicon) |
| `radio` | General-purpose features; same GPU speed as DINOv3 | Not card-tuned; 393 MB model; 6× DINOv3's index; 31× slower on CPU (`radio_cpu`) | Research comparison against the card-tuned DINOv3; GPU only in practice |
| `dinov3_cpu` / `radio_cpu` | Baseline the GPU speed-up is measured against | Same accuracy, 3.4× / 31× the time | GPU-vs-CPU latency comparison |
| `orb` | Speed with geometric verification, no GPU needed | Fewer, weaker keypoints in blur or low light | Default live identifier on a CPU-only machine |
| `sift` | Strongest keypoint matching | 3× ORB's time, 500 MB index | When ORB fails to verify |
| `ocr` | Independent of art | Card size ≥ ~250 px required; can't split reprints | Tie-breaker or cross-check on large cards |
| `*_exhaustive` | Ground truth for the shortlist | Seconds per card | Validating shortlist settings offline |

---

## 8. Live use (`03b_live_sandbox.py`)

```text
python scripts/03b_live_sandbox.py --mode detector   --detector classical
python scripts/03b_live_sandbox.py --mode identifier --identifier dinov3
python scripts/03b_live_sandbox.py --mode identifier --identifier dinov3_cpu   # same, forced onto the CPU
python scripts/03b_live_sandbox.py --mode full       --detector classical --identifier orb
python scripts/03b_live_sandbox.py --mode identifier --identifier all          # every identifier side by side (§8.1)
python scripts/03b_live_sandbox.py --mode full       --identifier all
python scripts/03b_live_sandbox.py --mode full       --image tests/images
```

**Modes:**

- `detector` outlines each card and shows a strip of its rectified crops.
- `identifier` identifies whatever is inside the yellow on-screen guide. A second window shows the crop (with the OCR title box for `ocr`) and a panel with the latest pass time, the OCR text, and the top-k names, ids and scores. Top-1 is green when confident and orange otherwise.
- `full` labels each detected card with its Top-1 name and score, and shows detector and last-pass timing.

**How it runs:**

- A `FrameGrabber` thread keeps only the newest camera frame, so lag doesn't build up.
- The camera uses MJPG at 30 fps. On Windows/DirectShow, MJPG must be requested *after* the resolution, or the camera falls back to YUY2 at ~2 fps.
- Identification runs in a separate process (`BackgroundIdentifier`); OCR is limited to half the cores. A new pass starts at most every 0.2 s, and only after the last one finishes. `dinov3` / `radio` use the GPU from that process too: it imports `src` first, so it gets the same device choice and MPS fallback.
- In `full` mode, labels follow the nearest card within 150 px between passes.

| Identifier | One pass over 5 cards | Label refresh with 5 cards |
| --- | --- | --- |
| `phash` | ~6 ms | every 0.2 s (the interval cap) |
| `dinov3` / `radio` (GPU) | ~60 ms | every 0.2 s (the interval cap), plus a few seconds at start-up |
| `dinov3_cpu` | ~190 ms | ~every 0.2–0.25 s (plus ~5 s at start-up) |
| `orb` | ~190 ms | ~every 0.2–0.3 s |
| `sift` | ~600 ms | ~every 0.6 s |
| `ocr` | ~700 ms | ~every 0.7 s |
| `radio_cpu` | ~1.9 s | ~every 2 s |
| `*_exhaustive` | 40 s – 2 min | not usable live |

**Card size matters most.** Keep each card at least ~300 px tall in a 1080p frame (about a quarter of the frame height). Below ~220 px, OCR loses the version line and pHash becomes sensitive to the detector's crop edges.

### 8.1 Comparing identifiers live (`--identifier all`)

`--identifier all` loads every identifier except the `*_exhaustive` baselines, whose passes take 40 s to 2 min: `ocr`, `phash`, `sift`, `orb`, `dinov3`, `radio`, `dinov3_cpu` and `radio_cpu`. It runs them all on the same crops, so you can see what each one reads and how long it takes on real camera footage.

**What it shows:**

- `identifier` mode: next to the crop, a table with one row per identifier: its latest pass time (ms) and its Top-1 name and score, green when confident and orange with "?" when not. Below the table are an **agreement** line (the most common Top-1 and how many identifiers voted for it, green when it is a majority) and the raw OCR text. The crop shows the OCR title box, because `ocr` is in the set.
- `full` mode: the camera view numbers each detected card. A second window has one row per identifier, a `ms/pass` column (one pass over every card), one column per card number, and an agreement row per card.
- With `--image`, each identifier runs in turn on every image, and its result and time are also printed to the console.

**How it runs:**

- All identifiers share the one background process and **take turns**: each pass runs one identifier over the newest crop(s). No two identifiers run at once, so each one's time is measured without the others competing for the CPU or GPU, and the numbers are comparable to §7.3. The time is measured inside the worker around the `identify()` calls only, so it leaves out the cost of moving crops between processes.
- The pass-start cap is divided by the number of identifiers (0.2 s ÷ 8 = 25 ms), so in practice the next pass starts as soon as the previous one finishes. Each identifier's labels refresh **once per full rotation**: about the sum of all eight pass times. That is ~0.7 s with one card and ~3.7 s with five, because `radio_cpu` alone takes ~1.9 s for five cards.
- Each identifier's **first** reading includes its warm-up: in one run, `dinov3` read 252 ms the first time and 19 ms after that, and `ocr` read 394 ms, then 74 ms. Wait one rotation before you read the times.
- If an identifier fails to load (for example, its index is missing) or fails during a pass, it is dropped from the rotation and its row reads "unavailable (see console)". The others keep running. With a single `--identifier`, a failure still exits, as before.
- Start-up loads all eight models and indices (several seconds; ~0.7 GB of index files plus ~0.5 GB of models, and the `_cpu` variants reuse the same files). Rows read "waiting for first pass" until each identifier has run once.

Use it to spot which identifiers disagree on real footage, and to see the GPU and CPU timings side by side. It is not a benchmark: there is no ground truth, and the times are single passes rather than medians. Scored comparisons belong in `04_run_benchmark.py` (§9).

---

## 9. Not done yet

- `yolo_obb` detector and its weights.
- `04_run_benchmark.py`, `src/evaluation/*`, `src/utils/{corruptions,timer}.py` and `05_generate_plots.py`. These are what will actually separate the image identifiers: real captures, corruption sweeps, per-stage latency logs and plots. `utils/device.py` already provides `sync_device` (accurate GPU timing), `clear_memory` (between models) and `get_hardware_info` (for log headers) for them to use.
- Validation of each confidence threshold against negatives (non-cards, unknown cards) and corrupted crops.
- Batching every card in a frame into one `dinov3` / `radio` forward pass.
- Running the test suite and the GPU timings on the Apple Silicon MacBook (MPS). The MPS path is covered by tests with faked backends, but not yet on real hardware.
- `03a_capture_video.py` and `test_homography.py` still need reworking; `test_corruptions.py` is empty.
