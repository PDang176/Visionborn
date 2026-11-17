<!-- markdownlint-configure-file { "MD024": { "siblings_only": true } } -->

# Visionborn pipeline breakdown

How each stage of the card-recognition pipeline works, what it needs, and how fast and accurate it is on this machine.

**Measured on:** AMD Ryzen (Zen 3), 12 threads, CPU only. torch is the CPU build; the RTX 3060 Ti is unused. Python 3.14, OpenCV 5.0.
**Measured with:** reference scans shrunk to a given card height, then rectified back to 360×503 (simulating a card that many pixels tall in a 1080p frame), plus a synthetic 1080p table of 5 cards run through the detector. These are clean images: no glare, blur, sleeves or perspective tilt. Real webcam footage will score lower; that is what `04_run_benchmark.py` and the corruption sweeps are for.

---

## 1. Overview

```text
camera frame (1920x1080)
  -> Stage 1: detector        finds each card, warps it upright to 360x503     (src/detection/)
  -> Stage 2: identifier      rectified crop -> ranked catalog card ids          (src/identification/)
  -> CardDatabase             id -> simple_name, image_path                      (src/utils/db.py)
```

Every detector returns `DetectedCard`s (`src/detection/base.py`) and every identifier returns an `IdentificationResult` (`src/identification/base.py`), so any detector can be paired with any identifier.

| Stage | Option | Status | Time |
| --- | --- | --- | --- |
| Detector | `classical` | Done | ~8 ms per frame |
| Detector | `yolo_obb` | Not written | — |
| Identifier | `ocr` | Done | ~110 ms per card |
| Identifier | `phash` | Done | ~1 ms per card |
| Identifier | `sift` | Done | ~90 ms per card |
| Identifier | `orb` | Done | ~30 ms per card |
| Identifier | `dinov3`, `radio` | Not written | — |

At 30 fps a frame has a **33 ms budget**. Only the detector and pHash fit inside it, which is why `03b_live_sandbox.py` identifies in a background process and reuses the latest labels between passes.

---

## 2. Setup scripts

### `01_ingest_catalog.py`: catalog → database + images

1. Reads `data/allCards.json` (path from `paths.yaml`).
2. Keeps each card's `id`, `simpleName` and full-size image URL.
3. Downloads the images (8 at a time, skipping ones already on disk) to `data/images/<set>/<number>_<sha1>.jpg`. The filename is the server's own, and the hash is the SHA-1 of the image.
4. Writes `data/lorcana_cards.db` with one table: `cards(id, simple_name, image_path)`.

Result: 3,365 cards (one card's image returns 404 Not Found on the server), 2,652 distinct names, 948 MB of images. A full run with images already present takes a few seconds; a first download takes several minutes.

### `02_build_indices.py`: reference images → lookup indices

Every reference scan is resized to 360×503 first, so each index describes exactly what the detector hands identifiers. Settings come from `benchmark.yaml`; files go in `database.indices_dir` (`data/indices/`).

| `--index` | Files | Size | Build time |
| --- | --- | --- | --- |
| `phash` | `phash_table.npz` | 41 KB | ~10 s |
| `sift` | `sift.pkl` + `sift.faiss` + `sift.ids.npy` | 263 + 231 + 7 MB | ~1.5 min |
| `orb` | `orb.pkl` + `orb.faiss` + `orb.ids.npy` | 101 + 67 + 7 MB | ~1 min |
| `dinov3`, `radio` | `<model>.faiss` + `<model>.ids.npy` | — | Skipped until `foundation.py` exists |

Each index records the settings it was built with. Identifiers refuse a mismatched index and say which command rebuilds it.

---

## 3. Stage 1: detectors

### `classical`: contour detector (`src/detection/classical.py`)

#### How it works

1. Shrinks the frame to 960 px wide for the search. Cards are still cut from the full-resolution frame.
2. CLAHE (local contrast equalization) on the LAB lightness channel, to even out table lighting.
3. Gaussian blur → grayscale → Canny edges, plus a dilated-then-eroded copy that bridges small gaps in outlines.
4. Contours from both edge maps, each fitted with a minimum-area rotated rectangle and filtered by:
   - area: at least 1% of the frame, at most 90%;
   - aspect ratio: within 0.15 of 63 mm ÷ 88 mm ≈ 0.716;
   - rectangularity: at least 0.9 (convex hull area ÷ rectangle area).
5. A card produces several nested outlines; the largest is kept and anything centred inside it is dropped.
6. Corners are ordered TL, TR, BR, BL. A sideways card (exerted, or a location) has its corners rotated so the warp turns it upright. Then a perspective warp to 360×503.

**Output:** `DetectedCard(rectified_crop, quad_points, confidence=1.0, metadata={bbox, area_ratio, rectangularity})`, largest card first.

**Time:** ~8 ms per 1080p frame with the 960 px search (~24 ms without it). Time grows only slightly with the number of cards.

**Config:** `benchmark.yaml → detectors.classical` (CLAHE clip limit, Canny thresholds, minimum area, aspect tolerance) and `camera.yaml → rectification` (output size).

#### Known limits

- Needs a plain, contrasting background. Cards touching each other or on busy wood grain can merge or be missed.
- On small cards (~180 px tall), the fitted outline can include a few pixels of table. That shifts pHash noticeably (see §4.2).
- `confidence` is always 1.0; a contour detector has no score.

### `yolo_obb`: learned oriented-box detector (`src/detection/yolo_obb.py`, not written)

Planned: an Ultralytics YOLO oriented-bounding-box model (`models/yolo_obb_best.pt`), producing the same `DetectedCard` output. It needs trained weights and a CUDA build of torch to be fast.

---

## 4. Stage 2: identifiers

Results on 150 reference cards (locations excluded), at three simulated card heights in a 1080p frame. "Confident & wrong" means the identifier said it was sure and was wrong, which is the worst failure for live use.

| Identifier | Top-1 @ 503 / 300 / 180 px | Top-5 @ 180 px | Confident & wrong @ 180 px | Median (p95) per card | Start-up | 5-card table via detector |
| --- | --- | --- | --- | --- | --- | --- |
| `ocr` | 99.3% / 98.0% / 48.6% | 73.0% | 3.4% | 110 ms (250 ms) | <1 s | 5/5, 517 ms |
| `phash` | 100% / 100% / 100% | 100% | 0% | 1 ms (1 ms) | <0.1 s | 5/5, 5 ms |
| `sift` | 100% / 100% / 100% | 100% | 0% | 90 ms (200 ms) | 0.7 s | 5/5, 717 ms |
| `orb` | 100% / 100% / 100% | 100% | 0% | 30 ms (75 ms) | 0.3 s | 5/5, 278 ms |

"Top-1" compares **names**. Reprints share a name and often identical art, so no identifier can reliably tell printings apart (pHash picked the exact printing ~96% of the time).

### 4.1 `ocr`: read the name (`src/identification/ocr.py`)

#### How it works

1. Crops the name banner: `camera.yaml → ocr_regions.title_box` (`location_title_box` for locations).
2. Upscales 3× and adds a 15 px border, because small text near an edge is often missed otherwise.
3. RapidOCR (local ONNX models in `models/`) runs text detection, angle classification and recognition. The text detector's input is capped at 960 px, which reads names 5× faster.
4. Cleans the text into the catalog's `simple_name` format: drops the cost/strength digits, lowercases, strips accents, keeps `a-z 0-9 ' & * -`. For example, `ARIEL 3 4 On Human Legs` → `ariel on human legs`.
5. Ranks catalog names by Levenshtein edit distance (characters changed). If only the start of a name was read (the version subtitle was lost), it is also compared with that many leading words, at a cost of +1 edit. That matches `tanana` to `tanana wise woman` instead of `tangle`.
6. **Confident** when the best match is within `max_edit_distance` (5) edits and no other card ties it.

**Time:** ~107 ms of the ~110 ms is RapidOCR; matching is ~2 ms.

**Strengths:** no index to build, robust to art, glare on the art, and crop edges. It reads only the banner.

#### Weaknesses

- Fails when the card is small: below ~250 px tall in the frame, the version subtitle becomes unreadable. A bare name ties all versions of that character (24 Donald Ducks), shown as "?".
- A few special full-art frames (some `challenge2`, `cc1`) print the name below the title box.
- Can't tell reprints apart (same name).

### 4.2 `phash`: whole-card perceptual hash (`src/identification/phash.py`)

#### How it works

1. Resizes the crop to 360×503 and converts to grayscale.
2. Perceptual hash: shrink, take a DCT (a frequency transform), and keep the sign of the low-frequency coefficients against their median. That gives an 8×8 = 64-bit fingerprint (`hash_size: 8`).
3. Hamming distance (bits that differ) to all 3,365 reference hashes in one vectorized NumPy operation.
4. Ranked by distance; score = 1 − distance ÷ 64.
5. **Confident** when the best distance ≤ `max_hamming_distance` (14).

**Time:** ~1 ms per card. The index is 41 KB and loads instantly.

**Strengths:** by far the fastest, and independent of text size.

#### Weaknesses

- **Sensitive to crop alignment.** It hashes the whole card, so a few pixels of table in the crop change the hash. A 180 px card cut 7 px too wide by the detector moved 12 bits and matched the wrong card. In a 4-card live simulation, it once matched a wrong card at exactly the 14-bit limit, labelled confident.
- Will also be sensitive to glare, sleeves and lighting changes that alter the overall image.
- Reprints with the same art have identical hashes.

### 4.3 `sift` and `orb`: local keypoints + geometric verification (`src/identification/features.py`)

One class, `FeatureIdentifier(algorithm="sift" | "orb")`, sharing the `benchmark.yaml → identifiers.features` block (as DINOv3 and RADIO will share `foundation`).

#### How it works

1. Resizes the crop to 360×503, converts to grayscale, and detects up to `max_keypoints` (500) keypoints:
   - SIFT: 128-number float descriptors, compared by L2 distance;
   - ORB: 256-bit binary descriptors, compared by Hamming distance.
2. **Shortlist.** Each query descriptor looks up its nearest neighbour among all ~1.68 M reference descriptors in a prebuilt FAISS index (`sift.faiss` / `orb.faiss`). Each neighbour votes for its card, and the `shortlist_size` (10) most-voted cards go on.
   - The index is an IVF index: descriptors are grouped into `index_nlist` (4096) clusters, and only the `index_nprobe` (2) nearest clusters are searched.
   - SIFT vectors are stored as 8-bit (lossless, since SIFT values are 0–255): 231 MB instead of ~860 MB.
3. **Verification**, per shortlisted card: k=2 brute-force matching, Lowe's ratio test (`lowe_ratio` 0.75), and with at least 10 survivors, a RANSAC homography (`ransac_reproj_thresh` 5 px). The score is the inlier count.
4. Only cards with at least `min_inliers` (8) inliers are returned, ranked by inliers. Score = min(1, inliers ÷ 50). **Confident** when any card verifies.

#### Where the time goes

| | Detect + describe | Global search | Verify 10 cards | Total |
| --- | --- | --- | --- | --- |
| SIFT | ~22 ms | ~20 ms | ~57 ms | ~90 ms |
| ORB | ~5 ms | ~4 ms | ~23 ms | ~30 ms |

**Why two stages:** matching each of the 3,365 cards in turn would take ~2.5 s per query with brute force, or ~26 s with a FLANN index built per card (as the original template did). The approximate shortlist costs no accuracy: it contained the true card for 50 of 50 test queries at every setting tried, and RANSAC sorts out the final order.

**Strengths:** most robust of the three to small cards, partial occlusion and perspective, since RANSAC checks that the matches fit a single geometric transform. 0% confident-and-wrong in every test.

#### Weaknesses

- Slower than pHash; SIFT is about 3× slower than ORB.
- Larger indices (~500 MB for SIFT).
- Art-dependent: reprints with the same art verify equally well, so they tie.

### 4.4 `dinov3` and `radio`: foundation-model embeddings (`src/identification/foundation.py`, not written)

Planned: embed the crop with a pretrained vision transformer (DINOv3 ViT-S/16, 384-d, in `models/dinov3`; or NVIDIA RADIO in `models/radio`), L2-normalize it, and search `dinov3.faiss` / `radio.faiss` (inner product = cosine similarity). `02_build_indices.py` already supports these indices once `FoundationIdentifier.extract_embedding(crop)` exists.

Expect tens of milliseconds per card on a GPU and noticeably more on this CPU-only torch build. RADIO loads its own model code (`trust_remote_code`).

---

## 5. Full pipeline and live use (`03b_live_sandbox.py`)

**Per frame:** detector (~8 ms) + display. The camera runs at 30 fps with MJPG. On Windows/DirectShow, MJPG must be requested *after* the resolution; otherwise the camera falls back to uncompressed YUY2 at ~2 fps.

**Identification** runs in a separate background process limited to half the CPU cores. Passes start at most every `IDENTIFY_INTERVAL` (0.2 s), and labels are carried over to the nearest card between passes.

| Identifier | One pass over 5 cards | Label refresh with 5 cards on the table |
| --- | --- | --- |
| `phash` | ~5 ms | every 0.2 s |
| `orb` | ~150–280 ms | ~every 0.3 s |
| `ocr` | ~500 ms | ~every 0.5 s |
| `sift` | ~450–700 ms | ~every 0.7 s |

**Card size matters most.** For reliable results, each card should be at least ~300 px tall in the 1080p frame, about a quarter of the frame height. Below ~220 px, OCR loses the version line, and pHash becomes sensitive to the detector's crop edges.

---

## 6. Where things live

| What | Where |
| --- | --- |
| Paths (database, images, indices, models) | `configs/paths.yaml` |
| Detector/identifier settings | `configs/benchmark.yaml` |
| Camera profiles, rectified size, OCR crop boxes | `configs/camera.yaml` |
| Output contracts | `src/detection/base.py`, `src/identification/base.py` |
| Catalog access (in memory, read-only) | `src/utils/db.py` |
| Tests | `tests/test_db.py`, `tests/test_ocr_crops.py` (`results/test_ocr_crops/name_crops.png` shows every set's name crop) |
