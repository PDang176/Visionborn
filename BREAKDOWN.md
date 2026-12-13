<!-- markdownlint-configure-file { "MD024": { "siblings_only": true }, "MD033": { "allowed_elements": ["a"] } } -->

# Visionborn pipeline breakdown

This document covers how each card-recognition pipeline runs, which files it creates and uses, how its output is scored, and how the pipelines compare on speed and accuracy on this machine.

**Measured on:** AMD Ryzen (Zen 3), 12 threads, NVIDIA RTX 3060 Ti (8 GB). Python 3.14, OpenCV 5.0, FAISS 1.16, torch `2.15.0+cu132` (CUDA 13.2). §2–§7.4 were measured by hand on 2026-11-17; the model sizes (§2.6) on 2026-12-08; the test counts (§2.7) on 2026-12-12; the full benchmark run (§7.5–7.6) on 2026-12-12/13 and the cold-startup run (§7.7) on 2026-12-13. Where a later section quotes a newer figure, the full run's is the one to trust.

- `dinov3` and `radio` run on the **GPU** (CUDA, FP16). `dinov3_cpu` and `radio_cpu` are the same identifiers forced onto the CPU (FP32), for a side-by-side comparison (§6.4). All four were measured back to back in one session with nothing else running.
- Everything else (`classical`, `phash`, `sift`, `orb`, `ocr`, FAISS search) is **CPU-only by design**: OpenCV is not a CUDA build, FAISS is `faiss-cpu`, and RapidOCR uses CPU onnxruntime. Only the PyTorch models can use a GPU.

**Measured with:** 150 reference cards (every ~22nd non-location card). Each card was shrunk to a given height and then rectified back to 360×503, which simulates a card that many pixels tall in a 1080p frame. A synthetic 1080p table of 5 cards was also run through the detector. These images are clean: no glare, blur, sleeves or perspective tilt. Real webcam footage will score lower; measuring that is the job of `04a_run_benchmark.py` and its corruption sweeps (§7.5). Its latest full run (2026-12-12) is in §7.6, compared with the earlier smoke run; cold startup and RAM (`04b_measure_startup.py`) are in §7.7.

## Contents

- [1. Overview](#sec-1)
- [2. Files: what exists and what it does](#sec-2)
  - [2.1 Scripts (`scripts/`), run in order](#sec-2-1)
  - [2.2 Library code (`src/`)](#sec-2-2)
  - [2.3 Configs (`configs/`)](#sec-2-3)
  - [2.4 Catalog data (not in git)](#sec-2-4)
  - [2.5 Models (`models/`)](#sec-2-5)
  - [2.6 Model sizes](#sec-2-6)
  - [2.7 Tests (`tests/`)](#sec-2-7)
- [3. Lookup indices (`data/indices/`)](#sec-3)
  - [3.1 What an index is and why each identifier needs one](#sec-3-1)
  - [3.2 `phash_table.npz`: perceptual-hash table](#sec-3-2)
  - [3.3 `sift.pkl` / `orb.pkl`: per-card keypoints and descriptors](#sec-3-3)
  - [3.4 `sift.faiss` / `orb.faiss` + `.ids.npy`: global descriptor index (shortlist)](#sec-3-4)
  - [3.5 `dinov3.faiss` / `radio.faiss` + `.ids.npy` + `.meta.json`: embedding indices](#sec-3-5)
  - [3.6 Alignment and staleness checks](#sec-3-6)
- [4. Setup pipeline](#sec-4)
  - [`01_ingest_catalog.py`: catalog → database + images](#sec-4-01-ingest-catalog)
  - [`02a_build_indices.py`: reference images → lookup indices](#sec-4-02a-build-indices)
  - [`02b_generate_detector_scenes.py` / `02c_train_yolo_obb.py`: scans → detector](#sec-4-02b-generate-detector-scenes)
  - [`03c_generate_corrupted_cards.py`: scans → corrupted crops](#sec-4-03c-generate-corrupted-cards)
- [5. Stage 1: detectors](#sec-5)
  - [`classical`: contour detector (`src/detection/classical.py`)](#sec-5-classical)
  - [`yolo_obb`: learned oriented-box detector (`src/detection/yolo_obb.py`)](#sec-5-yolo-obb)
- [6. Stage 2: identifiers, and how each is scored](#sec-6)
  - [6.1 `ocr`: read the name (`src/identification/ocr.py`)](#sec-6-1)
  - [6.2 `phash`: whole-card perceptual hash (`src/identification/phash.py`)](#sec-6-2)
  - [6.3 `sift` / `orb`: local keypoints + geometric verification (`src/identification/features.py`)](#sec-6-3)
  - [6.4 `dinov3` / `radio`: foundation-model embeddings (`src/identification/foundation.py`)](#sec-6-4)
- [7. Comparison](#sec-7)
  - [7.1 How the comparison is scored](#sec-7-1)
  - [7.2 Accuracy](#sec-7-2)
  - [7.3 Latency and cost](#sec-7-3)
  - [7.4 Summary of trade-offs](#sec-7-4)
  - [7.5 Benchmark (`04a_run_benchmark.py` on `src/evaluation/`)](#sec-7-5)
  - [7.6 Results: full run vs. smoke run](#sec-7-6)
  - [7.7 Cold startup and RAM (`04b_measure_startup.py`)](#sec-7-7)
- [8. Live use (`03b_live_sandbox.py`)](#sec-8)
  - [8.1 Comparing identifiers live (the default)](#sec-8-1)
- [9. Not done yet](#sec-9)

---

<a id="sec-1"></a>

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
| Detector | `classical` | Done | ~8 ms per frame (14 ms on the 1,024-px benchmark scenes) |
| Detector | `yolo_obb` (GPU) | Done | ~55 ms per frame (full benchmark run, not tuned) |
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

<a id="sec-2"></a>

## 2. Files: what exists and what it does

<a id="sec-2-1"></a>

### 2.1 Scripts (`scripts/`), run in order

| File | What it does | Creates |
| --- | --- | --- |
| `01_ingest_catalog.py` | Reads the card catalog JSON, downloads every card image and writes the SQLite catalog | `data/lorcana_cards.db`, `data/images/<set>/*.jpg` |
| `02a_build_indices.py` | Turns every reference image into the lookup index each identifier searches (`--index phash/sift/orb/dinov3/radio/all`). Prints which device each model embeds on and frees GPU memory between DINOv3 and RADIO | everything in `data/indices/` (§3) |
| `02b_generate_detector_scenes.py` | Synthetic tabletop scenes with exact oriented-box labels: reference scans on photo or synthetic tables, game-like layouts, sleeves, glare, hands / dice over cards, camera tilt and the corruptions in `corruption.yaml` (§5) | `data/generated_images/yolo_obb_dataset/` (train / val / test, `*_scenes.jsonl`) |
| `02c_train_yolo_obb.py` | Fine-tunes YOLO26n-OBB on those scenes (`train.yaml`) and copies the best weights to `models/best.pt` | `models/best.pt`, `results/detector_runs/` |
| `03a_capture_video.py` | Records evaluation footage with ground truth. **Empty**, to be rewritten | planned: `data/eval_captures/` |
| `03b_live_sandbox.py` | Live (webcam) or still-image debugger: `--mode detector / identifier / full`. Defaults to the `yolo_obb` detector and every live-usable identifier side by side (§8.1); `--detector` / `--identifier` pick one | nothing (on-screen only) |
| `03c_generate_corrupted_cards.py` | Corrupted single-card crops (sleeve, misplaced corners, blur, glare, covering…) for scoring identifiers without a detector | `data/generated_images/corrupted_cards/` (`<index>.jpg`, `labels.csv`) |
| `04a_run_benchmark.py` | Benchmarks every identifier on the 03c crops (plain and at every corruption sweep level) and every detector + identifier pair on the 02b test scenes. Compares startup, detect, identify and end-to-end latency, accuracy and GPU memory. Saves each run as it finishes; `--resume` carries on after an interruption (§7.5) | `results/raw_logs/<run>/`, `results/summary_tables/<run>/` |
| `04b_measure_startup.py` | Cold startup and RAM of every model, each loaded in its own fresh Python process with nothing paid ahead, repeated in shuffled order. Times interpreter, imports, GPU setup, catalog, model load and first call; records RAM (`psutil`) and GPU memory. Compares each GPU model with its `*_cpu` twin, including how many cards until the GPU pays off (§7.7) | `results/raw_logs/<run>/startup/`, `results/summary_tables/<run>/startup_cold*.csv` |
| `05_generate_plots.py` | 14 charts from a benchmark run (`04a`) and the newest `04b` run: accuracy (Top-1 and Top-5), latency, sweeps, corruption effects, shortlist, pipelines, start-up and memory (§7.5) | `results/figures/<run>/` |

<a id="sec-2-2"></a>

### 2.2 Library code (`src/`)

| File | What it does |
| --- | --- |
| `__init__.py` | Sets `PYTORCH_ENABLE_MPS_FALLBACK=1` before anything imports torch (§6.4), and calls `_openmp.ensure_single_libomp()` |
| `_openmp.py` | macOS only: links faiss-cpu's bundled `libomp.dylib` to torch's, so both load in one process without the "OMP: Error #15" abort. Windows and Linux are untouched |
| `detection/base.py` | `BaseDetector` interface and the `DetectedCard(rectified_crop, quad_points, confidence, metadata, visible_mask)` output; `order_corners` and `warp_card`, the corner ordering and perspective warp both detectors share |
| `detection/classical.py` | `ClassicalDetector`: CLAHE + Canny + contour filtering + perspective warp (§5) |
| `detection/yolo_obb.py` | `YOLOOBBDetector`: YOLO26 OBB on `models/best.pt`, then `warp_card` and occlusion masking (§5) |
| `detection/occlusion.py` | `mask_overlapping_cards`: works out which of two overlapping cards is on top and blacks the top card out of the lower card's crop (sets `visible_mask`). Both detectors call it when `benchmark.yaml detectors.mask_overlaps` is on |
| `identification/base.py` | `BaseIdentifier` interface and the `IdentificationResult(predicted_ids, scores, metadata)` output; `top1_id` and `top1_score` helpers |
| `identification/ocr.py` | `OCRIdentifier`: reads the name banner with RapidOCR and fuzzy-matches it against card names |
| `identification/phash.py` | `PHashIdentifier`: 64-bit perceptual hash plus Hamming-distance search |
| `identification/features.py` | `FeatureIdentifier(algorithm="sift"/"orb", search="shortlist"/"exhaustive")`: keypoints, FAISS shortlist, RANSAC verification. Also holds `create_detector` and `build_global_index`, which `02a_build_indices.py` reuses so queries and the index always match |
| `identification/foundation.py` | `FoundationIdentifier(model_name="dinov3"/"radio", device=None/"cpu"/…)`: ViT embedding plus exact cosine search. Gets its device and FP16 setting from `utils/device.py`; `device=` overrides `benchmark.yaml` (the sandbox's `*_cpu` identifiers pass `"cpu"`). Also holds `build_embedding_index` and `meta_path`, which `02a_build_indices.py` reuses |
| `utils/config.py` | Loads the three YAML configs; `ProjectConfig.path()` / `resolve_path()` resolve paths against the repo root |
| `utils/db.py` | `CardDatabase`: loads the whole SQLite catalog into memory, read-only. Provides `get_by_id`, `get_by_name`, `all_records`, `resolve_image_path` |
| `utils/device.py` | Where every PyTorch module runs (§6.4): `get_device` (CUDA → Apple MPS → CPU), `supports_fp16` / `autocast` (FP16 on CUDA only), `sync_device` (wait for the GPU before reading a timer), `clear_memory` (free GPU cache between models), `get_hardware_info` (host and GPU specs for logs, including CPU cores and total RAM via `psutil`), `mps_fallback_enabled` |
| `utils/corruptions.py` | `Corruptor`: every camera / table corruption as its own seeded method, `random_degrade` for the synthetic datasets (`corruption.yaml`) and `apply_sweep` for the benchmark's sweep levels (`benchmark.yaml corruption_sweeps`) |
| `utils/timer.py` | `StageTimer`: named-stage latency samples, syncing the given GPUs before and after each stage; `latency_stats` (median, p95, fps) |
| `evaluation/metrics.py` | Top-k by id and by name, `confident`-flag calibration, Top-1 per 03c corruption (raw and adjusted for the crop's other corruptions), polygon IoU and detection matching, detector precision / recall, peak GPU memory (§7.5) |
| `evaluation/harness.py` | Loads the 03c crops and 02b scenes, applies sweeps (lazily, on load), runs identifiers or detector + identifier pairs with warm-up and timing, measures each model's startup (`load_ms`, `first_call_ms`), and logs raw rows to `results/raw_logs/` (§7.5). Also holds `build_detector` / `build_identifier`, shared with `03b`, and `build_timed` |

The `utils/` and `evaluation/` modules are libraries only. Running one directly (`python src/utils/timer.py` or `python -m src.utils.timer`) exits at once with an error that says to import it instead. `test_evaluation.py` checks this.

<a id="sec-2-3"></a>

### 2.3 Configs (`configs/`)

| File | Holds |
| --- | --- |
| `paths.yaml` | Database, image, index and model paths, plus the index file names |
| `benchmark.yaml` | Runtime device (`auto`) / FP16, detector settings and every identifier's thresholds (§6), plus corruption sweep levels |
| `camera.yaml` | Rectified size (360×503, aspect 0.7159), OCR crop boxes and camera profiles (`usb_webcam_1080p`, `iphone_16`) |
| `corruption.yaml` | Corruptions and their strengths shared by `02b` scenes and `03c` crops: covering, sleeves, glare, shadow, lighting, camera damage |
| `generate.yaml` | Synthetic dataset sizes, seeds and scene composition for `02b` and `03c` |
| `train.yaml` | `02c` training: epochs, patience, batch, workers, augmentation |

<a id="sec-2-4"></a>

### 2.4 Catalog data (not in git)

| File | Made by | Size | Used by |
| --- | --- | --- | --- |
| `data/allCards.json` | downloaded by hand (tracked in git) | 9 MB | `01` (input) and tests (card types) |
| `data/lorcana_cards.db` | `01` | 0.5 MB | everything: `cards(id, simple_name, image_path)` |
| `data/images/<set>/<number>_<sha1>.jpg` | `01` | 948 MB | `02a`, `02b`, `03c`, tests |
| `data/generated_images/yolo_obb_dataset/` | `02b` | 7,000 / 1,500 / 1,500 scenes | `02c` (train, val), `test_yolo_detector.py` and the harness (test) |
| `data/generated_images/corrupted_cards/` | `03c` | 2,000 crops | the harness (identifier-only runs) |

The lookup indices built from these are in §3.

<a id="sec-2-5"></a>

### 2.5 Models (`models/`)

| Path | What | Used by |
| --- | --- | --- |
| `det.onnx`, `cls.onnx`, `rec.onnx` | RapidOCR text detection, angle classification and recognition (16 MB total) | `ocr` |
| `dinov3/` | DINOv3 ViT-S/16 (86 MB), fine-tuned for MTG/Pokémon card retrieval with augmentations (blur, perspective, color). 224×224 input, 384-d CLS embedding | `dinov3` |
| `radio/` | NVIDIA RADIOv2.5-B (393 MB) plus its own model code (`hf_model.py` etc.). General-purpose, not card-tuned | `radio` |
| `best.pt` | Lorcana YOLO26n OBB weights from `scripts/02c_train_yolo_obb.py` (30 epochs on 7,000 scenes; tracked in git) | `yolo_obb` |

`best_continue.pt`, `best_mac.pt` and `best_windows.pt` are other checkpoints of the same YOLO26n-OBB model (5.7 MB each). Nothing loads them by default.

<a id="sec-2-6"></a>

### 2.6 Model sizes

**How these were measured** (2026-12-08, this machine, CUDA GPU): parameter counts and storage precision come straight from the weight files. Memory was measured with each model built in its own fresh process, after torch, faiss and transformers were imported and the CUDA context was created, so those shared costs are left out.

- **RAM** is the process's resident memory after building the model and running one inference, minus the memory before.
- **GPU resident** is what PyTorch holds once the model is loaded.
- **GPU peak** is the most it allocated during one inference at batch size 1.
- Units: file sizes are MB; memory is MiB, as the OS and PyTorch report it.

**Learned models:**

| Model | Used by | Architecture | Parameters | Stored as | Weights file | Input | Output | GPU resident / peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| YOLO26n-OBB (`best.pt`) | `yolo_obb` | Ultralytics nano oriented-box detector | **2.65 M** | FP32 | 5.7 MB | whole frame, letterboxed to 640 | oriented boxes + confidence | 4.7 / 41 MiB |
| DINOv3 ViT-S/16 (`dinov3/`) | `dinov3`, `dinov3_cpu` | ViT-Small: 12 layers, 384 wide, 6 heads, patch 16; card-tuned | **21.6 M** | FP32 | 86 MB | 224×224 crop | 384-d CLS embedding | 83 / 94 MiB |
| RADIOv2.5-B (`radio/`) | `radio`, `radio_cpu` | ViT-Base, patch 16, distilled from several teacher models; general-purpose | **98.2 M** | FP32 | 393 MB | 320×448 crop | 2304-d summary embedding | 375 / 396 MiB |
| RapidOCR text detector (`det.onnx`) | `ocr` | ONNX, onnxruntime on the CPU | not counted* | | 4.8 MB | title-banner crop | text boxes | CPU only |
| RapidOCR angle classifier (`cls.onnx`) | `ocr` | ONNX | not counted* | | 0.6 MB | each text box | 0° / 180° | CPU only |
| RapidOCR recognizer (`rec.onnx`) | `ocr` | ONNX | not counted* | | 10.9 MB | each text box | characters | CPU only |

\*Counting ONNX parameters needs the `onnx` package, which isn't installed.

Weights are stored and kept in FP32. On CUDA the forward pass runs under FP16 autocast (§6.4), so activations are FP16 but the weights in GPU memory are not halved: GPU resident ≈ file size. RADIO has 4.5× DINOv3's parameters and 3× its input pixels, yet runs at about the same speed on the GPU (~12–13 ms, §7.3). At batch size 1, both are limited by per-call overhead, not arithmetic. On the CPU the gap shows: ~37 ms for DINOv3 against ~300 ms for RADIO.

**Everything each identifier and detector loads:**

| Name | Loads | On disk | RAM added | GPU resident / peak |
| --- | --- | --- | --- | --- |
| `classical` | nothing (OpenCV only) | 0 | 19 MiB | – |
| `yolo_obb` | `best.pt` | 5.7 MB | 1,019 MiB† | 4.7 / 41 MiB |
| `phash` | `phash_table.npz` | 0.04 MB | 5 MiB | – |
| `ocr` | 3 ONNX models + card names from SQLite | 16 MB | 91 MiB | – |
| `orb` | `orb.pkl` + `orb.faiss` + `orb.ids.npy` | 175 MB | 287 MiB | – |
| `sift` | `sift.pkl` + `sift.faiss` + `sift.ids.npy` | 501 MB | 1,132 MiB | – |
| `dinov3` | weights + `dinov3.faiss` (3,365 × 384) | 92 MB | 442 MiB† | 83 / 94 MiB |
| `dinov3_cpu` | same | 92 MB | 124 MiB | – |
| `radio` | weights + `radio.faiss` (3,365 × 2304) | 424 MB | 634 MiB† | 375 / 396 MiB |
| `radio_cpu` | same | 424 MB | 533 MiB | – |

†Includes libraries the model loads the first time it is built. For `yolo_obb` that is Ultralytics and its modules, most of the 1 GiB. For the GPU identifiers it is the host side of cuBLAS / cuDNN, about 300 MiB more than the same model on the CPU. In a process that already loaded them, the next model adds less.

**What this means:**

- **Smallest:** `phash` (40 KB, ~1 ms) and `classical` (no files) cost almost nothing to load.
- **Largest in RAM:** `sift`, which holds 1.7 M 128-dimensional descriptors twice: per card for the RANSAC check (`sift.pkl`) and in the FAISS shortlist (`sift.faiss`). That is more RAM than any neural model here, and its index is the biggest thing on disk.
- **GPU memory is not a limit:** the full live set on the GPU (`yolo_obb` + `dinov3` + `radio`) holds under 0.5 GiB resident and peaks under 0.55 GiB, plus the CUDA context. On the Mac's unified memory this comes out of system RAM, so `sift` and `radio` are the two worth watching there.
- **Per-run figures:** `04a_run_benchmark.py` logs peak GPU memory for every run (`peak_gpu_mb` in `identifiers.csv` and `pipelines.csv`, §7.5). The smoke run and the full run both matched the peaks above (DINOv3 94 MiB, RADIO 396 MiB).

<a id="sec-2-7"></a>

### 2.7 Tests (`tests/`)

`pytest` runs **296 passed, 1 skipped** on this machine (2026-12-12, ~3.3 min, most of it `test_yolo_detector.py`). `test_yolo_detector.py::test_recall` failed (recall 0.930) until NMS IoU went from 0.45 to 0.70 (§5). The skip is `test_real_mps_round_trip`, which needs an Apple Silicon GPU; on a Mac, `test_real_cuda_round_trip` is skipped instead.

| File | Checks |
| --- | --- |
| `conftest.py` | Not a test. Imports `src` first so the MPS fallback is set before torch loads. Shared fixtures: `mock_paths` (a `paths.yaml` redirected into a temp folder), `sample_card_crop` / `sample_gray_crop` (synthetic 360×503 cards with the name and collector number inside the OCR boxes) and `temp_db` (a 3-card catalog with the real schema and images) |
| `test_db.py` | Catalog loads deterministically and read-only; records are complete and immutable; lookups work; every image exists |
| `test_device.py` | CUDA → MPS → CPU priority, explicit requests and their errors, the MPS fallback and its warning, FP16 only on CUDA, `sync_device` / `clear_memory` call the right backend, `get_hardware_info` for CUDA, MPS and CPU. Backends are faked so every branch runs on any machine, plus a real round trip on whichever GPU exists; host specs (CPU cores, RAM) |
| `test_indices.py` | Every real index lines up 1-to-1 with the SQLite ids and matches the current config; every loader fails cleanly on a missing, stale or misaligned file (§3.6); `FoundationIdentifier(device="cpu")` forces CPU + FP32, overrides the config, and asking for a missing GPU raises |
| `test_ocr_crops.py` | OCR reads an exact reference crop; the title box lines up in every set and for locations (writes `results/test_ocr_crops/name_crops.png`); ≥90% Top-1 at 503 and 300 px |
| `test_homography.py` | `order_corners` handles every corner permutation and near-45° cards; `warp_card` keeps an upright card, undoes perspective skew, turns sideways cards portrait and rejects a degenerate quad |
| `test_classical.py` | `classical` on synthetic frames (light cards on a dark table, no data needed): one card at 0°, 20° and −35° is found with IoU > 0.9 and warped to 360×503; several cards come back largest first; a sideways card comes out portrait; nothing for a `None` / empty frame, a blank table, a square, a speck below `min_contour_area_ratio` or a near-full-frame box; `detect_width` still returns full-resolution quads and bbox; `edge_detection` returns every `STEP_NAMES` image; overlapping cards go through occlusion masking |
| `test_occlusion.py` | Occlusion masking (§5) on synthetic stacked cards: `stacking_pairs` finds the top card in either input order and ignores separate cards, a 2 px overlap and fewer than two quads; `edge_visibility` scores the top card's edge higher and is `None` when an outline never enters the other quad; `crop_homography` maps the quad onto the crop corners; `mask_overlapping_cards` blacks out the lower card's hidden corner (`visible_fraction`, `visible_mask`, `occluded_by`) and leaves the top card untouched |
| `test_corruptions.py` | Every corruption keeps shape and dtype and changes the image; seeds reproduce; occlusion covers the exact ratio |
| `test_synthetic.py` | `02b` scenes: exact OBB labels, rounded corners, card-free scenes, overlap limits, reproducible scenes |
| `test_yolo_detector.py` | `yolo_obb` on the held-out 1,500 test scenes: precision ≥ 0.97, recall ≥ 0.95, mean IoU ≥ 0.88, ≤ 5% of empty scenes with detections. Skips without weights; `--model` picks other weights |
| `test_evaluation.py` | `StageTimer`, the metrics and the harness's rows on stand-in models (no data needed); startup times for identifiers and detectors; one model load serving several sources; skipping saved runs; util / evaluation modules refusing to run on their own; per-corruption Top-1 separating co-occurring corruptions; `04b`'s model lists matching the harness; `exhaustive.csv` comparing on the same crops; bootstrap error bars (fixed seed, wider when resampling whole scenes); shortlist recall and where misses happen; `logistic_fit` recovers known coefficients, stays finite under perfect separation and gives the log-odds intercept-only; `mean_ci` / `ratio_ci` bracket the estimate, reproduce, widen with clusters and are NaN on empty or zero-denominator input; `peak_memory_mb` is `None` off the GPU (a CUDA check runs when one exists) |
| `test_ocr_text.py` | `ocr`'s text handling without loading RapidOCR (`_read` stubbed, tiny fixed catalog): `_clean_name` on 12 inputs (cost / stat digits, accents, curly apostrophes, punctuation, empty); `_distance` charges `PREFIX_PENALTY` for a subtitle-less read and still prefers a complete name; `identify` is confident on an exact read or one-edit misread, not on a tie ("mickey mouse") or a far read, returns nothing for an unreadable banner, and caps at the catalog size; locations use their own name box |
| `test_phash.py` | On the real index: each of 12 reference scans (non-location, spread over the catalog) finds its own hash at distance 0 and is Top-1 by name and confident; scores and `confident` follow the Hamming distances; exactly `top_k` results; a 180 px or grayscale crop gives the same card; repeat calls agree; random noise isn't confident |
| `test_features.py` | SIFT and ORB (shortlist) on the real indices: the same 12 scans come back Top-1 by name and confident; inliers, ratio-test matches, votes and scores line up with the predictions; `top_k` caps them; a 300 px crop gives the same card; a blank crop returns nothing; ORB exhaustive search agrees with the shortlist (one card, ~8 s) |
| `test_foundation.py` | DINOv3 and RADIO on the real weights and indices, on `benchmark.yaml`'s device: the 12 scans are Top-1 by name, match themselves at cosine ≥ 0.98 and are confident; scores are the cosine similarities and `confident` follows `min_similarity`; a 180 px crop gives the same card; embeddings are unit length and fit the index; batched and single embeddings agree (cosine ≥ 0.999); GPU and CPU agree (cosine ≥ 0.99, same Top-1) |

`conftest.py` also provides `real_db`, `reference_samples` (the 12 scans, resized as `02a` does) and `check_result`, the `IdentificationResult` contract all three share: plain-int unique catalog ids, at most `top_k`, finite float scores ranked best first, and a bool `confident` that is false when nothing matched. Each file skips when its index or weights aren't built.

---

<a id="sec-3"></a>

## 3. Lookup indices (`data/indices/`)

<a id="sec-3-1"></a>

### 3.1 What an index is and why each identifier needs one

An identifier answers "which of the 3,365 catalog cards is this crop?". Comparing the crop against 3,365 full images at query time would be far too slow, so `02a_build_indices.py` does the expensive part once, offline: it turns every reference image into the compact **representation** that identifier compares, and stores them all in an **index** built for fast search.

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

<a id="sec-3-2"></a>

### 3.2 `phash_table.npz`: perceptual-hash table

**What it is:** a compressed NumPy archive with three arrays:

- `ids`: `int32`, one SQLite card id per row.
- `hashes`: `uint8`, shape (cards, 64); each row is the card's 64 hash bits stored as 0/1.
- `hash_size`: the hash width it was built with (8 → 8×8 = 64 bits).

**How a hash is made:** the card is converted to grayscale and shrunk, then a 2-D DCT (discrete cosine transform) splits it into frequency components. The 8×8 lowest-frequency coefficients describe the card's overall light/dark layout. Each bit records whether one coefficient is above or below their median. Fine detail, small noise and JPEG artefacts barely change it; a different card changes many bits.

**What it does at query time:** `phash` hashes the crop the same way, compares it with all 3,365 rows in one NumPy operation, and counts differing bits (the Hamming distance). The fewest differing bits wins.

**Why it's used:** it is the cheapest possible whole-card comparison: 41 KB on disk, ~1 ms per query, no model and no search structure (64 bits × 3,365 cards is small enough to check every row). That makes it the baseline for the benchmark and a fast first pass. The price is that a crop shifted by a few pixels, or glare, flips bits too (§6.2).

<a id="sec-3-3"></a>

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

<a id="sec-3-4"></a>

### 3.4 `sift.faiss` / `orb.faiss` + `.ids.npy`: global descriptor index (shortlist)

**What it is:**

- **`<algo>.faiss`:** every reference descriptor from every card (~1.68 M rows) in one FAISS IVF (inverted file) index. The descriptor space is split into 4,096 clusters (`features.index_nlist`), and each descriptor is filed under its nearest cluster centre.
  - SIFT: `IndexIVFScalarQuantizer`, 8-bit, L2 distance. 8-bit storage is lossless here, because SIFT values are already 0–255 (they are stored as `uint8` in the `.pkl`).
  - ORB: `IndexBinaryIVF`, Hamming distance on the 256-bit descriptors.
  - The clustering is trained on a fixed-seed sample of 160,000 descriptors, so rebuilds are identical.
- **`<algo>.ids.npy`:** `int32`, one card id per FAISS row. FAISS only knows row numbers; this file says which card each row's descriptor came from.

**What it does at query time:** this is the **candidate** half of `sift` / `orb` in `shortlist` mode. Each of the query's ~500 descriptors looks up its single nearest neighbour among all 1.68 M reference descriptors, searching only the 2 nearest clusters (`features.index_nprobe`). Each neighbour votes for the card it belongs to, via `.ids.npy`. The 10 most-voted cards (`features.shortlist_size`) go on to RANSAC verification against the `.pkl`.

**Why it's used:** verification is accurate but costs a few milliseconds per card. Running it on all 3,365 cards (`exhaustive` mode) takes 8–20 s per query. One approximate nearest-neighbour search over all descriptors narrows that to 10 cards in 4–20 ms, so `orb` drops to ~30 ms and `sift` to ~80–105 ms. On the test set, the true card was in the shortlist for 50 of 50 queries. Being approximate is fine here, because RANSAC re-checks every shortlisted card exactly.

<a id="sec-3-5"></a>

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

<a id="sec-3-6"></a>

### 3.6 Alignment and staleness checks

Every index row must point at the right card. A misaligned file doesn't crash; it silently reports the wrong card. Three things guard against that:

1. **Rows follow the SQLite catalog.** `02a_build_indices.py` walks `CardDatabase.all_records()` in primary-key order, so every per-card index (`phash`, the `.pkl`s, the embedding indices) has each catalog id exactly once, in id order. The global descriptor index's `.ids.npy` repeats each card's id once per descriptor, in the `.pkl`'s card order.
2. **Each file records its build settings, and the loader compares them with the current config:**

   | Index | Records | Refuses to load (`ValueError`) when |
   | --- | --- | --- |
   | `phash_table.npz` | `hash_size` | `phash.hash_size` changed |
   | `<algo>.pkl` | detector, `max_keypoints`, `target_size` | `features.max_keypoints` or the rectified size changed |
   | `<algo>.faiss` + `.ids.npy` | — | row count or row → card order doesn't match the `.pkl` (e.g. one file rebuilt without the other) |
   | `<model>.faiss` + `.meta.json` | model, input size, target size, dim | input size, rectified size or model changed; FAISS row count ≠ `.ids.npy` length |

   A missing file raises `FileNotFoundError`. Every error names the `02a_build_indices.py --index …` command that fixes it.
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

<a id="sec-4"></a>

## 4. Setup pipeline

<a id="sec-4-01-ingest-catalog"></a>

### `01_ingest_catalog.py`: catalog → database + images

1. Reads `data/allCards.json`.
2. Keeps each card's `id`, `simpleName` and full-size image URL.
3. Downloads the images, 8 at a time, skipping ones already on disk.
4. Writes `data/lorcana_cards.db` with the single table `cards(id, simple_name, image_path)`.

Result: 3,365 cards (one image returns 404 Not Found on the server) and 2,652 distinct names. A re-run with images present takes a few seconds; a first download takes several minutes.

<a id="sec-4-02a-build-indices"></a>

### `02a_build_indices.py`: reference images → lookup indices

Builds the files described in §3, one `--index` at a time or all of them. `dinov3` and `radio` embed in batches of 16 on whatever `get_device()` picks. The script prints the device, and frees the model and GPU cache before the next model loads.

<a id="sec-4-02b-generate-detector-scenes"></a>

### `02b_generate_detector_scenes.py` / `02c_train_yolo_obb.py`: scans → detector

`02b` renders 7,000 / 1,500 / 1,500 labelled train / val / test scenes (`generate.yaml`, `corruption.yaml`); `02c` trains `models/best.pt` on them (`train.yaml`). See `yolo_obb` in §5.

<a id="sec-4-03c-generate-corrupted-cards"></a>

### `03c_generate_corrupted_cards.py`: scans → corrupted crops

2,000 crops of random cards, each warped from slightly misplaced corners (as a detector's never land exactly) and degraded with the `corruption.yaml` mix. `labels.csv` gives each crop's card id and the corruptions drawn. These are the harness's identifier-only input (§7.5).

---

<a id="sec-5"></a>

## 5. Stage 1: detectors

<a id="sec-5-classical"></a>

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

**Overlaps:** when `detectors.mask_overlaps` is on, the lower of two overlapping cards gets the top card blacked out of its crop (`detection/occlusion.py`).

**Scoring:** `confidence` is always 1.0. The harness scores it against the 02b test scenes (§7.5). On the full run's 1,500 test scenes it found only 9.8% of labelled cards (precision 0.83, mean IoU 0.88) and fired on 3.9% of the card-free scenes: most synthetic scenes are busy, overlapping layouts it was never meant for (§7.6).

#### Limits

- It needs a plain, contrasting background. Touching cards or busy wood grain can merge or be missed.
- On small cards (~180 px tall), the outline can include a few pixels of table. That shifts pHash noticeably.

<a id="sec-5-yolo-obb"></a>

### `yolo_obb`: learned oriented-box detector (`src/detection/yolo_obb.py`)

#### How it runs

1. Runs YOLO26n-OBB (`models/best.pt`) on the full frame at `imgsz` 640, `conf` 0.50, NMS IoU 0.70 (`benchmark.yaml`), on the runtime device with FP16 on CUDA. NMS was 0.45 until 2026-12-12: at that setting two genuinely overlapping cards (stacks, fanned hands) were often treated as one, and cards 40–55% covered were found only 69% of the time. On 300 test scenes, 0.70 raised recall from 92.8% to 99.75% (precision 99.96% → 99.89%). The full run in §7.6 (2026-12-12) uses 0.70; the first full run (2026-12-08) used 0.45.
2. Takes each box's 4 corners in full-resolution frame pixels, most confident first.
3. Warps each to 360×503 with the same `warp_card` as `classical`, so identifiers get identical crops from either detector.
4. Masks overlaps like `classical` (`detection/occlusion.py`).

**Output:** `DetectedCard(rectified_crop, quad_points, confidence, metadata={bbox, obb_xywhr, angle_deg, class_id, class_name})`.

**Training:** `02b` renders synthetic tables from the reference scans, so labels are exact and nothing is annotated by hand. Labels are always the card's whole outline, even where it is covered, which the warp needs. `02c` fine-tunes Ultralytics' pretrained YOLO26n-OBB on 7,000 scenes for up to 30 epochs and picks `best.pt` on 1,500 val scenes. The idea of pasting reference scans onto backgrounds at known corners follows the detector recipe of [matteot11/open-card-collector](https://github.com/matteot11/open-card-collector) (MIT), adapted for Lorcana and YOLO26.

**Real-camera accuracy:** the cheapest improvement is photos of your own table and playmats with no cards on them, added to `data/backgrounds/` (`paths.yaml` → `detector_training.backgrounds_dir`) before running `02b` again. Half of the scenes use a real photo as their background (the other half are synthetic), so the model sees the surfaces it will actually run on.

**Scoring** (`tests/test_yolo_detector.py`, 1,500 held-out test scenes, polygon IoU ≥ 0.5): at NMS IoU 0.70, precision 0.9986, recall 0.9961, mean IoU 0.936, no detections on any of the 77 card-free scenes (2026-12-12). At the old 0.45 it was precision 0.9994, recall 0.930, mean IoU 0.938: the misses were heavily covered cards that NMS merged with the card on top.

**Time:** 55 ms median per 1024-px scene on the RTX 3060 Ti over the full run's 1,500 test scenes (p95 96 ms), including occlusion masking. Startup is 0.24 s to load plus 1.28 s for the first frame. Not yet profiled or tuned.

#### Limits

- No face-down cards: the catalog has no card-back scan, so `02b` never draws one and the model won't detect face-down cards or decks.
- Heavily covered cards are the main source of misses (see Scoring).

---

<a id="sec-6"></a>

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

<a id="sec-6-1"></a>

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

<a id="sec-6-2"></a>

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

<a id="sec-6-3"></a>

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

<a id="sec-6-4"></a>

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
- Measured on this PC: peak GPU memory is 94 MiB for DINOv3 and 396 MiB for RADIO (§2.6, matched by the full run), so both fit easily in 8 GB, even together.

**GPU vs CPU side by side:** passing `device="cpu"` (or choosing `dinov3_cpu` / `radio_cpu` in the sandbox) forces the CPU, the same way `search="exhaustive"` gives the `sift` / `orb` baseline. It uses the same model, index and code; only the device and precision change.

| | `dinov3` (GPU, FP16) | `dinov3_cpu` (FP32) | `radio` (GPU, FP16) | `radio_cpu` (FP32) |
| --- | --- | --- | --- | --- |
| Median (p95) per card | 11.8 ms (12.9 ms) | 39.7 ms (44.5 ms) | 12.3 ms (13.2 ms) | 378 ms (415 ms) |
| GPU speed-up | **3.4×** | — | **31×** | — |
| 5 cards in a row | 62 ms | 186 ms | 62 ms | 1,922 ms |
| Embed the catalog (`02a --index …`) | ~9 s | ~2 min | ~21 s | ~19 min |
| Top-1 @ 503 / 300 / 180 px | 100 / 100 / 100% | 100 / 100 / 100% | 100 / 100 / 100% | 100 / 100 / 100% |
| Exact printing @ 300 / 180 px | 98.0 / 94.7% | 98.0 / 94.7% | 96.7 / 95.3% | 96.7 / 95.3% |
| Peak GPU memory | 94 MiB | — | 396 MiB | — |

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
- Start-up (model + index load) is 0.6 s for DINOv3 and 1.35 s for RADIO on the GPU in the full run, once the process has already set up CUDA. The first GPU model in a fresh process (as in the sandbox) also pays several seconds of CUDA initialization.
- RADIO's index is 6× bigger than DINOv3's.
- The 0.80 confidence threshold has **not been validated** on non-cards. That's a detector question: a crop with no card only reaches an identifier through a false detection. `pipelines.csv`'s `fp_confident` shows what happens then (full run: `yolo_obb` made only 8 such boxes in 1,500 scenes). Cards missing from the catalog are still untested.

---

<a id="sec-7"></a>

## 7. Comparison

<a id="sec-7-1"></a>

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

<a id="sec-7-2"></a>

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

**Reading this table:** on clean reference crops, every image-based identifier is perfect, so **this test does not separate them**. It only shows that each one works end to end, that FP16 on the GPU costs no accuracy, and that OCR depends on card size. The OCR @ 180 px figure swings between runs (48.6% in an earlier run, 35.3% now); treat it as "unusable" rather than as a precise number. Separating the image methods needs real footage and the corruption sweeps (blur, tilt, glare, occlusion) in `benchmark.yaml`. The full benchmark run (§7.6) does separate them on the sweeps.

<a id="sec-7-3"></a>

### 7.3 Latency and cost

| Identifier | Median (p95) per card | Start-up | 5-card table | Index on disk | Fits a 33 ms frame? |
| --- | --- | --- | --- | --- | --- |
| `phash` | 1 ms (2 ms) | 0.01 s | 5/5, 6 ms | 41 KB | Yes, even with 5 cards |
| `dinov3` (GPU) | 12 ms (13 ms) | 0.5 s | 5/5, ~62 ms | 5 MB (+86 MB model) | ~2 cards |
| `radio` (GPU) | 12 ms (13 ms) | 1.35 s | 5/5, ~62 ms | 31 MB (+393 MB model) | ~2 cards |
| `orb` | 30 ms (70 ms) | 0.26 s | 5/5, 190 ms | 175 MB | 1 card at the median |
| `dinov3_cpu` | 40 ms (45 ms) | 0.08 s | 5/5, 186 ms | 5 MB (+86 MB model) | No |
| `sift` | 80–105 ms (170 ms) | 0.94 s | 5/5, 612 ms | 501 MB | No |
| `ocr` | 110 ms (255 ms) | 0.44 s | 5/5, 701 ms | none (+16 MB models) | No |
| `radio_cpu` | 378 ms (415 ms) | 0.51 s | 5/5, 1,922 ms | 31 MB (+393 MB model) | No |
| `orb_exhaustive` | ~8 s (15 s) | 0.06 s | — | 101 MB | No: offline baseline only |
| `sift_exhaustive` | ~14–20 s (20–39 s) | 0.56 s | — | 263 MB | No: offline baseline only |

Start-up is the full run's `load_ms` (§7.6): building the model and loading its index, after the benchmark has already paid the one-off process costs (imports, CUDA context, cuBLAS / cuDNN; §7.5). The `*_cpu` variants load fastest because their weights are still in the OS file cache from the GPU run just before. In a fresh process every model also pays ~2.15 s of shared imports, and the GPU models a slow first call; §7.7 has those cold figures.

On the GPU, DINOv3 and RADIO are now the **fastest identifiers after pHash**, and they have the tightest p95 of the useful options. Their cost doesn't depend on image content, unlike SIFT/ORB, whose verification time varies with how many keypoints match.

<a id="sec-7-4"></a>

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

<a id="sec-7-5"></a>

### 7.5 Benchmark (`04a_run_benchmark.py` on `src/evaluation/`)

§7.2–7.3 were measured on clean crops by hand. `04a_run_benchmark.py` replaces them with logged, repeatable runs:

```text
python scripts/04a_run_benchmark.py                                   # the full run (102 runs)
python scripts/04a_run_benchmark.py --limit 200 --scene-limit 100     # smoke run on a slice
python scripts/04a_run_benchmark.py --dry-run                         # list the runs, run nothing
python scripts/04a_run_benchmark.py --source corrupted_cards --identifiers phash,dinov3 --sweep blur
python scripts/04a_run_benchmark.py --source scenes --detectors yolo_obb --pipeline-identifiers none,dinov3
python scripts/04a_run_benchmark.py --run-name full_1208 --resume     # carry on after a crash / Ctrl-C
python scripts/04a_run_benchmark.py --run-name full_1208 --summarize-only
```

**What the full run does:**

1. Every identifier (`--identifiers all`, the default) on the 2,000 crops from 03c, except the two `*_exhaustive` baselines: they take seconds per card, so they run on only the first `--exhaustive-limit` crops (default 100) with `--exhaustive-warmup` warm-up calls (default 1), adding about 55 min (`sift_exhaustive` ~18 s and `orb_exhaustive` ~6 s per crop in the 2026-12-12 run). `--identifiers live` leaves them out.
2. The same crops at every non-zero `benchmark.yaml corruption_sweeps` level (`--sweep`, default all of blur, tilt, glare, occlusion). The plain run counts as level 0. Each model loads once for its plain run and all its sweep levels. `--sweep-identifiers` defaults to the identifiers minus the `*_cpu` baselines, which match the GPU model's accuracy at ~10× the time.
3. `--detectors` (default `classical,yolo_obb`) × `--pipeline-identifiers` (default `none,phash,orb,dinov3`; `none` scores the detector alone) on the 1,500 test scenes from 02b.

**Output**, one folder per `--run-name` (default: the start time):

| File | Compares |
| --- | --- |
| `raw_logs/<run>/<source>__<pipeline>.{cards,frames}.csv`, `.meta.json` | Raw rows of every run (see below) |
| `summary_tables/<run>/identifiers.csv` | Identifiers on the plain crops: Top-1/5 by id and name with error bars (`top1_lo` / `top1_hi`), `confident` calibration, for `sift` / `orb` `shortlist_recall` and where misses happened (`miss_not_shortlisted` / `miss_after_shortlist`), median / p95 / mean ms, fps, `load_ms`, `first_call_ms`, peak GPU memory, errors |
| `sweeps.csv`, `sweeps_top1.csv`, `sweeps_top5.csv` | Accuracy (Top-1 and Top-5 with error bars) and latency per identifier × corruption × level; Top-1 and Top-5 as wide tables (identifier × level) |
| `exhaustive.csv` | `sift` / `orb` (shortlist) vs. their `*_exhaustive` baseline on exactly the same 100 crops (`--exhaustive-limit`): Top-1 by id and name, how often both pick the same card, how many crops only one of them got right, median ms and speed-up. Shows what the shortlist costs in accuracy |
| `corruptions.csv` | Top-1 per identifier × 03c corruption on the plain crops: with vs. without, the raw difference, and `adjusted_effect` (a logistic regression over every corruption flag, so co-occurring corruptions are held apart), plus a `(none)` row for clean crops. Built from the raw logs joined to `labels.csv`, so it needs no extra run |
| `detectors.csv` | Precision and recall with error bars (resampling whole scenes), mean IoU, false detections on card-free scenes, detect ms, startup |
| `pipelines.csv` | Detector + identifier: detector recall and end-to-end Top-1 with error bars (resampling whole scenes), end-to-end Top-5 (found **and** named right), Top-1 on found cards only, detect / identify / total ms per frame, end-to-end fps, total startup, peak memory. By card height in the frame (`benchmark.yaml evaluation.card_height_bands_px`, default <150 / 150–190 / 190–300 / 300+ px): `cards_<band>` labelled, `found_<band>` scanned, `found_top1_<band>` and `e2e_top1_<band>`. By crop orientation: `upright_share`, `found_upright` / `found_turned` and Top-1 on each |
| `startup.csv` | Every model: load, cold first call, warm median, and how much slower the cold call is |
| `latency.csv` | Every run × stage (detect, identify, frame total): count, mean, median, p95, min, max, fps |
| `run.json` | Arguments, hardware, git commit |

**Charts:** `python scripts/05_generate_plots.py [--run-name <run>] [--format svg] [--only sweeps_top1,...]` draws the newest run (or `--run-name`) into `results/figures/<run>/`:

- **Identifiers:** `identifier_accuracy_vs_latency`, `identifier_top1_vs_top5`, `identifier_latency_spread` (from the raw logs).
- **Damage:** `sweeps_top1`, `sweeps_top5`, `corruption_effects` (heatmap from `corruptions.csv`; bold = a real effect).
- **`sift` / `orb`:** `exhaustive_vs_shortlist`, `shortlist_misses`.
- **Pipelines:** `pipeline_accuracy`, `pipeline_accuracy_by_size` (Top-1 on found cards per card-height band, one panel per detector, each band labelled with the cards scanned), `pipeline_accuracy_by_orientation` (upright vs. turned crops), `pipeline_latency_breakdown`, `pipeline_latency_vs_cards` (from the raw frame logs).
- **Start-up:** `startup` (warm process, from `04a`); `startup_cold` and `memory_cold` (from `04b`: the run's own folder if it holds `startup_cold_summary.csv`, else the newest `04b` run).

Error bars and bands are drawn wherever the table has `*_lo` / `*_hi` columns. A chart whose input is missing is skipped with a note.

Each run is saved as soon as it finishes, so an interrupted benchmark loses only the run in progress. Restarting without `--resume` on a folder that already has runs is refused.

**Two kinds of run** (the harness):

- **Identifier only** (`run_identifier`): one row per crop.
- **Detector + identifier** (`run_pipeline`): each detection is matched one-to-one to a labelled card at polygon IoU ≥ 0.5. Matched crops are identified and scored against that card. A labelled card the detector missed is a miss end to end (`rank` -1). A detection that matches no card is logged with an empty `true_id`, as a negative for the `confident` flag. There is also one frame row with cards found and the detect / identify / total time. With identifier `None`, only the detector is scored.

**Startup latency:** `meta["startup"]` holds `load_ms` (building the model: weights, index, ONNX sessions) and `first_call_ms` (the cold first inference, before warm-up). Pipelines log both for the detector and the identifier. The script pays the one-off process costs before timing anything. It imports torch, faiss, transformers' model code and scipy's FFT (which imagehash imports on pHash's first call), creates the GPU context, and runs a matmul and a conv in FP32 and FP16. Without that, the first GPU model to load was charged ~15 s for CUDA setup and the next ~3 s for cuBLAS / cuDNN, whichever model it was. With it, startup no longer depends on load order (`dinov3` ~0.3–0.4 s, `radio` ~0.9–1 s, `yolo_obb` ~0.16 s load + ~0.9 s first frame). These are the model's own costs, not what a user waits for when an app starts; that is `04b_measure_startup.py`'s job (§7.7).

**How it is fair:** every model gets the same inputs in the same order. Each run starts with `runtime.warmup_frames` untimed passes (`--warmup` overrides). `StageTimer` syncs the models' GPUs before and after each stage. Models are built one at a time, and `clear_memory` runs before the next one loads. Each sweep crop's random draws (tilt axis, glare position, covering shape) depend on the crop, not the level, so going up a level changes only the strength. Sweeps are applied when a crop is loaded, so a long sweep list holds no images in memory.

**Metrics** (`metrics.py`):

- `identification_summary`: Top-1 / Top-5 by id (exact printing) and by name (any reprint), plus the `confident` flag's coverage, precision and recall.
- `fp_confident` (pipelines): the share of false detections (boxes matching no labelled card) that the identifier still called confident. `n_negatives` is how many there were, so you can tell whether the share means anything.
- **Error bars** (`bootstrap_ci`): every `*_lo` / `*_hi` column is the middle 95% of 1,000 resamples of the scored rows, with a fixed seed so tables are reproducible. Pipelines and detectors resample whole scenes, since cards in one scene aren't independent; `exhaustive.csv`'s `top1_diff` resamples the crops both versions saw (a paired comparison); `corruptions.csv` refits the regression on each resample. They're calculated from the raw logs, so `--summarize-only` adds them to older runs.
- `shortlist_recall` (`sift` / `orb`): the identifier now logs its shortlist, and the harness the true card's place in it (`shortlist_rank`). Splits each miss into "never shortlisted" and "shortlisted but RANSAC picked another card". Needs a run made after this change.
- Median and p95 ms, and FPS.
- `size_orientation_summary` (pipelines): the harness logs each labelled card's height in the frame (`card_height_px`, from its labelled outline) and, for found cards, how the detector's crop is turned against the printed card (`orientation`, clockwise quarter turns from `crop_rotation`; 02b's manifest stores each card's corners as printed). Splits Top-1 by height band and by upright vs. turned crops.
- `detection_summary`: precision, recall, mean IoU of found cards, the share of card-free frames with any detection, and median and p95 detect ms.
- `.meta.json`: holds the peak GPU memory (CUDA peak; MPS current driver memory), startup times, hardware, git commit and the `benchmark.yaml` used.

**From Python**, without the script:

```python
from src.utils.db import CardDatabase
from src.evaluation.harness import Harness, load_corrupted_cards, load_scenes, sweep

db = CardDatabase()
h = Harness(db)
crops = load_corrupted_cards(db)
runs = h.run_identifiers(["phash", "dinov3"],
                         {"plain": crops, "blur15": list(sweep(crops, "blur", 15))})  # one load each
runs += h.run_pipelines(["yolo_obb"], [None, "dinov3"], load_scenes(db, "test"))
for r in runs: r.save()
```

<a id="sec-7-6"></a>

### 7.6 Results: full run vs. smoke run

**Full run:** `20261212_223630` (2026-12-12 22:36 → 2026-12-13 02:17, about 3 h 41 min; git `3c2ee84`, NMS IoU 0.70; RTX 3060 Ti 8 GB, Windows 11, torch 2.15 + CUDA 13.2). Default arguments: 102 runs, every identifier on all 2,000 crops (the two `*_exhaustive` baselines on the first 100), all four sweeps, and both detectors × `{none, phash, orb, dinov3}` on all 1,500 test scenes (14,338 labelled cards). Tables: `results/summary_tables/20261212_223630/`; charts: `results/figures/20261212_223630/`. Square brackets are 95% bootstrap ranges (§7.5).

It replaces the first full run, `20261208_160447` (git `1ae604f`, NMS IoU 0.45, `--identifiers live`, before error bars, shortlist recall and Top-5 sweeps existed). Identifier accuracy is identical to 3 decimals between the two runs (same crops, deterministic models). Warm latencies are 3–25% lower in the new run, and the pipelines changed because `yolo_obb` recall went from 93.0% to 99.6% (§5).

**Smoke run:** 2026-12-08, 30 crops, 10 scenes, blur sweep only, warm-up 3. Its log folder is gone, so the smoke figures below are the rounded ones recorded at the time. "—" means it wasn't recorded.

#### Identifiers on the plain crops

| Identifier | Smoke Top-1 | Full Top-1 (n=2,000) | Full Top-5 | Full name Top-1 | Smoke median ms | Full median (p95) ms | Full `confident` coverage / precision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `sift` | 97% | **97.7%** [96.9, 98.3] | 99.8% | 99.8% | 103 | 95 (183) | 100% / 97.7% |
| `orb` | 93% | 94.5% [93.4, 95.5] | 98.9% | 99.4% | 30 | 29 (78) | 99.95% / 94.5% |
| `dinov3` (GPU) | 90% | 89.0% [87.7, 90.4] | 97.6% | 96.7% | 12 | 11.4 (12.5) | 79% / 92.5% |
| `dinov3_cpu` | 90% | 89.0% [87.7, 90.4] | 97.6% | 96.7% | 37 | 36 (40) | 79% / 92.5% |
| `radio_cpu` | 80% | 85.4% [83.8, 86.9] | 97.1% | 95.4% | 296 | 267 (324) | 72% / 88.6% |
| `radio` (GPU) | 73% | 85.3% [83.7, 86.8] | 97.1% | 95.4% | 13 | 12.2 (12.4) | 72% / 88.5% |
| `ocr` | 63% | 60.8% [58.8, 63.1] | 64.9% | 75.6% | 112 | 98 (222) | 71% / 79.3% |
| `phash` | 67% | 59.1% [57.0, 61.1] | 73.9% | 63.5% | 0.9 | 0.87 (0.90) | 90% / 64.7% |
| `sift_exhaustive` (n=100) | — | 95% [90, 99] | 100% | 98% | — | 18,249 (47,649) | 100% / 95% |
| `orb_exhaustive` (n=100) | — | 92% [86, 97] | 100% | 100% | — | 6,158 (14,009) | 100% / 92% |

With 2,000 crops the error bars are about ±1 point, so every gap in the ranking is real except `dinov3` vs. `dinov3_cpu` and `radio` vs. `radio_cpu`, which are the same model. On 100 crops (`*_exhaustive`) they are ±4–6 points.

#### Top-5: how often the right card is among the first five

Top-5 is far higher than Top-1 for the embeddings (`dinov3` 89.0 → 97.6%, `radio` 85.3 → 97.1%) and for `phash` (59.1 → 73.9%), and barely higher for `sift` (97.7 → 99.8%), `orb` (94.5 → 98.9%) and `ocr` (60.8 → 64.9%). So the embeddings nearly always rank the right card near the top; most of their misses are a reprint or a look-alike placed first, which matches their name Top-1 (96.7% / 95.4%). A second check over just the top five (for example RANSAC on `dinov3`'s five) would recover most of them. `ocr` misses are not near misses: when it reads the name wrong, the right card is usually not in its list at all. Under the sweeps (`sweeps_top5.csv`) the embeddings keep Top-5 at or above 92% at every level, including occlusion 0.3 (`dinov3` 92.2%).

#### Shortlist vs. exhaustive (`sift` / `orb`)

`sift` and `orb` first vote over a FAISS index of every card's descriptors and keep a shortlist; only those cards get the ratio test and RANSAC. The `*_exhaustive` baselines skip the shortlist and verify against every card (`exhaustive.csv`, the same 100 crops):

| Shortlist | Top-1 shortlist → exhaustive | Difference | Same Top-1 card | Only exhaustive right / only shortlist right | Median ms shortlist → exhaustive | Speed-up |
| --- | --- | --- | --- | --- | --- | --- |
| `orb` | 91% → 92% | +1 [0, +3] point | 99% | 1 / 0 | 27 → 6,158 | **232×** |
| `sift` | 95% → 95% | 0 [0, 0] | 98% | 0 / 0 | 99 → 18,249 | **184×** |

**The shortlist costs at most one card in a hundred and is about 200× faster.** `exhaustive.csv` first showed `same_top1` 0.0 for `orb`: a bug in building the table, not a result. One `orb` crop returned no card, so its `top1_id` column was read as float (`128.0`), and `04a_run_benchmark.py` compared ids as strings. It now compares them as numbers, and the 2026-12-12 table was corrected by hand to the value recomputed from the raw logs (99/100).

**Shortlist recall** (`identifiers.csv`, all 2,000 crops): the right card is in the shortlist for 99.8% of crops with `sift` and 99.0% with `orb`. Splitting the misses (`shortlist_misses` chart):

| | Right | Wrong, never shortlisted | Wrong, shortlisted but RANSAC picked another card |
| --- | --- | --- | --- |
| `sift` | 97.7% | 0.2% | 2.2% |
| `orb` | 94.5% | 1.1% | 4.5% |

So the shortlist is not where these identifiers fail. 82% (`orb`) to 94% (`sift`) of the misses happen in verification, mostly a reprint with the same art winning RANSAC; name Top-1 is 99.8% / 99.4%. A bigger shortlist would not help. Better tie-breaking between printings (set symbol, collector number) would.

#### Blur sweep (Top-1 at blur 0 → 15)

| Identifier | Smoke | Full |
| --- | --- | --- |
| `sift` | 97 → 83% | 97.7 → 91.5% |
| `orb` | 93 → 77% | 94.5 → 84.0% |
| `dinov3` | held steady | 89.0 → 87.1% |
| `radio` | held steady | 85.3 → 75.9% |
| `ocr` | 63 → 13% | 60.8 → 10.7% |
| `phash` | — | 59.1 → 58.9% |

#### Detectors and pipelines on the scenes

| Run | Smoke | Full |
| --- | --- | --- |
| `yolo_obb` recall / median detect ms | 91% / ~65 | **99.6%** [99.5, 99.7] / 53 (precision 99.9%, mean IoU 0.94, no detections on the 77 card-free scenes) |
| `classical` recall / median detect ms | 13% / ~13 | 9.8% [9.1, 10.4] / 14 (precision 82.7%) |
| `yolo_obb + orb` end-to-end Top-1 / median (p95) ms per frame | 68% / ~350 | **58.3%** [56.2, 60.5] / 236 (909) |
| `yolo_obb + dinov3` | 50% / ~220 | 41.0% [39.5, 42.4] / 154 (299) |
| `yolo_obb + phash` | — | 17.4% [16.7, 18.0] / 62 (116) |
| `classical + orb` | — | 7.0% [6.4, 7.5] / 26 (113) |
| `classical + dinov3` | — | 5.6% [5.2, 6.1] / 26 (63) |
| `classical + phash` | — | 2.3% [2.1, 2.6] / 15 (26) |

End-to-end Top-5 (found **and** the right card in the first five): `yolo_obb + orb` 61.9%, `+ dinov3` 53.8%, `+ phash` 23.3%. The jump for `dinov3` (+12.8 points) is again its near misses.

**What changed from smoke to full:**

- **The ranking held.** `sift` > `orb` > `dinov3` > `radio` > `ocr` ≈ `phash` on the crops, and `yolo_obb + orb` is still the best pipeline. Most identifier figures moved by 1–3 points. The exceptions were the ones 30 crops couldn't pin down: `radio` +12 points, `phash` −8.
- **The smoke run was too optimistic about the pipelines.** End-to-end Top-1 dropped about 9–10 points on the full scene set (`yolo_obb + orb` 68 → 58.3%, `+ dinov3` 50 → 41.0%).
- **The blur sweep was more forgiving at scale.** `sift` lost 6 points at blur 15, not 14; `orb` lost 10, not 16. `radio` was not steady: it lost 9 points.

**What the full run shows:**

- **Crops from scenes are much harder than the 03c crops.** The same identifier on cards `yolo_obb` found scores far lower (`found_top1`): `orb` 94.5 → 58.5%, `dinov3` 89.0 → 41.1%, `phash` 59.1 → 17.5%. With recall now 99.6%, the detector finds almost every card; identifying the detected crop is the bottleneck. That points at the crop itself: overlap masking, cards partly covered, and the rectification. This is the biggest gap in the pipeline. The cards NMS IoU 0.70 now recovers are mostly heavily covered ones, so `found_top1` dipped slightly (`orb` 59.7 → 58.5%) while end-to-end Top-1 rose (55.5 → 58.3%).
- **Card size and orientation explain most of the gap** (`pipelines.csv` size / orientation columns, backfilled into this run on 2026-12-13 by re-running only the detectors: the matches were identical). Top-1 on cards `yolo_obb` found, by the card's height in the frame:

  | Card height | Cards scanned | `orb` | `dinov3` | `phash` |
  | --- | --- | --- | --- | --- |
  | < 150 px | 7,520 (53%) | 44.6% | 29.0% | 18.0% |
  | 150–190 px | 2,786 (20%) | 64.1% | 47.2% | 19.1% |
  | 190–300 px | 3,376 (24%) | 79.4% | 58.9% | 16.1% |
  | 300+ px | 600 (4%) | **89.0%** | 64.7% | 11.2% |

  The 02b scenes are 1,024 px on the long side with up to 20 cards, so half the cards are under 150 px tall (the 03c crops are 503 px). At 300+ px, `orb` is close to its 94.5% on the 03c crops. And `warp_card` picks a crop's top edge from the box's geometry, not the card's content, so **49% of `yolo_obb`'s crops come out turned (almost all upside down)**. `orb` doesn't mind (58.7% upright vs. 58.4% turned), but `dinov3` drops from 56.0% to 26.7% and `phash` from 35.4% to 0%. That is also why `dinov3` and `phash` gain little from bigger cards in the table above: half of every band is upside down. Opponents' cards on a real table are upside down too, so this is not only a test-set effect.
- **Many embedding misses are the wrong printing of the right card.** `dinov3` gets the name right 96.7% of the time but the exact printing only 89.0%. `radio` is 95.4% vs. 85.3%.
- **The sweeps (full run, Top-1 at the strongest level):**

  | Identifier | Plain | Blur 15 | Tilt 35° | Glare 0.6 | Occlusion 0.3 |
  | --- | --- | --- | --- | --- | --- |
  | `sift` | 97.7% | 91.5% | 97.5% | 97.8% | 96.2% |
  | `orb` | 94.5% | 84.0% | 93.8% | 91.0% | 92.0% |
  | `dinov3` | 89.0% | 87.1% | 88.3% | 88.3% | 81.3% |
  | `radio` | 85.3% | 75.9% | 84.5% | 84.9% | 72.7% |
  | `ocr` | 60.8% | 10.7% | 57.0% | 59.3% | 42.6% |
  | `phash` | 59.1% | 58.9% | 58.9% | 38.9% | 7.3% |

  Tilt barely matters to anything at these levels. `sift` is the most robust overall. `dinov3` loses the least to blur. `phash` falls apart once any part of the card is covered, and `ocr` once it is blurred. The `sweeps_top1` / `sweeps_top5` charts draw the 95% ranges as bands; at n=2,000 they are about ±1–2 points, so a drop of 2 points or less (all of tilt, `sift` under glare) is within noise.
- **The `confident` flag:** `sift` and `orb` flag nearly everything, so their precision is just their accuracy. `dinov3` is pickier (79% coverage, 92.5% precision). In the pipelines, `dinov3` was never confident on a false detection (`fp_confident` 0.0), against 0.10 for `orb` and 0.15 for `phash` with `yolo_obb` (only ~20 false detections, so these shares are rough).
- **The CPU baselines score the same as the GPU models** (`dinov3_cpu` matched exactly; `radio_cpu` was within 0.1 point), at 3.2× (`dinov3`) and 22× (`radio`) the time.
- **`classical` is not usable on these scenes:** 9.8% recall, and it fires on 3.9% of the card-free frames. When it does find a card, the crop identifies better than `yolo_obb`'s (`orb` 71% vs. 58.5%), probably because it only finds clean, uncovered cards.
- **Startup (warm process):** `yolo_obb` 0.26 s load + 1.11 s first frame. `radio` is the slowest identifier to load (1.34 s), then `sift` (0.94 s, its 500 MB index). `phash` loads in 12 ms. The `*_exhaustive` first calls are 11 s (`orb`) and 42 s (`sift`).
- **Peak GPU memory:** `dinov3` 94 MiB, `radio` 396 MiB, `yolo_obb` 20 MiB, `yolo_obb + dinov3` 104 MiB.

<a id="sec-7-7"></a>

### 7.7 Cold startup and RAM (`04b_measure_startup.py`)

`04a` deliberately hides the one-off costs (§7.5). `04b` measures them: every measurement is a new Python process that loads exactly one model, with nothing imported or set up ahead.

```text
python scripts/04b_measure_startup.py                                 # live identifiers + both detectors, 5 repeats
python scripts/04b_measure_startup.py --models dinov3,dinov3_cpu --repeats 10
python scripts/04b_measure_startup.py --between-runs "<command that empties the file cache>"
```

**Stages timed in each child** (GPU synced): `interpreter_ms` (process creation → script start, from `psutil`), `import_ms` (src + harness: torch, OpenCV, pandas), `device_init_ms` (GPU models: CUDA / MPS context), `db_ms` (identifiers: SQLite catalog), `load_ms` (the model's own imports, weights, index), `first_call_ms` (cold first inference), then `warm_median_ms` over `--warm-calls` more calls on the same input. `startup_ms` is script start → first result; `process_ms` adds the interpreter.

**Memory:** resident RAM (`psutil`) before and after each stage and the process peak, plus GPU memory resident after load and its peak. `ram_model_mb` is what the model added on top of the shared imports.

**Fairness:** repeats run in a new shuffled order each round. By default every model is first run once and thrown away, so all counted runs see the same **warm** disk cache. For truly cold reads, `--between-runs` runs a command before every child (Windows: RAMMap `-Ew`, needs admin; Linux: `drop_caches`; macOS: `purge`) and turns that priming off. The cache state is recorded in every row.

**Output:** `startup_cold.csv` (one row per child), `startup_cold_summary.csv` (median, min and max per model; for `dinov3` / `radio`, the extra startup over the `*_cpu` twin, the time saved per card and `breakeven_cards`, the number of cards after which the GPU has paid for its slower start) and `startup_cold.json` (arguments, hardware, git commit).

**Full run:** `startup_20261213_021713` (2026-12-13, right after the 04a run; git `3c2ee84`; the default 10 live models × 5 counted repeats, 60 children with the primes; warm file cache). Tables: `results/summary_tables/startup_20261213_021713/`; charts `startup_cold` and `memory_cold` in `results/figures/20261212_223630/`. Medians of 5; the min–max range is narrow (under 0.13 s for every model except `radio`, 0.21 s).

| Model | Device | Imports | Device init | `load_ms` | First call | **Startup** (min–max) | RAM added by the model | Peak RAM | Peak GPU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `classical` | CPU | 2.15 s | — | 1 ms | 39 ms | **2.19 s** (2.17–2.23) | 20 MB | 621 MB | — |
| `phash` | CPU | 2.13 s | — | 16 ms | 202 ms | 2.35 s (2.35–2.38) | 24 MB | 616 MB | — |
| `orb` | CPU | 2.14 s | — | 156 ms | 213 ms | 2.51 s (2.50–2.54) | 302 MB | 894 MB | — |
| `ocr` | CPU | 2.16 s | — | 440 ms | 245 ms | 2.84 s (2.80–2.87) | 91 MB | 710 MB | — |
| `sift` | CPU | 2.16 s | — | 558 ms | 166 ms | 2.90 s (2.85–2.98) | 1,152 MB | 1,774 MB | — |
| `yolo_obb` | GPU | 2.15 s | 87 ms | 182 ms | 2.39 s | 4.82 s (4.79–4.83) | 1,084 MB | 1,794 MB | 41 MB |
| `dinov3_cpu` | CPU | 2.14 s | — | 3.56 s | 40 ms | 5.76 s (5.75–5.80) | 293 MB | 885 MB | — |
| `dinov3` | GPU | 2.16 s | 86 ms | 3.60 s | 196 ms | 6.04 s (6.01–6.07) | 591 MB | 1,299 MB | 94 MB |
| `radio_cpu` | CPU | 2.14 s | — | 3.99 s | 240 ms | 6.39 s (6.38–6.42) | 700 MB | 1,596 MB | — |
| `radio` | GPU | 2.14 s | 88 ms | 4.06 s | 157 ms | 6.46 s (6.43–6.64) | 885 MB | 1,714 MB | 396 MB |

`Startup` is script start → first result; the interpreter adds another ~51 ms before that for every model (`process_ms`).

**What it shows:**

- **The shared imports dominate the fast models.** Every child spends ~2.15 s importing `src` and the harness (torch, OpenCV, pandas) before any model code runs. For `classical`, `phash` and `orb` that is 85–98% of the startup; the models themselves are ready in 0.04–0.37 s.
- **The embeddings' cost is importing transformers, not the GPU.** `dinov3` and `dinov3_cpu` both spend ~3.6 s in `load_ms`, `radio` and `radio_cpu` ~4.0 s, mostly importing transformers (and RADIO's remote code); the CPU and GPU variants differ by under 0.1 s here.
- **CUDA context setup is cheap (~87 ms); the GPU's real cost is the first call.** `yolo_obb`'s first frame takes 2.39 s against 13 ms warm in the same child, which makes it the slowest-starting detector by far. `dinov3`'s first call is 196 ms on the GPU vs. 40 ms on the CPU.
- **When the GPU pays for its slower start** (`breakeven_cards`): `dinov3` starts 0.29 s later than `dinov3_cpu` and saves 24.3 ms per card, so it is ahead after **12 cards** (2–3 frames of a 5-card table). `radio` starts only 65 ms later than `radio_cpu` and saves 247 ms per card: ahead after the **first card**. On a GPU machine the GPU path is always the right live choice.
- **RAM:** every process starts at ~600 MB after the shared imports. `sift` adds the most (1.15 GB: its keypoint index is unpickled in full), then `yolo_obb` (1.08 GB, Ultralytics plus the CUDA libraries), `radio` (0.89 GB) and `orb` (0.30 GB). The GPU path costs RAM too: `dinov3` adds 591 MB vs. 293 MB on the CPU. GPU memory is small for every model; `radio` peaks highest at 396 MB.
- **Warm latency here is not the benchmark's.** The 20 warm calls each child makes run on a single input right after a cold start, so CPU feature matchers read slower than in `04a` (`orb` 106 vs. 29 ms, `sift` 158 vs. 95 ms) while the GPU models agree (`dinov3` 11.4 ms in both). Use `04a` (§7.6) for steady-state latency and `04b` for startup and RAM.

The file cache was warm (primed) for every counted run, so these are the startups of a second launch. A run with the cache emptied between children (`--between-runs`, RAMMap needs admin) is still to do (§9).

---

<a id="sec-8"></a>

## 8. Live use (`03b_live_sandbox.py`)

```text
python scripts/03b_live_sandbox.py --mode full                                # yolo_obb + every identifier side by side (§8.1)
python scripts/03b_live_sandbox.py --mode identifier                          # every identifier side by side
python scripts/03b_live_sandbox.py --mode detector                            # yolo_obb
python scripts/03b_live_sandbox.py --mode detector   --detector classical
python scripts/03b_live_sandbox.py --mode identifier --identifier dinov3       # one identifier
python scripts/03b_live_sandbox.py --mode identifier --identifier dinov3_cpu   # same, forced onto the CPU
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

<a id="sec-8-1"></a>

### 8.1 Comparing identifiers live (the default)

Without `--identifier`, the sandbox loads every identifier except the `*_exhaustive` baselines, whose passes take 40 s to 2 min: `ocr`, `phash`, `sift`, `orb`, `dinov3`, `radio`, `dinov3_cpu` and `radio_cpu`. It runs them all on the same crops, so you can see what each one reads and how long it takes on real camera footage.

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

Use it to spot which identifiers disagree on real footage, and to see the GPU and CPU timings side by side. It is not a benchmark: there is no ground truth, and the times are single passes rather than medians. Scored comparisons belong in `04a_run_benchmark.py` (§7.5).

---

<a id="sec-9"></a>

## 9. Not done yet

- Closing the gap between crop accuracy and pipeline accuracy (§7.6): `orb` gets 94.5% Top-1 on the 03c crops but only 58.5% on the cards `yolo_obb` finds in scenes, even with detector recall at 99.6%. Next step: look at the crops the detector produces (masking of overlapping cards, rectification, covered cards).
- Orientation: `phash` / `dinov3` (and `radio`) score 0% / 27% on upside-down crops (§7.6). Try both the crop and its 180° turn and keep the better match, or decide the card's up direction before identifying.
- Printing tie-breaks for `sift` / `orb` and a re-check of the embeddings' top five (§7.6): most remaining crop misses are a reprint or look-alike ranked first, not a card missing from the shortlist.
- A `04b_measure_startup.py` run with the file cache emptied between children (§7.7); the full warm-cache run is done.

Optional, out of scope for now:

- `03a_capture_video.py` (empty) and real captures with ground truth. `data/eval_captures/` is empty, so nothing has been measured on real footage yet.
- Confidence on cards missing from the catalog (an unknown card should not come back confident).
- Running the test suite and the GPU timings on the Apple Silicon MacBook (MPS). The MPS path is covered by tests with faked backends, but not yet on real hardware.

Dropped: batching every card in a frame into one `dinov3` / `radio` forward pass.
