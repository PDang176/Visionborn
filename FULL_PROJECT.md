# Visionborn — Full Project Source

## Directory Structure

```text
Directory structure:
└── pdang176-visionborn/
    ├── .gitignore
    ├── BREAKDOWN.md
    ├── FOLDER_STRUCTURE.md
    ├── PROMPT_BENCHMARK.md
    ├── pyproject.toml
    ├── README.md
    ├── configs/
    │   ├── benchmark.yaml
    │   ├── camera.yaml
    │   ├── corruption.yaml
    │   ├── generate.yaml
    │   ├── paths.yaml
    │   └── train.yaml
    ├── results/
    │   └── summary_tables/
    │       └── 20261208_160447/
    │           ├── corruptions.csv
    │           ├── detectors.csv
    │           ├── identifiers.csv
    │           ├── latency.csv
    │           ├── pipelines.csv
    │           ├── run.json
    │           ├── startup.csv
    │           ├── sweeps.csv
    │           └── sweeps_top1.csv
    ├── scripts/
    │   ├── 01_ingest_catalog.py
    │   ├── 02a_build_indices.py
    │   ├── 02b_generate_detector_scenes.py
    │   ├── 02c_train_yolo_obb.py
    │   ├── 03a_capture_video.py
    │   ├── 03b_live_sandbox.py
    │   ├── 03c_generate_corrupted_cards.py
    │   ├── 04a_run_benchmark.py
    │   ├── 04b_measure_startup.py
    │   └── 05_generate_plots.py
    ├── src/
    │   ├── __init__.py
    │   ├── _openmp.py
    │   ├── detection/
    │   │   ├── __init__.py
    │   │   ├── base.py
    │   │   ├── classical.py
    │   │   ├── occlusion.py
    │   │   └── yolo_obb.py
    │   ├── evaluation/
    │   │   ├── __init__.py
    │   │   ├── harness.py
    │   │   └── metrics.py
    │   ├── identification/
    │   │   ├── __init__.py
    │   │   ├── base.py
    │   │   ├── features.py
    │   │   ├── foundation.py
    │   │   ├── ocr.py
    │   │   └── phash.py
    │   └── utils/
    │       ├── __init__.py
    │       ├── config.py
    │       ├── corruptions.py
    │       ├── db.py
    │       ├── device.py
    │       └── timer.py
    └── tests/
        ├── conftest.py
        ├── test_classical.py
        ├── test_corruptions.py
        ├── test_db.py
        ├── test_device.py
        ├── test_evaluation.py
        ├── test_features.py
        ├── test_foundation.py
        ├── test_homography.py
        ├── test_indices.py
        ├── test_occlusion.py
        ├── test_ocr_crops.py
        ├── test_ocr_text.py
        ├── test_phash.py
        ├── test_synthetic.py
        └── test_yolo_detector.py
```

## Files

### `.gitignore`

```text
# ==============================================================================
# 1. PYTHON & ENVIRONMENT
# ==============================================================================
# Local Python virtual environments
.venv/

# Byte-compiled Python bytecode execution caches
**/__pycache__/
*.py[cod]
*$py.class

# Python test, lint, and type-check caches
.pytest_cache/
.ruff_cache/
.mypy_cache/
.coverage
htmlcov/

# Python package installer distributions & shared libraries
build/
dist/
eggs/
*.egg-info/
*.egg

# Jupyter Notebook checkpoints (if used for modeling/testing)
.ipynb_checkpoints

# ==============================================================================
# 2. SECURE CREDENTIALS & LOCAL DATA
# ==============================================================================
# Local runtime environment settings (never push ports or API tokens)
.env
.env.*
!.env.example

# SQLite databases, rebuilt locally by scripts/01_ingest_catalog.py
*.sqlite
*.sqlite3
*.db
*.db-journal
*.db-shm
*.db-wal

# Datasets & lookup artifacts. data/allCards.json (the catalog source) stays tracked;
# everything else in data/ is downloaded, generated or recorded locally.
/data/*
!/data/allCards.json
!/data/photos
!/data/backgrounds/

# Model weights. The RapidOCR .onnx models stay tracked; trained weights do not.
/models/*
!/models/*.onnx
!/models/*.pt

# Benchmark outputs (scripts/04a_run_benchmark.py, scripts/05_generate_plots.py).
# Figures, summary tables and OCR crops are tracked; bulky raw outputs are not.
/results/detector_runs/
/results/raw_logs/

# ==============================================================================
# 3. SYSTEM NOISE & DEV TOOL LOGS
# ==============================================================================
# Diagnostic logs
*.log

# Personal planning notes
PLAN.md

# Editor and personal tool settings
.idea/
.vscode/
.claude/settings.local.json

# Operating system desktop metadata trackers
.DS_Store
Desktop.ini
```

### `BREAKDOWN.md`

````markdown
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
````

### `FOLDER_STRUCTURE.md`

````markdown
# Visionborn Project Directory Structure

```text
Visionborn/
├── configs/                  # YAML run parameters (loaded by src/utils/config.py)
│   ├── paths.yaml            # DB, images, indices, model weights & results paths
│   ├── camera.yaml           # Rectification size, OCR regions & USB / iPhone 16 capture settings
│   ├── benchmark.yaml        # Runtime, detector & identifier hyperparameters + corruption sweeps
│   ├── corruption.yaml       # Corruptions shared by 02b scenes & 03c crops (covering, sleeves, glare, lighting, camera)
│   ├── generate.yaml         # Synthetic dataset sizes, seeds & scene composition (02b scenes, 03c crops)
│   └── train.yaml            # 02c YOLO-OBB training: epochs, patience, batch, workers & augmentation
│
├── data/                     # Datasets & lookup artifacts (git-ignored except allCards.json & backgrounds/)
│   ├── allCards.json         # Raw LorcanaJSON card catalog (source for DB, tracked)
│   ├── images/               # Reference card scans, one folder per set (set1/, promo1/, ...)
│   ├── lorcana_cards.db      # SQLite 3 `cards` table (id, simple_name, image_path)
│   ├── indices/              # Precomputed lookup indices (scripts/02a_build_indices.py)
│   │   ├── phash_table.npz   # Card ids + 64-bit pHash bits + hash_size
│   │   ├── sift.pkl          # Per-card SIFT keypoints & descriptors (RANSAC verification)
│   │   ├── sift.faiss        # Global IVF index of all SIFT descriptors (shortlist voting)
│   │   ├── sift.ids.npy      # Card id for each row of sift.faiss
│   │   ├── orb.pkl           # Per-card ORB keypoints & descriptors (RANSAC verification)
│   │   ├── orb.faiss         # Global binary IVF index of all ORB descriptors
│   │   ├── orb.ids.npy       # Card id for each row of orb.faiss
│   │   ├── dinov3.faiss      # L2-normalized 384-d DINOv3 embeddings (exact inner product)
│   │   ├── dinov3.ids.npy    # Card id for each row of dinov3.faiss
│   │   ├── dinov3.meta.json  # Model, input size & embedding dim the index was built with
│   │   ├── radio.faiss       # L2-normalized 2304-d RADIO embeddings (exact inner product)
│   │   ├── radio.ids.npy     # Card id for each row of radio.faiss
│   │   └── radio.meta.json   # Model, input size & embedding dim the index was built with
│   ├── backgrounds/          # Optional card-free table / playmat photos for 02b's scenes
│   ├── generated_images/     # Synthetic datasets
│   │   ├── yolo_obb_dataset/ # 02b: train/, val/ & test/ (images + OBB labels), lorcana_obb.yaml, preview/
│   │   └── corrupted_cards/  # 03c: corrupted card crops + labels.csv, for identifier tests
│   └── eval_captures/        # Ground-truth tabletop video feeds (empty so far)
│       ├── usb_webcam_1080p/ # Recordings + ground-truth JSONs
│       └── iphone_16/        # Recordings + ground-truth JSONs
│
├── models/                   # Local model weights (git-ignored except the .onnx & .pt files)
│   ├── best.pt               # Lorcana YOLO26 OBB detector from 02c (paths.yaml yolo_obb_weights)
│   ├── det.onnx              # RapidOCR text detection model
│   ├── cls.onnx              # RapidOCR text angle classification model
│   ├── rec.onnx              # RapidOCR text recognition model
│   ├── dinov3/               # DINOv3 ViT-S/16 trading-card embedder (HF transformers, 384-d)
│   └── radio/                # NVlabs RADIOv2.5-B checkpoint + its remote-code modules
│
├── scripts/                  # CLI entry points (run in order)
│   ├── 01_ingest_catalog.py  # Parse allCards.json -> SQLite DB & download images/
│   ├── 02a_build_indices.py  # Precompute pHash, SIFT, ORB, DINOv3 & RADIO indices
│   ├── 02b_generate_detector_scenes.py # Synthetic Lorcana scenes -> YOLO-OBB train/val/test dataset
│   ├── 02c_train_yolo_obb.py # Train YOLO26 OBB on that dataset -> models/best.pt
│   ├── 03a_capture_video.py  # Record USB / iPhone 16 evaluation clips + ground truth (empty, optional)
│   ├── 03b_live_sandbox.py   # Live camera / still-image debugger for detectors & identifiers
│   ├── 03c_generate_corrupted_cards.py  # Corrupted card crops for identifier-only tests
│   ├── 04a_run_benchmark.py  # Benchmark identifiers (+ sweeps) and detector x identifier pipelines: startup, latency, accuracy, per-corruption Top-1
│   ├── 04b_measure_startup.py # Cold startup & RAM per model, each in a fresh process, repeated (CPU vs. GPU)
│   └── 05_generate_plots.py  # Charts from 04a & 04b: accuracy (Top-1/5), latency, sweeps, start-up, memory
│
├── src/                      # Core modular Python package
│   ├── __init__.py           # Sets the MPS fallback & fixes the macOS OpenMP clash before torch loads
│   ├── _openmp.py            # macOS only: make faiss-cpu share torch's libomp
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── config.py         # Loads configs/*.yaml & resolves paths.yaml entries
│   │   ├── device.py         # Auto-select CUDA vs. MPS/CPU
│   │   ├── db.py             # Read-only, in-memory SQLite catalog (id / name -> CardRecord)
│   │   ├── timer.py          # StageTimer: per-stage latency (ms) with GPU sync, median / p95 / fps
│   │   └── corruptions.py    # Corruptor: seeded camera damage for 02b / 03c & benchmark sweeps
│   │
│   ├── detection/            # Stage 1: Detection & rectification
│   │   ├── __init__.py
│   │   ├── base.py           # BaseDetector interface + shared corner ordering & perspective warp
│   │   ├── classical.py      # CLAHE -> Canny -> Contour filter -> Perspective warp
│   │   ├── occlusion.py      # Mask the top card out of the crop of a card it overlaps
│   │   └── yolo_obb.py       # YOLO-OBB inference + angle unskewing
│   │
│   ├── identification/       # Stage 2: Extraction & retrieval
│   │   ├── __init__.py
│   │   ├── base.py           # BaseIdentifier interface returning ranked Top-k IDs + scores
│   │   ├── ocr.py            # Name-banner crop -> RapidOCR -> Levenshtein (RapidFuzz) ranking
│   │   ├── phash.py          # DCT perceptual hash -> Hamming distance search
│   │   ├── features.py       # SIFT/ORB -> FAISS vote shortlist -> Ratio test -> RANSAC
│   │   └── foundation.py     # DINOv3 & NVlabs RADIO embeddings -> FAISS cosine search
│   │
│   └── evaluation/           # Benchmark harness & metrics
│       ├── __init__.py
│       ├── harness.py        # Loads 03c crops / 02b scenes, runs pipelines, logs raw rows; module builders
│       └── metrics.py        # Top-1/5 (id & name), confidence calibration, detector IoU / precision / recall, latency & GPU memory
│
├── tests/                    # Pytest unit tests (Section 6.3.4)
│   ├── images/               # Sample tabletop photos (test_1-3.jpg)
│   ├── conftest.py           # Imports src first so the MPS fallback is set before torch loads
│   ├── test_db.py            # Verify CardDatabase loading, lookups & read-only access
│   ├── test_device.py        # Verify CUDA -> MPS -> CPU selection, sync, cache clearing & hardware info
│   ├── test_homography.py    # Verify corner ordering & 4-point perspective unskewing
│   ├── test_classical.py     # Verify the classical contour detector on synthetic frames (no data needed)
│   ├── test_occlusion.py     # Verify which of two overlapping cards is on top & how the lower one is masked
│   ├── test_ocr_crops.py     # Verify title crop alignment per set & OCR accuracy
│   ├── test_ocr_text.py      # Verify OCR name cleaning, edit distance & ranking (RapidOCR stubbed)
│   ├── test_indices.py       # Verify Stage 2 indices align 1-to-1 with SQLite ids & fail cleanly when missing
│   ├── test_corruptions.py   # Verify synthetic degradation transforms
│   ├── test_synthetic.py     # Verify 02b's synthetic scenes & their OBB labels
│   ├── test_yolo_detector.py # Score yolo_obb on 02b's held-out test scenes (precision, recall, IoU)
│   ├── test_evaluation.py    # Verify StageTimer, metrics & harness rows with stand-in models
│   ├── test_phash.py         # pHash on the real index: 12 reference scans, scores, small & grayscale crops
│   ├── test_features.py      # SIFT / ORB on the real indices: Top-1, inliers, small & blank crops, exhaustive vs. shortlist
│   └── test_foundation.py    # DINOv3 / RADIO on the real weights: Top-1, cosine scores, batching, GPU vs. CPU
│
├── results/                  # Logged outputs (raw_logs/ & detector_runs/ git-ignored; the rest tracked)
│   ├── raw_logs/             # 04a / 04b raw per-card, per-frame & per-process rows, one folder per run
│   ├── summary_tables/       # 04a / 04b summary CSVs (Section 7.5), one folder per run
│   ├── figures/              # 05's charts, one folder per benchmark run
│   ├── detector_runs/        # YOLO-OBB training runs from 02c + cached pretrained checkpoint
│   └── test_ocr_crops/       # name_crops.png montage saved by test_ocr_crops.py
│
├── .gitignore                # Excludes .venv, caches, *.db, data/ (but allCards.json & backgrounds/),
│                             # models/ (but *.onnx & *.pt), bulky results
├── BREAKDOWN.md              # Per-pipeline walkthrough, artifacts & measured speed/accuracy
├── FOLDER_STRUCTURE.md       # This file
├── FULL_PROJECT.md           # Every tracked text file in one document (generated from `git ls-files`)
├── PROJECT_DIAGRAM.png       # First architecture diagram (out of date)
├── PROJECT_DIAGRAM_2.png     # Current architecture diagram
├── PROMPT_BENCHMARK.md       # Steps for a full benchmark run + doc refresh
├── SUMMARY.md                # Key results of the latest benchmark run
├── PLAN.md                   # Personal planning notes (git-ignored)
├── pyproject.toml            # Package metadata, dependencies (Python >= 3.14), dev group,
│                             # uv CUDA torch index (Windows), pytest & ruff config
├── uv.lock                   # Exact versions for every platform (commit it; `uv sync` installs from it)
└── README.md                 # Project description & uv setup
```
````

### `PROMPT_BENCHMARK.md`

```markdown
# Benchmark run prompt

Run the Visionborn benchmark in order. Don't stop to ask unless something fails.

1. Run `uv run python scripts/04a_run_benchmark.py` in the background and wait for it to finish (about 4 h).
2. Then run `uv run python scripts/04b_measure_startup.py` (about 15 min). Don't run it at the same time as 04a.
3. Then run `uv run python scripts/05_generate_plots.py`.
4. Write a brief summary of the key results to `SUMMARY.md` in the repo root: identifiers.csv, pipelines.csv, exhaustive.csv, startup_cold_summary.csv, the run names and folders, and anything that failed. Keep tool calls and chat output short; the details go in `SUMMARY.md`.
5. Update the docs with the new results and the current code:
   - `BREAKDOWN.md`: replace the 2026-12-08 run's numbers with the new run's, fill in §7.7 (cold startup and RAM) from 04b, and add the new findings (exhaustive vs shortlist, shortlist recall, Top-5, error bars). Edit only the sections that change.
   - `FOLDER_STRUCTURE.md`: make it match the files in the repo.
   - `FULL_PROJECT.md`: regenerate it with a script from the git-tracked files (`git ls-files`), in the same format as now: a folder tree in a code block, then one `### \`path\`` section per file with a language-tagged code block. Skip binary files, `uv.lock` and `FULL_PROJECT.md` itself. Don't read the files into the conversation; the script writes the file directly.
6. Draw a new project diagram, `PROJECT_DIAGRAM_2.png` in the repo root, in the style of the existing `PROJECT_DIAGRAM.png`. Do not overwrite or change `PROJECT_DIAGRAM.png`. Open it once at the start and match its look (colours, spacing, fonts, arrow style); it's out of date, so take the boxes and arrows from the lists below, not from the image.
   - Use matplotlib (Graphviz isn't installed; don't install anything). Put the drawing script in the session scratchpad, not the repo.
   - Style, as in the original: pale lavender background; rounded, softly shaded groups, each with a small uppercase spaced-out label in its top-left corner; inside them, white rounded boxes with a bold module name on the first line and its file name in monospace underneath; thin purple elbow (right-angle) arrows with short monospace labels; a round "Webcam Player" node at the top.
   - Groups and boxes, from the current code (check `FOLDER_STRUCTURE.md`):
     - Data preparation (pink): `01_ingest_catalog.py`, `02a_build_indices.py`, `02b_generate_detector_scenes.py`, `02c_train_yolo_obb.py`, `03c_generate_corrupted_cards.py`, and `03a_capture_video.py` as a dashed, grayed "planned" box (the file is empty for now).
     - Stage 1 detection (blue): `classical.py`, `yolo_obb.py`, `occlusion.py`, the detector contract `base.py`.
     - Stage 2 identification (peach): `phash.py`, `ocr.py`, `foundation.py`, `features.py`, the identifier contract `base.py`.
     - Evaluation benchmark (green): `03b_live_sandbox.py`, `04a_run_benchmark.py`, `04b_measure_startup.py`, `05_generate_plots.py`, `harness.py`, `metrics.py`.
     - Shared runtime (lavender): `timer.py`, `corruptions.py`, `db.py`, `device.py`, `config.py`.
   - Arrows, labelled with what happens: the player plays with the webcam into 03b; 03b and 04a use the harness; the harness runs the detectors and identifiers; 04a scores with metrics; 05 draws charts from 04a's and 04b's tables; 04b measures each model's cold start; detectors and identifiers implement their contract; 01 creates the catalog, 02a builds indices, 02b generates scenes, 02c trains YOLO-OBB on them, 03c degrades crops, 03a (planned, dashed arrow) records real evaluation clips; modules use the catalog, device selection and config.
   - Keep it readable: place the groups so arrows cross as little as possible, and leave space for labels. Render it at about 300 dpi, look at it once, fix overlapping text or arrows, and stop after at most two rounds of fixes.
```

### `pyproject.toml`

```toml
[build-system]
requires = ["setuptools>=68.0"]
build-backend = "setuptools.build_meta"

[project]
name = "Visionborn"
version = "0.1.0"
description = "Offline empirical computer vision benchmark for Disney Lorcana card detection and identification."
readme = "README.md"
# Minimum versions below are the first with Python 3.14 wheels for Windows x64 and macOS arm64
requires-python = ">=3.14"
# Install with `uv sync` (see README). torch/torchvision come from the CUDA index on Windows
# via [tool.uv.sources] below; macOS gets the standard PyPI wheels, which include MPS.
dependencies = [
    # Core vision
    "numpy>=2.3.2",
    "opencv-python>=4.10.0",
    "pillow>=11.3.0",
    "pyyaml>=6.0.3",
    # Stage 1: YOLO-OBB detector
    "ultralytics>=8.3.0",
    # Stage 2: identifiers
    "rapidocr>=3.0.0",
    "onnxruntime>=1.24.1",
    "rapidfuzz>=3.14.0",
    "imagehash>=4.3.1",
    "faiss-cpu>=1.12.0",
    "torch>=2.9.0",
    "torchvision>=0.24.0",
    "transformers>=4.46.0",
    "timm>=1.0.11",
    "einops>=0.8.0",
    "safetensors>=0.5.0",
    "huggingface-hub>=0.26.0",
    # Catalog ingestion (scripts/01_ingest_catalog.py)
    "requests>=2.32.0",
    "tqdm>=4.66.0",
    # Evaluation & plots
    "pandas>=2.3.3",
    "scipy>=1.16.1",
    "matplotlib>=3.10.5",
    "psutil>=7.2.2",
]

# Installed by `uv sync` by default; skip with `uv sync --no-dev`
[dependency-groups]
dev = [
    "pytest>=8.3.0",
    "ruff>=0.17.7",
]

# Windows: CUDA torch builds. torch 2.15 is only published for cu132 (cu126/cu130 stop at
# torch 2.14; cu124 and older have no Python 3.14 builds). Other platforms use PyPI.
[tool.uv.sources]
torch = { index = "pytorch-cu132", marker = "sys_platform == 'win32'" }
torchvision = { index = "pytorch-cu132", marker = "sys_platform == 'win32'" }

[[tool.uv.index]]
name = "pytorch-cu132"
url = "https://download.pytorch.org/whl/cu132"
explicit = true

[tool.setuptools.packages.find]
where = ["."]
include = ["src*"]

[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
addopts = "-v"

# `uv run ruff check` (dev group). Bugs and dead code only, not house style: lines may run past
# 100 where splitting would hurt, and typing.Dict / List are still accepted alongside dict / list.
[tool.ruff]
line-length = 100
target-version = "py314"
extend-exclude = ["models/radio"]  # NVlabs' remote-code modules, shipped as downloaded

[tool.ruff.lint]
select = ["E", "W", "F", "I", "B"]
# E501 long lines; E731 lambdas in tests; E741 `l` is the LAB lightness channel;
# B905 zip(strict=) everywhere would be churn, not a fix
ignore = ["E501", "E731", "E741", "B905"]

[tool.ruff.lint.isort]
known-first-party = ["src"]
```

### `README.md`

````markdown
# Visionborn

Visionborn is a Computer Vision assisted tool for identifying Lorcana cards during webcam gameplay.

## Setup

Requires [uv](https://docs.astral.sh/uv/) (Windows: `winget install astral-sh.uv`, macOS: `brew install uv`).

```sh
uv python install 3.14   # only if Python 3.14 isn't installed yet
uv sync                  # creates .venv and installs everything from uv.lock (incl. pytest, ruff)
```

The same command works on both machines:

- **Windows + NVIDIA:** torch/torchvision come from the PyTorch `cu132` index (set in `pyproject.toml` under `[tool.uv.sources]`).
- **macOS (Apple Silicon):** torch comes from PyPI, which includes MPS acceleration.

Check the GPU build with `uv run python -c "import torch; print(torch.cuda.is_available())"`.

Run things with `uv run` (e.g. `uv run python scripts/02a_build_indices.py`, `uv run pytest`) or activate `.venv` as usual. Add dependencies with `uv add <package>` rather than `pip install`, since `uv sync` removes packages that aren't in `pyproject.toml`.

Lint with `uv run ruff check .` (`--fix` for import order and unused imports). The rules live in `pyproject.toml` under `[tool.ruff]`; in files that must import `src` before anything else, a `# isort: split` line keeps it there.
````

### `configs/benchmark.yaml`

```yaml
# Hardware & runtime profiling settings
runtime:
  device: "auto"                   # "auto" selects "cuda" (Windows) or "mps"/"cpu" (M4 Mac)
  use_fp16: true                   # Enabled automatically on CUDA; falls back to FP32 on MPS/CPU
  warmup_frames: 50                # Untimed frames to warm GPU caches before logging ms
  top_k: [1, 5]                    # Metrics evaluated at Top-1 and Top-5

# Scoring of the detector + identifier pipelines (04a's pipelines.csv)
evaluation:
  card_height_bands_px: [150, 190, 300]  # band edges for accuracy by card height in the frame: <150, 150-190, 190-300, 300+

# Detection hyperparameters
detectors:
  mask_overlaps: true             # Fill the parts of a card's crop that another detected card lies on top of
  classical:
    clahe_clip_limit: 2.0
    canny_thresholds: [50, 150]
    min_contour_area_ratio: 0.01   # Minimum card area relative to frame size (cards on a full table are ~1.5-3%)
    aspect_ratio_tolerance: 0.15
  yolo_obb:
    conf_threshold: 0.50
    iou_threshold: 0.70
    imgsz: 640

# Identification hyperparameters
identifiers:
  ocr:
    max_edit_distance: 5           # Max Levenshtein edits for a confident name match
  phash:
    hash_size: 8                   # 8x8 DCT = 64-bit integer fingerprint
    max_hamming_distance: 14
  # Shared by the "sift" and "orb" identifiers (src/identification/features.py): pick
  # candidate cards (a shortlist by global descriptor votes, or every card), then verify each
  # with Lowe's ratio test + RANSAC homography
  features:
    search: shortlist              # shortlist (FAISS votes, fast) or exhaustive (every card, needs only the .pkl)
    max_keypoints: 500
    lowe_ratio: 0.75
    ransac_reproj_thresh: 5.0
    min_inliers: 8                 # RANSAC inliers for a card to count as matched
    shortlist_size: 10             # top-voted cards verified with RANSAC per query
    index_nlist: 4096              # IVF clusters in the global descriptor index (set at build time)
    index_nprobe: 2                # clusters searched per query descriptor (2 matched 8 for accuracy, 10x faster)
  # Shared by the "dinov3" and "radio" identifiers (src/identification/foundation.py): one
  # global embedding per card, ranked by cosine similarity against a FAISS index
  foundation:
    batch_size: 1                  # 1 for real-time single-frame latency profiling
    build_batch_size: 16           # crops per forward pass when 02a_build_indices.py embeds the catalog
    # Per-model input size the rectified crop is resized to. Embedding size comes from each
    # model (DINOv3 ViT-S/16: 384-d CLS token; RADIOv2.5-B: concatenated teacher summaries)
    dinov3:
      input_width: 224             # the card-tuned checkpoint was trained on square 224x224 inputs
      input_height: 224
      min_similarity: 0.80         # Top-1 cosine needed to count as confident
    radio:
      input_width: 320             # multiples of 16 (RADIO's patch size) at the card's 0.716 aspect
      input_height: 448
      min_similarity: 0.80

# Visual degradation sweep levels (Section 6.4.4)
corruption_sweeps:
  gaussian_blur_kernels: [0, 3, 7, 11, 15]       # 0 = uncorrupted baseline
  perspective_tilt_degrees: [0, 10, 15, 25, 35]  # Simulated camera angle
  glare_opacity_levels: [0.0, 0.2, 0.4, 0.6]     # Synthetic gloss sleeve reflection
  occlusion_ratios: [0.0, 0.1, 0.2, 0.3]         # Overlapping card edge masks
```

### `configs/camera.yaml`

```yaml
# Standardized output dimensions after perspective rectification
rectification:
  card_aspect_ratio: 0.7159        # 63mm width / 88mm height
  target_width: 360                # Upright crop width in pixels
  target_height: 503               # Upright crop height in pixels

# Normalized bounding boxes [x_min, y_min, x_max, y_max] for Rule-Based OCR, tuned on the
# reference scans. Locations are printed sideways, so once upright (landscape) they get their own.
ocr_regions:
  title_box: [0.02, 0.535, 0.98, 0.635]               # Name & version banner (full width: actions/items center it)
  collector_id_box: [0.0, 0.945, 0.30, 1.0]           # Bottom-left collector number
  location_title_box: [0.13, 0.50, 0.87, 0.635]       # Centered between the two stat shields
  location_collector_id_box: [0.0, 0.89, 0.27, 0.985]

# Capture devices (for 03a_capture_video.py & 03b_live_sandbox.py)
devices:
  usb_webcam_1080p:
    device_index: 0                # OpenCV VideoCapture index
    resolution: [1920, 1080]
    target_fps: 30
    autofocus: false

  iphone_16:
    stream_mode: "continuity"      # "continuity" (macOS) or "rtsp" / "usb"
    device_index: 1
    resolution: [1920, 1080]       # Or [3840, 2160] for 4K testing
    target_fps: 60
```

### `configs/corruption.yaml`

```yaml
# Image corruptions, shared by both synthetic datasets (src/utils/corruptions.py):
#   scripts/02b_generate_detector_scenes.py   whole tabletop scenes, for the detector
#   scripts/03c_generate_corrupted_cards.py   single rectified card crops, for the identifiers
# Ranges are [low, high], drawn uniformly. A probability of 0 turns a corruption off.

# Covering: other cards, hands, dice, tokens
max_covered_fraction: 0.55   # most of a card that may be hidden (03c draws each cover from [0, this])
occluder_probability: 0.3    # 02b: scenes with hands / dice / tokens over cards; 03c: crops partly covered

# On the card
card_contrast: [0.82, 1.18]  # each card's own brightness / contrast (print, sleeve, angle to the light)
card_brightness: [-22, 22]
sleeve_probability: 0.40     # cards in a coloured sleeve, seen as a rim of colour around the card
sleeve_scale: [1.025, 1.05]  # sleeve outline / card outline
sleeve_opacity: [0.6, 1.0]   # how solid the sleeve's colour looks
glare_probability: 0.45      # cards with a sleeve / foil glare streak
glare_opacity: [0.25, 0.65]  # how far the streak's core is pushed toward white
shadow_probability: 0.25     # a soft cast shadow (hand, phone, head) across the image
shadow_strength: [0.2, 0.5]  # light removed at the shadow's core

# Detector error, 03c only: a crop is the detector's output, a 02b scene is its input
crop_jitter: 0.02            # largest corner misplacement, as a fraction of card width / height
tilt_probability: 0.3        # crops with a tilt the rectification did not remove
tilt_degrees: [5.0, 30.0]

# Lighting (always applied)
lighting_gain: [0.65, 1.25]
lighting_slope: 0.2          # max gain change from centre to each edge
white_balance: 0.1           # max per-channel gain change

# Camera
low_resolution_probability: 0.35
low_resolution_scale: [0.45, 0.80]
blur_probability: 0.4
blur_sigma: [0.3, 1.2]       # per 640 px of the image's long side
motion_blur_probability: 0.15
motion_blur_lengths: [3, 5, 7]   # px, one picked at random
noise_sigma: [2.0, 9.0]      # always applied
jpeg_probability: 0.6
jpeg_quality: [65, 95]
```

### `configs/generate.yaml`

```yaml
# Synthetic dataset generation settings

# scripts/02b_generate_detector_scenes.py: YOLO-OBB training scenes
detector_scenes:
  train_count: 7000    # 02c trains on these
  val_count: 1500      # 02c picks best.pt on these
  test_count: 1500     # held out: tests/test_yolo_detector.py scores on these
  # Scene i of a split is seeded from (split seed, i), so any scene can be reproduced alone.
  # Each split needs its own seed, or val / test would repeat the first train scenes.
  split_seeds:
    train: 101
    val: 202
    test: 303
  format: jpg          # jpg or png
  quality: 95          # JPEG quality of the saved files
  # Scene composition (corruptions and covering: configs/corruption.yaml detector_scenes)
  imgsz: 1024                        # long side of each scene; the short side follows a random aspect
  max_cards: 20                      # each scene has 1 to this many cards
  card_aspect: 0.7159                # card width / height (63 mm / 88 mm)
  corner_radius_ratio: 0.042         # of card width: Lorcana's die-cut corner
  overlap_layout_probability: 0.5    # game-like rows / stacks / fanned hands instead of a scatter
  camera_view_probability: 0.6       # shared tilted-camera projection
  empty_scene_probability: 0.05      # card-free scenes, to learn what is not a card
  photo_background_probability: 0.5  # a background photo as is; the rest are synthetic

# scripts/03c_generate_corrupted_cards.py (corruptions: configs/corruption.yaml)
corrupted_cards:
  count: 2000          # crops to generate; cards are drawn with replacement
  seed: 404            # picks the cards and seeds every crop
  format: jpg          # jpg or png
  quality: 95          # JPEG quality of the saved files
  table_color: [10, 90]  # per-channel range of the table around each card (seen past crop_jitter)
```

### `configs/paths.yaml`

```yaml
# Canonical data & SQLite database
database:
  raw_catalog_json: "data/allCards.json"
  sqlite_path: "data/lorcana_cards.db"
  reference_images_dir: "data/images"
  indices_dir: "data/indices"

# Precomputed lookup index filenames, inside database.indices_dir (scripts/02a_build_indices.py)
indices:
  phash: "phash_table.npz"
  sift: "sift.pkl"                 # per-card keypoints & descriptors (RANSAC verification)
  sift_faiss: "sift.faiss"         # global descriptor index (shortlist) + sift.ids.npy
  orb: "orb.pkl"
  orb_faiss: "orb.faiss"           # + orb.ids.npy
  dinov3: "dinov3.faiss"
  radio: "radio.faiss"

# Local predownloaded model weights
models:
  yolo_obb_weights: "models/best.pt"   # Lorcana YOLO26 OBB detector, written by scripts/02c_train_yolo_obb.py
  rapidocr:
    det_model_path: "models/det.onnx"
    cls_model_path: "models/cls.onnx"
    rec_model_path: "models/rec.onnx"
  dinov3_dir: "models/dinov3"
  radio_dir: "models/radio"

# YOLO26 OBB detector training on synthetic Lorcana scenes (scripts/02b & 02c)
detector_training:
  backgrounds_dir: "data/backgrounds"              # card-free table / playmat photos (optional)
  dataset_dir: "data/generated_images/yolo_obb_dataset"   # train/, val/, test/, lorcana_obb.yaml
  runs_dir: "results/detector_runs"               # 02c run folders + cached pretrained checkpoint
  base_model: "yolo26n-obb.pt"                    # pretrained start point; downloaded once into runs_dir

# Corrupted single-card crops for testing identifiers alone (scripts/03c_generate_corrupted_cards.py)
identification_testing:
  corrupted_cards_dir: "data/generated_images/corrupted_cards"   # <index>.jpg + labels.csv

# Evaluation datasets & output logs
evaluation:
  usb_captures_dir: "data/eval_captures/usb_webcam_1080p"
  iphone_captures_dir: "data/eval_captures/iphone_16"
  raw_logs_dir: "results/raw_logs"
  summary_tables_dir: "results/summary_tables"
  figures_dir: "results/figures"
```

### `configs/train.yaml`

```yaml
# Model training settings

# scripts/02c_train_yolo_obb.py: YOLO26 OBB card detector. Command-line flags override these
# for one run; the training size is benchmark.yaml detectors.yolo_obb.imgsz, the size the
# detector runs at.
yolo_obb:
  epochs: 30           # most passes over the train scenes
  patience: 8          # stop early after this many epochs without a better val score (0 = never)
  batch: 16            # -1 = CUDA auto-batch
  workers: 4           # data-loading workers
  name: lorcana_yolo26 # run folder in paths.yaml detector_training.runs_dir
  # Ultralytics augmentation, passed straight to train(). Mosaic / mixup are off because every
  # scene already holds up to 20 overlapping cards; flips are off because a mirrored card isn't real.
  augment:
    mosaic: 0.0
    mixup: 0.0
    fliplr: 0.0
    flipud: 0.0
    degrees: 15.0      # random rotation, +/- degrees
    scale: 0.25        # random zoom, +/- fraction
    hsv_v: 0.25        # random brightness, +/- fraction
```

### `results/summary_tables/20261208_160447/corruptions.csv`

```csv
identifier,corruption,n_with,n_without,top1_with,top1_without,raw_diff,adjusted_effect,odds_ratio,name_top1_with,name_top1_without
dinov3,(none),30,,1.0,,,,,1.0,
dinov3,blur,784,1216,0.8992346938775511,0.8832236842105263,0.016011009667024734,0.01722938972490532,1.2028916624101764,0.9630102040816326,0.96875
dinov3,glare,886,1114,0.8758465011286681,0.900359066427289,-0.024512565298620892,-0.02434601481718326,0.7749798936629801,0.9582392776523702,0.9730700179533214
dinov3,jpeg,1173,827,0.8840579710144928,0.8972188633615478,-0.013160892347054975,-0.010713964524680715,0.8922325254118948,0.9633418584825234,0.9709794437726723
dinov3,low_resolution,721,1279,0.8793342579750347,0.8952306489444879,-0.015896390969453167,-0.01730794856196755,0.8356036777119916,0.970873786407767,0.9640344018764659
dinov3,motion_blur,311,1689,0.8778135048231511,0.8916518650088809,-0.013838360185729814,-0.017866803705149755,0.8348884433278843,0.9678456591639871,0.9662522202486679
dinov3,occlusion_black,302,1698,0.8178807947019867,0.9022379269729093,-0.08435713227092256,-0.12008740975600647,0.3671204815663807,0.9172185430463576,0.9752650176678446
dinov3,occlusion_solid,315,1685,0.8031746031746032,0.9056379821958457,-0.10246337902124247,-0.14064007033089718,0.3193995453916351,0.8666666666666667,0.9851632047477745
dinov3,shadow,477,1523,0.8616352201257862,0.8982271831910703,-0.03659196306528412,-0.0371346154974498,0.6929632214384862,0.9517819706498952,0.9711096520026264
dinov3,sleeve,776,1224,0.8917525773195877,0.8880718954248366,0.0036806818947511255,0.0051158574799741495,1.055767759073393,0.9677835051546392,0.9656862745098039
dinov3,tilt,613,1387,0.8792822185970636,0.8940158615717375,-0.014733642974673944,-0.018756407835670244,0.82457170271477,0.9543230016313213,0.9718817591925017
dinov3_cpu,(none),30,,1.0,,,,,1.0,
dinov3_cpu,blur,784,1216,0.8992346938775511,0.8832236842105263,0.016011009667024734,0.01722938972490532,1.2028916624101764,0.9630102040816326,0.96875
dinov3_cpu,glare,886,1114,0.8758465011286681,0.900359066427289,-0.024512565298620892,-0.02434601481718326,0.7749798936629801,0.9582392776523702,0.9730700179533214
dinov3_cpu,jpeg,1173,827,0.8840579710144928,0.8972188633615478,-0.013160892347054975,-0.010713964524680715,0.8922325254118948,0.9633418584825234,0.9709794437726723
dinov3_cpu,low_resolution,721,1279,0.8793342579750347,0.8952306489444879,-0.015896390969453167,-0.01730794856196755,0.8356036777119916,0.970873786407767,0.9640344018764659
dinov3_cpu,motion_blur,311,1689,0.8778135048231511,0.8916518650088809,-0.013838360185729814,-0.017866803705149755,0.8348884433278843,0.9678456591639871,0.9662522202486679
dinov3_cpu,occlusion_black,302,1698,0.8178807947019867,0.9022379269729093,-0.08435713227092256,-0.12008740975600647,0.3671204815663807,0.9172185430463576,0.9752650176678446
dinov3_cpu,occlusion_solid,315,1685,0.8031746031746032,0.9056379821958457,-0.10246337902124247,-0.14064007033089718,0.3193995453916351,0.8666666666666667,0.9851632047477745
dinov3_cpu,shadow,477,1523,0.8616352201257862,0.8982271831910703,-0.03659196306528412,-0.0371346154974498,0.6929632214384862,0.9517819706498952,0.9711096520026264
dinov3_cpu,sleeve,776,1224,0.8917525773195877,0.8880718954248366,0.0036806818947511255,0.0051158574799741495,1.055767759073393,0.9677835051546392,0.9656862745098039
dinov3_cpu,tilt,613,1387,0.8792822185970636,0.8940158615717375,-0.014733642974673944,-0.018756407835670244,0.82457170271477,0.9543230016313213,0.9718817591925017
ocr,(none),30,,0.8,,,,,0.9333333333333333,
ocr,blur,784,1216,0.5727040816326531,0.6307565789473685,-0.0580524973147154,-0.05862661862200449,0.7717472705974875,0.7181122448979592,0.7796052631578947
ocr,glare,886,1114,0.6027088036117382,0.6122082585278277,-0.0094994549160895,-0.007925066487449298,0.96534756563711,0.7471783295711061,0.7621184919210053
ocr,jpeg,1173,827,0.5959079283887468,0.6251511487303507,-0.02924322034160387,-0.027676689299697486,0.8838908814720254,0.7468030690537084,0.7678355501813785
ocr,low_resolution,721,1279,0.5492371705963939,0.6411258795934324,-0.09188870899703849,-0.0996728981360744,0.6460325370046298,0.6685159500693482,0.8045347928068803
ocr,motion_blur,311,1689,0.43086816720257237,0.640615748963884,-0.20974758176131159,-0.2145040954051525,0.40339715607966425,0.5048231511254019,0.8016577856719953
ocr,occlusion_black,302,1698,0.5132450331125827,0.6248527679623086,-0.11160773484972586,-0.13772322819739763,0.55247639450213,0.5993377483443708,0.7832744405182568
ocr,occlusion_solid,315,1685,0.5015873015873016,0.627893175074184,-0.12630587348688238,-0.15862700536916913,0.5059205242924564,0.5968253968253968,0.7851632047477745
ocr,shadow,477,1523,0.59958071278826,0.6106369008535785,-0.011056188065318495,-0.014139228959564867,0.9391829043702641,0.7421383647798742,0.7596848325673013
ocr,sleeve,776,1224,0.6069587628865979,0.6086601307189542,-0.0017013678323563042,7.492269427668498e-05,1.0003336215783891,0.7538659793814433,0.7565359477124183
ocr,tilt,613,1387,0.601957585644372,0.6106705118961788,-0.008712926251806863,-0.01588145144313914,0.9319095377943465,0.734094616639478,0.7649603460706561
orb,(none),30,,1.0,,,,,1.0,
orb,blur,784,1216,0.9528061224489796,0.9391447368421053,0.013661385606874243,0.013336242639202113,1.3014366633345664,0.9961734693877551,0.9925986842105263
orb,glare,886,1114,0.9413092550790068,0.9470377019748654,-0.005728446895858608,-0.00554608423829667,0.8994605773777284,0.989841986455982,0.9973070017953322
orb,jpeg,1173,827,0.9369138959931799,0.9552599758162031,-0.018346079823023276,-0.01799879766096755,0.6993927508797755,0.9931798806479113,0.9951632406287787
orb,low_resolution,721,1279,0.9389736477115118,0.947615324472244,-0.008641676760732131,-0.00850244074519645,0.8519406514657109,0.9930651872399445,0.9945269741985927
orb,motion_blur,311,1689,0.9581993569131833,0.9419775014801658,0.016221855433017462,0.015815252620369157,1.4008270950263002,0.9871382636655949,0.9952634695085849
orb,occlusion_black,302,1698,0.9337748344370861,0.9464075382803298,-0.012632703843243664,-0.017074719356605983,0.7414687951467491,0.9768211920529801,0.997055359246172
orb,occlusion_solid,315,1685,0.9301587301587302,0.9471810089020771,-0.01702227874334694,-0.020783238917107795,0.6986592693493042,0.9841269841269841,0.9958456973293769
orb,shadow,477,1523,0.9308176100628931,0.9487852921864741,-0.01796768212358102,-0.017027730672499842,0.7364701824422961,0.9958071278825996,0.9934340118187788
orb,sleeve,776,1224,0.9432989690721649,0.9452614379084967,-0.0019624688363317766,-0.001709753842070718,0.9678150130603412,0.9896907216494846,0.9967320261437909
orb,tilt,613,1387,0.9445350734094616,0.9444844989185291,5.057449093248678e-05,-0.0013191458069047148,0.9751053365829466,0.9902120717781403,0.9956741167988464
phash,(none),30,,0.8666666666666667,,,,,0.9,
phash,blur,784,1216,0.5918367346938775,0.5896381578947368,0.0021985767991407057,0.014724643414817514,1.0906015598726526,0.639030612244898,0.631578947368421
phash,glare,886,1114,0.5214446952595937,0.6454219030520646,-0.1239772077924709,-0.12054274370717757,0.496416869418109,0.5609480812641083,0.6929982046678635
phash,jpeg,1173,827,0.587382779198636,0.5949214026602176,-0.007538623461581628,0.006723838578726011,1.0402850417267422,0.6308610400682012,0.6396614268440145
phash,low_resolution,721,1279,0.5936199722607489,0.5887412040656763,0.0048787681950726025,-0.00395426270977337,0.9770429006693985,0.6421636615811374,0.6301798279906177
phash,motion_blur,311,1689,0.5916398713826366,0.5902901124925992,0.0013497588900374113,-0.008408584761848982,0.9519352786275923,0.6302250803858521,0.635287152161042
phash,occlusion_black,302,1698,0.17880794701986755,0.6637220259128387,-0.4849140788929711,-0.5216777281107029,0.06259232835943482,0.17880794701986755,0.715547703180212
phash,occlusion_solid,315,1685,0.23492063492063492,0.656973293768546,-0.42205265884791104,-0.47454787852073244,0.08510637419540164,0.25396825396825395,0.7056379821958457
phash,shadow,477,1523,0.5073375262054507,0.6165462902166776,-0.10920876401122692,-0.10843701544891347,0.5394536308985343,0.549266247379455,0.6611950098489823
phash,sleeve,776,1224,0.5798969072164949,0.5972222222222222,-0.017325315005727315,-0.009999755201765777,0.9430110597439506,0.6288659793814433,0.6380718954248366
phash,tilt,613,1387,0.5905383360522023,0.5904830569574622,5.5279094740123824e-05,-0.0040773001356607585,0.976344882594024,0.636215334420881,0.6337418889689979
radio,(none),30,,0.9333333333333333,,,,,1.0,
radio,blur,784,1216,0.8443877551020408,0.8585526315789473,-0.014164876476906563,-0.012765237162046366,0.9013760417031763,0.9591836734693877,0.9498355263157895
radio,glare,886,1114,0.8555304740406321,0.8509874326750448,0.004543041365587253,0.0049424009584268114,1.0413926598690495,0.95372460496614,0.9533213644524237
radio,jpeg,1173,827,0.8388746803069054,0.8730350665054414,-0.03416038619853601,-0.032026769567479775,0.7657551973708591,0.9403239556692242,0.9721886336154776
radio,low_resolution,721,1279,0.8460471567267683,0.8569194683346364,-0.010872311607868057,-0.014775927409885663,0.8871570925622289,0.9431345353675451,0.9593432369038312
radio,motion_blur,311,1689,0.8520900321543409,0.8531675547661338,-0.001077522611792947,-0.0041877016113688265,0.9665284513918976,0.932475884244373,0.9573712255772646
radio,occlusion_black,302,1698,0.7947019867549668,0.8633686690223793,-0.06866668226741246,-0.10038585621572085,0.49418875937331047,0.8807947019867549,0.9664310954063604
radio,occlusion_solid,315,1685,0.7555555555555555,0.8712166172106824,-0.1156610616551269,-0.14145905611811554,0.38859298124669883,0.8380952380952381,0.9750741839762611
radio,shadow,477,1523,0.8385744234800838,0.8575180564674983,-0.018943632987414527,-0.01988298890853599,0.8534149823020563,0.949685534591195,0.9546946815495733
radio,sleeve,776,1224,0.8466494845360825,0.8570261437908496,-0.010376659254767162,-0.008945735588142937,0.9296866642832515,0.9497422680412371,0.9558823529411765
radio,tilt,613,1387,0.8466557911908646,0.855803893294881,-0.009148102104016398,-0.01229596475927255,0.9053219354238241,0.9429037520391517,0.9581831290555155
radio_cpu,(none),30,,0.9333333333333333,,,,,1.0,
radio_cpu,blur,784,1216,0.8456632653061225,0.859375,-0.013711734693877542,-0.012293157927385405,0.904229860577538,0.9591836734693877,0.9498355263157895
radio_cpu,glare,886,1114,0.8566591422121896,0.8518850987432675,0.0047740434689221845,0.005150694170668082,1.0434675987197062,0.95372460496614,0.9533213644524237
radio_cpu,jpeg,1173,827,0.8397271952259164,0.8742442563482467,-0.03451706112233022,-0.032355837954415816,0.7622330278668128,0.9403239556692242,0.9721886336154776
radio_cpu,low_resolution,721,1279,0.8474341192787794,0.8577013291634089,-0.01026720988462948,-0.014172564578817179,0.8907961603573824,0.9431345353675451,0.9593432369038312
radio_cpu,motion_blur,311,1689,0.8520900321543409,0.8543516873889876,-0.00226165523464672,-0.005474065748900622,0.9562987453504237,0.932475884244373,0.9573712255772646
radio_cpu,occlusion_black,302,1698,0.7947019867549668,0.8645465253239105,-0.06984453856894368,-0.10199146906209577,0.48740900221843453,0.8807947019867549,0.9664310954063604
radio_cpu,occlusion_solid,315,1685,0.7555555555555555,0.8724035608308606,-0.11684800527530503,-0.14336920312335996,0.3825212603154625,0.8380952380952381,0.9750741839762611
radio_cpu,shadow,477,1523,0.8385744234800838,0.8588312541037426,-0.020256830623658795,-0.021330168581386217,0.8429903974050028,0.949685534591195,0.9546946815495733
radio_cpu,sleeve,776,1224,0.8479381443298969,0.8578431372549019,-0.009904992925005018,-0.008358087423407793,0.9337118401952522,0.9497422680412371,0.9558823529411765
radio_cpu,tilt,613,1387,0.8466557911908646,0.8572458543619322,-0.010590063171067587,-0.013844592186385632,0.8935629720394416,0.9429037520391517,0.9581831290555155
sift,(none),30,,1.0,,,,,1.0,
sift,blur,784,1216,0.9732142857142857,0.9786184210526315,-0.005404135338345828,-0.005298551299124865,0.7952746747250431,0.9974489795918368,0.9983552631578947
sift,glare,886,1114,0.9785553047404063,0.9748653500897666,0.003689954650639704,0.0035375210358125674,1.1706033173602342,0.9988713318284425,0.9973070017953322
sift,jpeg,1173,827,0.9744245524296675,0.9794437726723095,-0.0050192202426420085,-0.004893267364774102,0.802289789947098,0.9974424552429667,0.9987908101571947
sift,low_resolution,721,1279,0.9764216366158114,0.9765441751368257,-0.00012253852101429263,-0.001200011713683732,0.9488392057336053,0.9958391123439667,0.9992181391712275
sift,motion_blur,311,1689,0.9646302250803859,0.9786856127886323,-0.014055387708246436,-0.01540769543735049,0.5658438695832424,0.9935691318327974,0.9988158673771462
sift,occlusion_black,302,1698,0.9801324503311258,0.9758539458186102,0.004278504512515657,0.0014219618334909208,1.0661502795461677,0.9933774834437086,0.9988221436984688
sift,occlusion_solid,315,1685,0.9555555555555556,0.9804154302670623,-0.024859874711506746,-0.026756545984363483,0.40573140697178545,0.9936507936507937,0.998813056379822
sift,shadow,477,1523,0.9790356394129979,0.9757058437294813,0.0033297956835165454,0.002273135524645107,1.1083386717412296,1.0,0.9973736047275115
sift,sleeve,776,1224,0.9664948453608248,0.9828431372549019,-0.01634829189407716,-0.016021195488607663,0.5069798366168174,0.9961340206185567,0.9991830065359477
sift,tilt,613,1387,0.967373572593801,0.9805335255948089,-0.013159953001007918,-0.01384853525518772,0.570893491072953,0.9951060358890701,0.9992790194664743
```

### `results/summary_tables/20261208_160447/detectors.csv`

```csv
detector,frames,n_gt,n_det,precision,recall,mean_iou,empty_frames,empty_with_detections,median_ms,p95_ms,fps,device,load_ms,first_call_ms,peak_gpu_mb,startup_ms
yolo_obb,1500,14338,13345,0.9994005245410266,0.930185520993165,0.9383809388068409,77,0.0,54.79325,95.92326999999999,18.250423181687527,cuda,235.9204,1284.7617,20.4326171875,1520.6821
classical,1500,14338,1698,0.8274440518256773,0.0979913516529502,0.8832963634470841,77,0.03896103896103896,14.14585,25.80269,70.69211111386025,cpu,2.3997,51.8451,,54.244800000000005
```

### `results/summary_tables/20261208_160447/identifiers.csv`

```csv
identifier,device,n,top1,top5,name_top1,name_top5,coverage,conf_precision,conf_recall,median_ms,p95_ms,mean_ms,fps,load_ms,first_call_ms,startup_ms,peak_gpu_mb,errors
sift,cpu,2000,0.9765,0.998,0.998,0.9995,1.0,0.9765,1.0,104.15615,197.62882,115.02179729999999,9.600969313861928,615.217,170.1934,785.4104,,0
orb,cpu,2000,0.9445,0.989,0.994,0.9955,0.9995,0.9449724862431216,1.0,30.22,80.731335,36.92404455,33.090668431502316,173.7294,229.8538,403.58320000000003,,0
dinov3,cuda,2000,0.8895,0.976,0.9665,0.976,0.7895,0.9252691576947435,0.821247892074199,15.3453,19.201045,15.6221029,65.16653307527386,611.0011,328.9828,939.9839,93.66357421875,0
dinov3_cpu,cpu,2000,0.8895,0.976,0.9665,0.976,0.7895,0.9252691576947435,0.821247892074199,40.22375,42.569835,39.779830700000005,24.86093414960067,87.603,91.1228,178.7258,,0
radio_cpu,cpu,2000,0.854,0.9705,0.9535,0.9725,0.7165,0.8862526168876483,0.7435597189695551,353.2839,367.91301,350.60058045,2.83058469406616,585.6263,359.739,945.3652999999999,,0
radio,cuda,2000,0.853,0.9705,0.9535,0.9725,0.7165,0.8848569434752268,0.7432590855803048,12.951699999999999,13.72685,13.106753949999998,77.20994155207426,1346.1545,55.5671,1401.7216,396.39990234375,0
ocr,cpu,2000,0.608,0.6485,0.7555,0.8115,0.7065,0.7926397735314933,0.9210526315789473,109.95655,242.49187,122.36539275,9.094501418969584,514.1074,276.4073,790.5147,,0
phash,cpu,2000,0.5905,0.7385,0.6345,0.7445,0.895,0.647486033519553,0.9813717188823031,0.9871,1.346365,1.0515663,1013.0685847431871,6.9311,11.5207,18.4518,,0
```

### `results/summary_tables/20261208_160447/latency.csv`

```csv
run,kind,source,detector,identifier,device,stage,count,mean_ms,median_ms,p95_ms,min_ms,max_ms,fps
corrupted_cards__dinov3,identifier,corrupted_cards,,dinov3,cuda,identify,2000,15.6221029,15.3453,19.201045,11.6118,21.7369,65.16653307527386
corrupted_cards__dinov3_cpu,identifier,corrupted_cards,,dinov3_cpu,cpu,identify,2000,39.779830700000005,40.22375,42.569835,25.4513,47.1358,24.86093414960067
corrupted_cards__ocr,identifier,corrupted_cards,,ocr,cpu,identify,2000,122.36539275,109.95655,242.49187,23.2159,344.2195,9.094501418969584
corrupted_cards__orb,identifier,corrupted_cards,,orb,cpu,identify,2000,36.92404455,30.22,80.731335,3.8521,170.3276,33.090668431502316
corrupted_cards__phash,identifier,corrupted_cards,,phash,cpu,identify,2000,1.0515663,0.9871,1.346365,0.8965,7.9315,1013.0685847431871
corrupted_cards__radio,identifier,corrupted_cards,,radio,cuda,identify,2000,13.106753949999998,12.951699999999999,13.72685,12.299,17.9222,77.20994155207426
corrupted_cards__radio_cpu,identifier,corrupted_cards,,radio_cpu,cpu,identify,2000,350.60058045,353.2839,367.91301,269.8104,508.2159,2.83058469406616
corrupted_cards__sift,identifier,corrupted_cards,,sift,cpu,identify,2000,115.02179729999999,104.15615,197.62882,31.5911,343.4299,9.600969313861928
scenes_test__classical+dinov3,pipeline,scenes_test,classical,dinov3,cuda,detect,1500,15.2892452,14.666450000000001,26.253869999999996,4.4413,41.6947,68.18282542810292
scenes_test__classical+dinov3,pipeline,scenes_test,classical,dinov3,cuda,identify,1698,18.636570730270908,19.3696,21.667135,13.4336,38.5271,51.627292251775984
scenes_test__classical+dinov3,pipeline,scenes_test,classical,dinov3,cuda,frame_total,1500,36.38584326666667,32.03405,84.21315999999999,4.4413,193.29240000000001,31.216783391422563
scenes_test__classical+orb,pipeline,scenes_test,classical,orb,cpu,detect,1500,19.6043962,18.766750000000002,35.65185499999999,4.861,50.4835,53.28573141327081
scenes_test__classical+orb,pipeline,scenes_test,classical,orb,cpu,identify,1698,18.20736937573616,13.337150000000001,50.638319999999965,1.3242,164.588,74.97853739367106
scenes_test__classical+orb,pipeline,scenes_test,classical,orb,cpu,frame_total,1500,40.21513833333333,27.239800000000002,114.51186499999996,4.861,327.7929,36.71098906746745
scenes_test__classical+phash,pipeline,scenes_test,classical,phash,cpu,detect,1500,15.393779733333334,14.64495,26.86217,4.2857,40.8321,68.28292346508523
scenes_test__classical+phash,pipeline,scenes_test,classical,phash,cpu,identify,1698,1.0347773262661955,1.023,1.20718,0.8851,1.9039,977.5171065493647
scenes_test__classical+phash,pipeline,scenes_test,classical,phash,cpu,frame_total,1500,16.565147666666668,15.79815,27.876499999999997,4.2857,44.6778,63.2985507796799
scenes_test__classical,pipeline,scenes_test,classical,,cpu,detect,1500,14.877993399999998,14.14585,25.80269,4.3253,43.5158,70.69211111386025
scenes_test__classical,pipeline,scenes_test,classical,,cpu,frame_total,1500,14.877993399999998,14.14585,25.80269,4.3253,43.5158,70.69211111386025
scenes_test__yolo_obb+dinov3,pipeline,scenes_test,yolo_obb,dinov3,cuda,detect,1500,50.81700313333333,49.372749999999996,94.619835,12.8686,123.7303,20.254087528039253
scenes_test__yolo_obb+dinov3,pipeline,scenes_test,yolo_obb,dinov3,cuda,identify,13345,15.970661266391907,15.377,19.50506,11.3011,52.7019,65.03219093451258
scenes_test__yolo_obb+dinov3,pipeline,scenes_test,yolo_obb,dinov3,cuda,frame_total,1500,192.90265286666667,184.25279999999998,374.37711,12.8686,501.7994,5.42732593480262
scenes_test__yolo_obb+orb,pipeline,scenes_test,yolo_obb,orb,cuda,detect,1500,68.98632166666667,67.70265,116.688495,14.81,315.6671,14.770470579807435
scenes_test__yolo_obb+orb,pipeline,scenes_test,yolo_obb,orb,cuda,identify,13345,28.11158603222181,22.6902,66.7874,1.2537,209.0071,44.07189006707741
scenes_test__yolo_obb+orb,pipeline,scenes_test,yolo_obb,orb,cuda,frame_total,1500,319.08573206666665,226.05835000000002,876.0890500000002,14.81,1198.2357000000002,4.423636640716876
scenes_test__yolo_obb+phash,pipeline,scenes_test,yolo_obb,phash,cuda,detect,1500,58.12204806666667,55.756299999999996,100.37891499999999,15.8846,149.7633,17.9351929737088
scenes_test__yolo_obb+phash,pipeline,scenes_test,yolo_obb,phash,cuda,identify,13345,0.9036975571375047,0.8647,1.05416,0.8439,2.4116,1156.4704521799467
scenes_test__yolo_obb+phash,pipeline,scenes_test,yolo_obb,phash,cuda,frame_total,1500,66.16194399999999,64.37270000000001,113.94911499999999,15.8846,171.88549999999998,15.53453560282542
scenes_test__yolo_obb,pipeline,scenes_test,yolo_obb,,cuda,detect,1500,56.47581720000001,54.79325,95.92326999999999,15.5859,150.2051,18.250423181687527
scenes_test__yolo_obb,pipeline,scenes_test,yolo_obb,,cuda,frame_total,1500,56.47581720000001,54.79325,95.92326999999999,15.5859,150.2051,18.250423181687527
sweep_blur_11__dinov3,identifier,sweep_blur_11,,dinov3,cuda,identify,2000,15.49027655,15.38545,18.752679999999998,11.6247,24.36,64.99647394128868
sweep_blur_11__ocr,identifier,sweep_blur_11,,ocr,cpu,identify,2000,81.30729824999999,81.5441,140.37105499999996,22.7761,258.9849,12.263302924429848
sweep_blur_11__orb,identifier,sweep_blur_11,,orb,cpu,identify,2000,23.82695305,20.65205,53.08167499999998,2.9722,126.6429,48.42134315963791
sweep_blur_11__phash,identifier,sweep_blur_11,,phash,cpu,identify,2000,1.10317465,1.0441,1.4808649999999997,0.9302,4.0814,957.7626664112632
sweep_blur_11__radio,identifier,sweep_blur_11,,radio,cuda,identify,2000,12.819186549999998,12.71975,13.42074,12.1471,17.2483,78.617897364335
sweep_blur_11__sift,identifier,sweep_blur_11,,sift,cpu,identify,2000,60.25549015,58.16075,96.90491499999999,23.6704,206.4891,17.193726009379176
sweep_blur_15__dinov3,identifier,sweep_blur_15,,dinov3,cuda,identify,2000,15.436752349999999,14.9213,19.19869,11.538,32.0179,67.01828929114755
sweep_blur_15__ocr,identifier,sweep_blur_15,,ocr,cpu,identify,2000,64.8766323,65.4406,115.45796,20.3326,188.114,15.281033486856781
sweep_blur_15__orb,identifier,sweep_blur_15,,orb,cpu,identify,2000,12.651084050000001,10.0375,28.864259999999998,2.7925,76.4861,99.62640099626401
sweep_blur_15__phash,identifier,sweep_blur_15,,phash,cpu,identify,2000,1.19785005,1.1336499999999998,1.5571449999999998,0.9127,5.9862,882.1064702509594
sweep_blur_15__radio,identifier,sweep_blur_15,,radio,cuda,identify,2000,12.954975200000002,12.95965,13.993719999999998,12.1228,22.8375,77.16257769307042
sweep_blur_15__sift,identifier,sweep_blur_15,,sift,cpu,identify,2000,43.382726850000005,40.9649,68.2354,20.9064,132.0239,24.411142221755696
sweep_blur_3__dinov3,identifier,sweep_blur_3,,dinov3,cuda,identify,2000,15.3188495,14.7058,18.19588,11.7234,23.3465,68.0003808021325
sweep_blur_3__ocr,identifier,sweep_blur_3,,ocr,cpu,identify,2000,115.8315393,105.4517,238.47286999999997,23.3279,409.1166,9.483014498580866
sweep_blur_3__orb,identifier,sweep_blur_3,,orb,cpu,identify,2000,33.730536349999994,27.9285,71.606045,3.3708,178.5522,35.80571817319226
sweep_blur_3__phash,identifier,sweep_blur_3,,phash,cpu,identify,2000,1.0957307,1.03845,1.3917599999999999,0.942,2.4216,962.9736626703259
sweep_blur_3__radio,identifier,sweep_blur_3,,radio,cuda,identify,2000,12.94896385,13.0234,13.555430000000001,12.159,17.915,76.78486416757528
sweep_blur_3__sift,identifier,sweep_blur_3,,sift,cpu,identify,2000,98.22076059999999,91.009,162.76955999999998,28.4516,323.1862,10.987924271225923
sweep_blur_7__dinov3,identifier,sweep_blur_7,,dinov3,cuda,identify,2000,15.42700005,14.97805,18.221265,11.5836,23.6892,66.7643651877247
sweep_blur_7__ocr,identifier,sweep_blur_7,,ocr,cpu,identify,2000,96.48333085,93.0823,179.71269999999998,22.3655,329.6519,10.743181034417928
sweep_blur_7__orb,identifier,sweep_blur_7,,orb,cpu,identify,2000,31.34496005,27.133000000000003,63.69238,3.1867,152.3223,36.855489625179665
sweep_blur_7__phash,identifier,sweep_blur_7,,phash,cpu,identify,2000,1.0995574,1.0369,1.445585,0.9491,5.2742,964.4131545954288
sweep_blur_7__radio,identifier,sweep_blur_7,,radio,cuda,identify,2000,12.9165774,12.91385,13.568035,12.1334,17.701,77.43624093512004
sweep_blur_7__sift,identifier,sweep_blur_7,,sift,cpu,identify,2000,76.7255712,74.72550000000001,118.42048499999997,23.8873,221.8915,13.382312597439961
sweep_glare_0.2__dinov3,identifier,sweep_glare_0.2,,dinov3,cuda,identify,2000,18.000398949999997,16.268749999999997,21.299355,14.5901,25.006,61.46753745678065
sweep_glare_0.2__ocr,identifier,sweep_glare_0.2,,ocr,cpu,identify,2000,116.182379,105.86075,239.47931,20.8436,417.9183,9.446371766684065
sweep_glare_0.2__orb,identifier,sweep_glare_0.2,,orb,cpu,identify,2000,41.92156645,33.120400000000004,97.870235,4.2246,204.9661,30.192872066762476
sweep_glare_0.2__phash,identifier,sweep_glare_0.2,,phash,cpu,identify,2000,1.4193198999999999,1.3265,1.7791599999999999,1.15,13.6237,753.8635506973238
sweep_glare_0.2__radio,identifier,sweep_glare_0.2,,radio,cuda,identify,2000,15.731820899999999,15.7752,16.63541,12.7023,19.2823,63.39063847051067
sweep_glare_0.2__sift,identifier,sweep_glare_0.2,,sift,cpu,identify,2000,107.46684625,96.36670000000001,188.63063999999994,26.7466,326.6624,10.377028579374409
sweep_glare_0.4__dinov3,identifier,sweep_glare_0.4,,dinov3,cuda,identify,2000,18.3688465,16.65025,22.224809999999998,14.8552,28.2699,60.05915827089684
sweep_glare_0.4__ocr,identifier,sweep_glare_0.4,,ocr,cpu,identify,2000,119.70017955,111.0741,235.37197,24.3599,483.6686,9.002998898933235
sweep_glare_0.4__orb,identifier,sweep_glare_0.4,,orb,cpu,identify,2000,42.058290850000006,35.07725,92.37444999999998,3.9225,229.0878,28.508506225545048
sweep_glare_0.4__phash,identifier,sweep_glare_0.4,,phash,cpu,identify,2000,1.4705654,1.3668,1.87852,1.1493,4.5801,731.6359379572724
sweep_glare_0.4__radio,identifier,sweep_glare_0.4,,radio,cuda,identify,2000,15.84358625,15.7612,16.726825,15.0426,18.098,63.44694566403573
sweep_glare_0.4__sift,identifier,sweep_glare_0.4,,sift,cpu,identify,2000,106.26949545000001,95.35885,184.44573,23.8597,302.5473,10.486703646279292
sweep_glare_0.6__dinov3,identifier,sweep_glare_0.6,,dinov3,cuda,identify,2000,18.8183979,17.5637,22.848560000000003,14.7559,28.5187,56.935611516935495
sweep_glare_0.6__ocr,identifier,sweep_glare_0.6,,ocr,cpu,identify,2000,109.39343885000001,101.3703,220.13868999999997,20.6854,417.3327,9.864822339482076
sweep_glare_0.6__orb,identifier,sweep_glare_0.6,,orb,cpu,identify,2000,39.01003264999999,32.7579,84.69169,3.6867,179.7472,30.526987383196115
sweep_glare_0.6__phash,identifier,sweep_glare_0.6,,phash,cpu,identify,2000,1.2892228000000001,1.22905,1.6681549999999998,1.0325,6.8487,813.636548553761
sweep_glare_0.6__radio,identifier,sweep_glare_0.6,,radio,cuda,identify,2000,16.050908449999998,16.15475,17.19062,12.8981,33.5316,61.90129837973352
sweep_glare_0.6__sift,identifier,sweep_glare_0.6,,sift,cpu,identify,2000,102.7513238,92.4064,179.35979,19.3075,297.64,10.821761263289122
sweep_occlusion_0.1__dinov3,identifier,sweep_occlusion_0.1,,dinov3,cuda,identify,2000,15.939179549999999,15.606000000000002,19.8175,11.8487,24.952,64.07791874919901
sweep_occlusion_0.1__ocr,identifier,sweep_occlusion_0.1,,ocr,cpu,identify,2000,111.00248045000001,103.42490000000001,214.96829499999998,22.9932,356.7367,9.668851504811704
sweep_occlusion_0.1__orb,identifier,sweep_occlusion_0.1,,orb,cpu,identify,2000,34.5205153,28.2738,73.17485999999997,3.9328,173.8832,35.368432966209
sweep_occlusion_0.1__phash,identifier,sweep_occlusion_0.1,,phash,cpu,identify,2000,1.0547754500000002,1.0078,1.342415,0.9109,2.0214,992.2603691208573
sweep_occlusion_0.1__radio,identifier,sweep_occlusion_0.1,,radio,cuda,identify,2000,13.18710835,13.267,13.861335,12.3942,17.1536,75.37499057812619
sweep_occlusion_0.1__sift,identifier,sweep_occlusion_0.1,,sift,cpu,identify,2000,115.29557274999999,104.13875,202.04257,20.4244,373.6316,9.602573489695239
sweep_occlusion_0.2__dinov3,identifier,sweep_occlusion_0.2,,dinov3,cuda,identify,2000,16.2996269,15.7905,19.795785,11.8638,22.489,63.32921693423261
sweep_occlusion_0.2__ocr,identifier,sweep_occlusion_0.2,,ocr,cpu,identify,2000,101.85861665000002,96.18575,195.124955,20.3896,401.1911,10.396550424569128
sweep_occlusion_0.2__orb,identifier,sweep_occlusion_0.2,,orb,cpu,identify,2000,32.28843255,26.2973,70.951635,3.9618,196.147,38.02671757176592
sweep_occlusion_0.2__phash,identifier,sweep_occlusion_0.2,,phash,cpu,identify,2000,1.0403802999999998,1.00345,1.250425,0.9085,2.5262,996.5618615775575
sweep_occlusion_0.2__radio,identifier,sweep_occlusion_0.2,,radio,cuda,identify,2000,13.1801249,12.95875,14.04533,12.3395,18.5932,77.16793672229188
sweep_occlusion_0.2__sift,identifier,sweep_occlusion_0.2,,sift,cpu,identify,2000,109.89495955,99.73519999999999,194.85554,20.8101,355.3005,10.026550305208191
sweep_occlusion_0.3__dinov3,identifier,sweep_occlusion_0.3,,dinov3,cuda,identify,2000,16.436198649999998,15.6648,19.99783,12.3967,26.6248,63.837393391553036
sweep_occlusion_0.3__ocr,identifier,sweep_occlusion_0.3,,ocr,cpu,identify,2000,96.36350440000001,92.75745,176.43144999999998,20.289,343.2834,10.780805207560146
sweep_occlusion_0.3__orb,identifier,sweep_occlusion_0.3,,orb,cpu,identify,2000,30.1643235,24.831049999999998,66.86645499999999,4.175,213.6005,40.27215925222655
sweep_occlusion_0.3__phash,identifier,sweep_occlusion_0.3,,phash,cpu,identify,2000,1.0462554,1.0041,1.28135,0.9155,2.3356,995.9167413604223
sweep_occlusion_0.3__radio,identifier,sweep_occlusion_0.3,,radio,cuda,identify,2000,13.280198950000003,13.28,14.21404,12.2939,19.3342,75.30120481927712
sweep_occlusion_0.3__sift,identifier,sweep_occlusion_0.3,,sift,cpu,identify,2000,102.06935144999998,92.125,182.40445499999998,21.1226,346.5337,10.854816824966079
sweep_tilt_10__dinov3,identifier,sweep_tilt_10,,dinov3,cuda,identify,2000,15.55466955,15.0416,19.14274,11.7174,24.7128,66.48228911817891
sweep_tilt_10__ocr,identifier,sweep_tilt_10,,ocr,cpu,identify,2000,111.61763065000001,102.52865,229.3714,22.49,392.2514,9.753371374732819
sweep_tilt_10__orb,identifier,sweep_tilt_10,,orb,cpu,identify,2000,34.7905412,28.69575,73.751475,3.6891,189.6333,34.84836604723696
sweep_tilt_10__phash,identifier,sweep_tilt_10,,phash,cpu,identify,2000,1.1981401999999999,1.1483500000000002,1.5369949999999997,0.9496,6.0727,870.8146471023641
sweep_tilt_10__radio,identifier,sweep_tilt_10,,radio,cuda,identify,2000,12.907090400000001,12.81755,13.7402,12.084,17.667,78.01802996672531
sweep_tilt_10__sift,identifier,sweep_tilt_10,,sift,cpu,identify,2000,100.7188565,91.9293,175.21167,28.6779,292.1602,10.877924666020519
sweep_tilt_15__dinov3,identifier,sweep_tilt_15,,dinov3,cuda,identify,2000,15.5202814,15.12825,18.426675,11.7188,21.0833,66.10149885148645
sweep_tilt_15__ocr,identifier,sweep_tilt_15,,ocr,cpu,identify,2000,115.26504095000001,104.939,241.81174999999993,22.782,385.1902,9.529345619836286
sweep_tilt_15__orb,identifier,sweep_tilt_15,,orb,cpu,identify,2000,34.88997745,29.24815,74.37803,3.6106,232.9776,34.19019664491601
sweep_tilt_15__phash,identifier,sweep_tilt_15,,phash,cpu,identify,2000,1.2499837500000002,1.1851500000000001,1.6276599999999999,0.9514,3.2389,843.775049571784
sweep_tilt_15__radio,identifier,sweep_tilt_15,,radio,cuda,identify,2000,12.8864121,12.8794,13.523175,12.1514,17.2068,77.64336847989813
sweep_tilt_15__sift,identifier,sweep_tilt_15,,sift,cpu,identify,2000,102.2525836,93.11189999999999,169.064035,28.3129,361.1361,10.739765808666776
sweep_tilt_25__dinov3,identifier,sweep_tilt_25,,dinov3,cuda,identify,2000,15.6047303,15.62415,19.056865000000002,11.8967,26.5265,64.00348178940935
sweep_tilt_25__ocr,identifier,sweep_tilt_25,,ocr,cpu,identify,2000,118.65966855,107.8419,246.42508999999998,22.9914,367.5751,9.27283365741887
sweep_tilt_25__orb,identifier,sweep_tilt_25,,orb,cpu,identify,2000,35.7247397,29.0727,74.44815,3.9517,205.5073,34.39653007804573
sweep_tilt_25__phash,identifier,sweep_tilt_25,,phash,cpu,identify,2000,1.2116838499999998,1.1387,1.582305,0.9283,8.0829,878.1944322472996
sweep_tilt_25__radio,identifier,sweep_tilt_25,,radio,cuda,identify,2000,12.904326450000001,12.9406,13.535975,12.1389,19.5532,77.27616957482651
sweep_tilt_25__sift,identifier,sweep_tilt_25,,sift,cpu,identify,2000,97.2806894,89.3498,164.24545999999998,27.2407,324.9772,11.191966853870966
sweep_tilt_35__dinov3,identifier,sweep_tilt_35,,dinov3,cuda,identify,2000,15.4865474,14.799800000000001,18.80341,12.4092,21.0511,67.56848065514399
sweep_tilt_35__ocr,identifier,sweep_tilt_35,,ocr,cpu,identify,2000,110.74305844999999,100.71925,233.86288499999998,21.9413,354.7128,9.928588626305299
sweep_tilt_35__orb,identifier,sweep_tilt_35,,orb,cpu,identify,2000,40.789621,31.814950000000003,88.94785999999999,3.8232,529.5285,31.431763997743197
sweep_tilt_35__phash,identifier,sweep_tilt_35,,phash,cpu,identify,2000,1.25198715,1.1712500000000001,1.6257,0.9449,12.9915,853.7886872998932
sweep_tilt_35__radio,identifier,sweep_tilt_35,,radio,cuda,identify,2000,12.946057199999998,12.98415,13.627875000000001,12.088,17.2683,77.01697839288671
sweep_tilt_35__sift,identifier,sweep_tilt_35,,sift,cpu,identify,2000,96.64781195,89.58420000000001,157.83643999999998,29.1017,283.085,11.162682705209177
```

### `results/summary_tables/20261208_160447/pipelines.csv`

```csv
detector,identifier,frames,cards,recall,e2e_top1,e2e_top5,e2e_name_top1,found_top1,conf_precision,fp_confident,detect_median_ms,identify_median_ms_card,identify_median_ms_frame,total_median_ms,total_p95_ms,fps,detector_load_ms,detector_first_call_ms,identifier_load_ms,identifier_first_call_ms,startup_ms,peak_gpu_mb,device
yolo_obb,orb,1500,14338,0.930185520993165,0.555307574278142,0.5901101966801506,0.6051053145487516,0.5969858288970533,0.897733679107002,0.125,67.70265,22.6902,160.0026,226.05835000000002,876.0890500000002,4.423636640716876,235.9204,1284.7617,126.0549,65.1287,1711.8657,20.4326171875,cuda
yolo_obb,dinov3,1500,14338,0.930185520993165,0.3948249407169759,0.5160412888826894,0.44029850746268656,0.42445827397465696,0.9128205128205128,0.0,49.372749999999996,15.377,131.7815,184.25279999999998,374.37711,5.42732593480262,235.9204,1284.7617,194.9898,34.2997,1749.9716,104.1298828125,cuda
yolo_obb,phash,1500,14338,0.930185520993165,0.17380387780722556,0.23197098619054263,0.19103082717254846,0.18684861663042662,0.3494670123883607,0.125,55.756299999999996,0.8647,7.31985,64.37270000000001,113.94911499999999,15.53453560282542,235.9204,1284.7617,1.1109,0.9634,1522.7564,20.4326171875,cuda
classical,orb,1500,14338,0.0979913516529502,0.0696052448040173,0.07392941832891617,0.07532431301436741,0.7103202846975089,0.9164370982552801,0.4061433447098976,18.766750000000002,13.337150000000001,6.215999999999999,27.239800000000002,114.51186499999996,36.71098906746745,2.3997,51.8451,180.4489,23.507,258.2007,,cpu
classical,dinov3,1500,14338,0.0979913516529502,0.056493234760775564,0.06967498953828986,0.0623517924396708,0.5765124555160143,0.896551724137931,0.0,14.666450000000001,19.3696,17.7991,32.03405,84.21315999999999,31.216783391422563,2.3997,51.8451,193.1024,37.5972,284.9444,93.66357421875,cuda
classical,phash,1500,14338,0.0979913516529502,0.023294741247035847,0.0334077277165574,0.02622402008648347,0.23772241992882562,0.43293492695883135,0.1296928327645051,14.64495,1.023,1.03695,15.79815,27.876499999999997,63.2985507796799,2.3997,51.8451,10.2064,7.4838,71.935,,cpu
```

### `results/summary_tables/20261208_160447/run.json`

```json
{
  "run_name": "20261208_160447",
  "summarized": "2026-12-08T19:12:17",
  "runs": 100,
  "git_commit": "1ae604f",
  "hardware": {
    "os": "Windows 11",
    "python_version": "3.14.8",
    "torch_version": "2.15.0+cu132",
    "active_device": "cuda",
    "cuda_available": true,
    "mps_available": false,
    "mps_fallback": true,
    "cuda_version": "13.2",
    "gpu_name": "NVIDIA GeForce RTX 3060 Ti",
    "vram_total_gb": 8.0
  },
  "arguments": {
    "source": "all",
    "identifiers": [
      "ocr",
      "phash",
      "sift",
      "orb",
      "dinov3",
      "radio",
      "dinov3_cpu",
      "radio_cpu"
    ],
    "sweep": [
      "blur",
      "tilt",
      "glare",
      "occlusion"
    ],
    "sweep_identifiers": [
      "ocr",
      "phash",
      "sift",
      "orb",
      "dinov3",
      "radio"
    ],
    "detectors": [
      "classical",
      "yolo_obb"
    ],
    "pipeline_identifiers": [
      null,
      "phash",
      "orb",
      "dinov3"
    ],
    "split": "test",
    "limit": null,
    "scene_limit": null,
    "warmup": null,
    "exhaustive_limit": 100,
    "exhaustive_warmup": 1,
    "seed": 0,
    "run_name": "20261208_160447",
    "resume": false,
    "summarize_only": false,
    "dry_run": false
  }
}
```

### `results/summary_tables/20261208_160447/startup.csv`

```csv
kind,model,device,load_ms,first_call_ms,startup_ms,warm_median_ms,cold_vs_warm
detector,classical,cpu,2.3997,51.8451,54.244800000000005,14.14585,3.6650395699091964
detector,yolo_obb,cuda,235.9204,1284.7617,1520.6821,54.79325,23.447444712624275
identifier,phash,cpu,6.9311,11.5207,18.4518,0.9871,11.671259244250836
identifier,dinov3_cpu,cpu,87.603,91.1228,178.7258,40.22375,2.265397930327232
identifier,orb,cpu,173.7294,229.8538,403.58320000000003,30.22,7.606015883520848
identifier,sift,cpu,615.217,170.1934,785.4104,104.15615,1.6340216108218286
identifier,ocr,cpu,514.1074,276.4073,790.5147,109.95655,2.5137865820635517
identifier,dinov3,cuda,611.0011,328.9828,939.9839,15.3453,21.438668517396206
identifier,radio_cpu,cpu,585.6263,359.739,945.3652999999999,353.2839,1.0182717072586664
identifier,radio,cuda,1346.1545,55.5671,1401.7216,12.951699999999999,4.290332543218265
```

### `results/summary_tables/20261208_160447/sweeps.csv`

```csv
identifier,corruption,level,n,top1,top5,name_top1,coverage,conf_precision,median_ms,p95_ms
dinov3,blur,0.0,2000,0.8895,0.976,0.9665,0.7895,0.9252691576947435,15.3453,19.201045
dinov3,blur,3.0,2000,0.89,0.9765,0.9675,0.785,0.9248407643312102,14.7058,18.19588
dinov3,blur,7.0,2000,0.8875,0.9745,0.9635,0.7435,0.9233355749831876,14.97805,18.221265
dinov3,blur,11.0,2000,0.8835,0.9705,0.9585,0.6735,0.9242761692650334,15.38545,18.752679999999998
dinov3,blur,15.0,2000,0.8705,0.9665,0.95,0.5365,0.9179869524697111,14.9213,19.19869
dinov3,glare,0.0,2000,0.8895,0.976,0.9665,0.7895,0.9252691576947435,15.3453,19.201045
dinov3,glare,0.2,2000,0.89,0.9765,0.9665,0.7765,0.9253058596265293,16.268749999999997,21.299355
dinov3,glare,0.4,2000,0.8875,0.977,0.9665,0.73,0.9191780821917809,16.65025,22.224809999999998
dinov3,glare,0.6,2000,0.8825,0.9765,0.9625,0.626,0.9161341853035144,17.5637,22.848560000000003
dinov3,occlusion,0.0,2000,0.8895,0.976,0.9665,0.7895,0.9252691576947435,15.3453,19.201045
dinov3,occlusion,0.1,2000,0.873,0.9745,0.9595,0.689,0.9129172714078374,15.606000000000002,19.8175
dinov3,occlusion,0.2,2000,0.861,0.9615,0.9445,0.5045,0.9157581764122894,15.7905,19.795785
dinov3,occlusion,0.3,2000,0.813,0.922,0.895,0.36,0.9125,15.6648,19.99783
dinov3,tilt,0.0,2000,0.8895,0.976,0.9665,0.7895,0.9252691576947435,15.3453,19.201045
dinov3,tilt,10.0,2000,0.8895,0.9785,0.9675,0.783,0.9240102171136654,15.0416,19.14274
dinov3,tilt,15.0,2000,0.8875,0.9785,0.968,0.7825,0.921405750798722,15.12825,18.426675
dinov3,tilt,25.0,2000,0.887,0.9785,0.967,0.781,0.9225352112676056,15.62415,19.056865000000002
dinov3,tilt,35.0,2000,0.883,0.9785,0.966,0.779,0.917201540436457,14.799800000000001,18.80341
ocr,blur,0.0,2000,0.608,0.6485,0.7555,0.7065,0.7926397735314933,109.95655,242.49187
ocr,blur,3.0,2000,0.5645,0.62,0.6905,0.636,0.7995283018867925,105.4517,238.47286999999997
ocr,blur,7.0,2000,0.296,0.456,0.352,0.2765,0.7739602169981917,93.0823,179.71269999999998
ocr,blur,11.0,2000,0.2055,0.307,0.2405,0.208,0.7788461538461539,81.5441,140.37105499999996
ocr,blur,15.0,2000,0.1065,0.124,0.1185,0.122,0.7786885245901639,65.4406,115.45796
ocr,glare,0.0,2000,0.608,0.6485,0.7555,0.7065,0.7926397735314933,109.95655,242.49187
ocr,glare,0.2,2000,0.6065,0.6465,0.7535,0.704,0.7919034090909091,105.86075,239.47931
ocr,glare,0.4,2000,0.6045,0.643,0.75,0.7035,0.7903340440653873,111.0741,235.37197
ocr,glare,0.6,2000,0.593,0.634,0.737,0.694,0.7903458213256485,101.3703,220.13868999999997
ocr,occlusion,0.0,2000,0.608,0.6485,0.7555,0.7065,0.7926397735314933,109.95655,242.49187
ocr,occlusion,0.1,2000,0.573,0.6185,0.7105,0.651,0.7864823348694316,103.42490000000001,214.96829499999998
ocr,occlusion,0.2,2000,0.4805,0.516,0.597,0.5705,0.7563540753724802,96.18575,195.124955
ocr,occlusion,0.3,2000,0.4255,0.462,0.529,0.5035,0.7487586891757696,92.75745,176.43144999999998
ocr,tilt,0.0,2000,0.608,0.6485,0.7555,0.7065,0.7926397735314933,109.95655,242.49187
ocr,tilt,10.0,2000,0.5825,0.633,0.7175,0.664,0.7914156626506024,102.52865,229.3714
ocr,tilt,15.0,2000,0.578,0.6295,0.712,0.66,0.7886363636363637,104.939,241.81174999999993
ocr,tilt,25.0,2000,0.57,0.625,0.6995,0.656,0.7888719512195121,107.8419,246.42508999999998
ocr,tilt,35.0,2000,0.5695,0.6255,0.6965,0.637,0.804552590266876,100.71925,233.86288499999998
orb,blur,0.0,2000,0.9445,0.989,0.994,0.9995,0.9449724862431216,30.22,80.731335
orb,blur,3.0,2000,0.9325,0.9845,0.9905,0.998,0.9343687374749499,27.9285,71.606045
orb,blur,7.0,2000,0.9245,0.9775,0.986,0.9935,0.9305485656768998,27.133000000000003,63.69238
orb,blur,11.0,2000,0.901,0.956,0.969,0.9805,0.918918918918919,20.65205,53.08167499999998
orb,blur,15.0,2000,0.84,0.894,0.92,0.925,0.9081081081081082,10.0375,28.864259999999998
orb,glare,0.0,2000,0.9445,0.989,0.994,0.9995,0.9449724862431216,30.22,80.731335
orb,glare,0.2,2000,0.9385,0.984,0.991,0.9975,0.9408521303258145,33.120400000000004,97.870235
orb,glare,0.4,2000,0.9255,0.976,0.985,0.9965,0.9287506271951831,35.07725,92.37444999999998
orb,glare,0.6,2000,0.91,0.962,0.972,0.9935,0.9159536990437847,32.7579,84.69169
orb,occlusion,0.0,2000,0.9445,0.989,0.994,0.9995,0.9449724862431216,30.22,80.731335
orb,occlusion,0.1,2000,0.941,0.9835,0.9895,0.998,0.9428857715430862,28.2738,73.17485999999997
orb,occlusion,0.2,2000,0.9365,0.9775,0.9825,0.9975,0.9388471177944863,26.2973,70.951635
orb,occlusion,0.3,2000,0.9195,0.969,0.9735,0.994,0.9250503018108652,24.831049999999998,66.86645499999999
orb,tilt,0.0,2000,0.9445,0.989,0.994,0.9995,0.9449724862431216,30.22,80.731335
orb,tilt,10.0,2000,0.942,0.9875,0.9925,0.9995,0.9424712356178089,28.69575,73.751475
orb,tilt,15.0,2000,0.9415,0.988,0.993,0.9995,0.9419709854927464,29.24815,74.37803
orb,tilt,25.0,2000,0.9345,0.9845,0.99,0.998,0.9363727454909819,29.0727,74.44815
orb,tilt,35.0,2000,0.938,0.985,0.9895,0.9995,0.9384692346173087,31.814950000000003,88.94785999999999
phash,blur,0.0,2000,0.5905,0.7385,0.6345,0.895,0.647486033519553,0.9871,1.346365
phash,blur,3.0,2000,0.5875,0.7395,0.6315,0.895,0.6441340782122905,1.03845,1.3917599999999999
phash,blur,7.0,2000,0.589,0.7395,0.633,0.894,0.6470917225950783,1.0369,1.445585
phash,blur,11.0,2000,0.59,0.7395,0.634,0.8945,0.6484069312465064,1.0441,1.4808649999999997
phash,blur,15.0,2000,0.589,0.739,0.6325,0.8955,0.6460078168620882,1.1336499999999998,1.5571449999999998
phash,glare,0.0,2000,0.5905,0.7385,0.6345,0.895,0.647486033519553,0.9871,1.346365
phash,glare,0.2,2000,0.552,0.723,0.593,0.891,0.6094276094276094,1.3265,1.7791599999999999
phash,glare,0.4,2000,0.481,0.67,0.522,0.8825,0.5325779036827195,1.3668,1.87852
phash,glare,0.6,2000,0.3885,0.5735,0.419,0.8575,0.43615160349854226,1.22905,1.6681549999999998
phash,occlusion,0.0,2000,0.5905,0.7385,0.6345,0.895,0.647486033519553,0.9871,1.346365
phash,occlusion,0.1,2000,0.2215,0.3515,0.2415,0.7305,0.27446954140999313,1.0078,1.342415
phash,occlusion,0.2,2000,0.104,0.212,0.1155,0.6355,0.13375295043273014,1.00345,1.250425
phash,occlusion,0.3,2000,0.0725,0.1445,0.079,0.536,0.08675373134328358,1.0041,1.28135
phash,tilt,0.0,2000,0.5905,0.7385,0.6345,0.895,0.647486033519553,0.9871,1.346365
phash,tilt,10.0,2000,0.591,0.739,0.6345,0.8935,0.6485730274202575,1.1483500000000002,1.5369949999999997
phash,tilt,15.0,2000,0.5915,0.741,0.6355,0.894,0.6493288590604027,1.1851500000000001,1.6276599999999999
phash,tilt,25.0,2000,0.591,0.739,0.6355,0.894,0.6482102908277405,1.1387,1.582305
phash,tilt,35.0,2000,0.589,0.7395,0.6325,0.895,0.6458100558659218,1.1712500000000001,1.6257
radio,blur,0.0,2000,0.853,0.9705,0.9535,0.7165,0.8848569434752268,12.951699999999999,13.72685
radio,blur,3.0,2000,0.8575,0.9675,0.951,0.699,0.894134477825465,13.0234,13.555430000000001
radio,blur,7.0,2000,0.8315,0.9545,0.935,0.635,0.8763779527559055,12.91385,13.568035
radio,blur,11.0,2000,0.799,0.9405,0.9035,0.449,0.8652561247216035,12.71975,13.42074
radio,blur,15.0,2000,0.7585,0.9145,0.855,0.159,0.8490566037735849,12.95965,13.993719999999998
radio,glare,0.0,2000,0.853,0.9705,0.9535,0.7165,0.8848569434752268,12.951699999999999,13.72685
radio,glare,0.2,2000,0.8505,0.97,0.953,0.705,0.8822695035460993,15.7752,16.63541
radio,glare,0.4,2000,0.8515,0.97,0.951,0.681,0.8854625550660793,15.7612,16.726825
radio,glare,0.6,2000,0.849,0.9665,0.9465,0.6575,0.8866920152091254,16.15475,17.19062
radio,occlusion,0.0,2000,0.853,0.9705,0.9535,0.7165,0.8848569434752268,12.951699999999999,13.72685
radio,occlusion,0.1,2000,0.8375,0.96,0.942,0.6355,0.8827694728560189,13.267,13.861335
radio,occlusion,0.2,2000,0.7995,0.929,0.8955,0.4955,0.8779011099899092,12.95875,14.04533
radio,occlusion,0.3,2000,0.727,0.87,0.812,0.3165,0.8799368088467614,13.28,14.21404
radio,tilt,0.0,2000,0.853,0.9705,0.9535,0.7165,0.8848569434752268,12.951699999999999,13.72685
radio,tilt,10.0,2000,0.845,0.97,0.9495,0.73,0.8808219178082192,12.81755,13.7402
radio,tilt,15.0,2000,0.846,0.968,0.9495,0.735,0.882312925170068,12.8794,13.523175
radio,tilt,25.0,2000,0.8465,0.968,0.949,0.739,0.8843031123139378,12.9406,13.535975
radio,tilt,35.0,2000,0.845,0.9665,0.9475,0.738,0.8827913279132791,12.98415,13.627875000000001
sift,blur,0.0,2000,0.9765,0.998,0.998,1.0,0.9765,104.15615,197.62882
sift,blur,3.0,2000,0.9785,0.9975,0.998,1.0,0.9785,91.009,162.76955999999998
sift,blur,7.0,2000,0.9605,0.9955,0.9955,1.0,0.9605,74.72550000000001,118.42048499999997
sift,blur,11.0,2000,0.951,0.9895,0.986,0.9955,0.9552988448016072,58.16075,96.90491499999999
sift,blur,15.0,2000,0.915,0.9625,0.9645,0.977,0.9365404298874105,40.9649,68.2354
sift,glare,0.0,2000,0.9765,0.998,0.998,1.0,0.9765,104.15615,197.62882
sift,glare,0.2,2000,0.9795,0.9975,0.998,1.0,0.9795,96.36670000000001,188.63063999999994
sift,glare,0.4,2000,0.979,0.996,0.997,1.0,0.979,95.35885,184.44573
sift,glare,0.6,2000,0.978,0.996,0.997,0.9995,0.9784892446223111,92.4064,179.35979
sift,occlusion,0.0,2000,0.9765,0.998,0.998,1.0,0.9765,104.15615,197.62882
sift,occlusion,0.1,2000,0.9715,0.997,0.9955,0.9995,0.9719859929964982,104.13875,202.04257
sift,occlusion,0.2,2000,0.9705,0.995,0.993,0.999,0.9714714714714715,99.73519999999999,194.85554
sift,occlusion,0.3,2000,0.9615,0.99,0.99,0.998,0.9634268537074149,92.125,182.40445499999998
sift,tilt,0.0,2000,0.9765,0.998,0.998,1.0,0.9765,104.15615,197.62882
sift,tilt,10.0,2000,0.9795,0.998,0.9985,1.0,0.9795,91.9293,175.21167
sift,tilt,15.0,2000,0.9765,0.998,0.9985,1.0,0.9765,93.11189999999999,169.064035
sift,tilt,25.0,2000,0.9755,0.998,0.9985,1.0,0.9755,89.3498,164.24545999999998
sift,tilt,35.0,2000,0.9745,0.998,0.9975,1.0,0.9745,89.58420000000001,157.83643999999998
```

### `results/summary_tables/20261208_160447/sweeps_top1.csv`

```csv
identifier,blur_0,blur_3,blur_7,blur_11,blur_15,glare_0,glare_0.2,glare_0.4,glare_0.6,occlusion_0,occlusion_0.1,occlusion_0.2,occlusion_0.3,tilt_0,tilt_10,tilt_15,tilt_25,tilt_35
dinov3,0.8895,0.89,0.8875,0.8835,0.8705,0.8895,0.89,0.8875,0.8825,0.8895,0.873,0.861,0.813,0.8895,0.8895,0.8875,0.887,0.883
ocr,0.608,0.5645,0.296,0.2055,0.1065,0.608,0.6065,0.6045,0.593,0.608,0.573,0.4805,0.4255,0.608,0.5825,0.578,0.57,0.5695
orb,0.9445,0.9325,0.9245,0.901,0.84,0.9445,0.9385,0.9255,0.91,0.9445,0.941,0.9365,0.9195,0.9445,0.942,0.9415,0.9345,0.938
phash,0.5905,0.5875,0.589,0.59,0.589,0.5905,0.552,0.481,0.3885,0.5905,0.2215,0.104,0.0725,0.5905,0.591,0.5915,0.591,0.589
radio,0.853,0.8575,0.8315,0.799,0.7585,0.853,0.8505,0.8515,0.849,0.853,0.8375,0.7995,0.727,0.853,0.845,0.846,0.8465,0.845
sift,0.9765,0.9785,0.9605,0.951,0.915,0.9765,0.9795,0.979,0.978,0.9765,0.9715,0.9705,0.9615,0.9765,0.9795,0.9765,0.9755,0.9745
```

### `scripts/01_ingest_catalog.py`

```python
"""Build data/lorcana_cards.db from allCards.json and download each card's reference image.

The cards table holds only what identification needs:
    id          LorcanaJSON's unique card id
    simple_name lowercase name + version ("ariel on human legs"), what OCR'd names are matched against
    image_path  the card's reference image, relative to the project root, in a folder per set
                (data/images/set1/1_<hash>.jpg, mirroring the image URL)
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import ROOT_DIR, get_config

CONFIG = get_config()

JSON_PATH = CONFIG.path("database", "raw_catalog_json")
DB_PATH = CONFIG.path("database", "sqlite_path")
IMAGES_DIR = CONFIG.path("database", "reference_images_dir")

IMAGE_SIZE = "full"  # key in each card's "images": "full" (~250 KB) or "thumbnail" (~30 KB)
DOWNLOAD_WORKERS = 8


def extract_card_fields(raw_card: Dict[str, Any]) -> Optional[Tuple[int, str, str]]:
    """Return (id, simple_name, image_url), or None if any is missing."""
    card_id = raw_card.get("id")
    simple_name = (raw_card.get("simpleName") or "").strip()
    image_url = ((raw_card.get("images") or {}).get(IMAGE_SIZE) or "").strip()
    if card_id is None or not simple_name or not image_url:
        return None
    return int(card_id), simple_name, image_url


def init_schema(conn: sqlite3.Connection) -> None:
    """Create a fresh `cards` table, so re-running always mirrors allCards.json."""
    conn.execute("DROP TABLE IF EXISTS cards")
    conn.execute(
        """
        CREATE TABLE cards (
            id INTEGER PRIMARY KEY,
            simple_name TEXT NOT NULL,
            image_path TEXT NOT NULL
        )
        """
    )
    # Reprints and enchanted versions share a simple_name, so it is indexed but not unique
    conn.execute("CREATE INDEX idx_cards_simple_name ON cards(simple_name)")


def image_dest(image_url: str) -> Path:
    """https://host/images/en/set1/1_<hash>.jpg -> data/images/set1/1_<hash>.jpg"""
    parts = urlparse(image_url).path.split("/")
    return IMAGES_DIR / parts[-2] / parts[-1]


def download_image(session: requests.Session, url: str, dest_path: Path) -> bool:
    """Download a reference card image unless it is already on disk."""
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return True
    try:
        resp = session.get(url, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as exc:
        tqdm.write(f"[WARN] Failed to download {url}: {exc}")
        return False
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temp name first so an interrupted run never leaves a partial image behind
    tmp_path = dest_path.with_suffix(".part")
    tmp_path.write_bytes(resp.content)
    tmp_path.replace(dest_path)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Initialize the card database and download reference card images."
    )
    parser.add_argument("--skip-download", action="store_true",
                        help="Populate SQLite rows without downloading image files.")
    parser.add_argument("--limit", type=int, default=0,
                        help="Optional cap on number of cards to ingest (0 = ingest all).")
    args = parser.parse_args()

    if not JSON_PATH.exists():
        raise FileNotFoundError(f"Catalog JSON not found at '{JSON_PATH}'. Place allCards.json there first.")

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    with JSON_PATH.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    raw_cards: List[Dict[str, Any]] = payload["cards"] if isinstance(payload, dict) else payload
    if args.limit > 0:
        raw_cards = raw_cards[: args.limit]

    parsed = [fields for fields in map(extract_card_fields, raw_cards) if fields is not None]
    print(f"{len(parsed)} of {len(raw_cards)} cards have an id, simple name and image.")

    if args.skip_download:
        downloaded = [True] * len(parsed)
    else:
        session = requests.Session()
        with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
            jobs = pool.map(lambda c: download_image(session, c[2], image_dest(c[2])), parsed)
            downloaded = list(tqdm(jobs, total=len(parsed), desc="Downloading images"))

    # Store paths relative to the project root so the database stays portable
    rows_to_insert = [
        (card_id, simple_name, image_dest(image_url).relative_to(ROOT_DIR).as_posix())
        for (card_id, simple_name, image_url), ok in zip(parsed, downloaded) if ok
    ]

    with sqlite3.connect(DB_PATH) as conn:
        init_schema(conn)
        conn.executemany("INSERT INTO cards (id, simple_name, image_path) VALUES (?, ?, ?)",
                         rows_to_insert)
    conn.close()

    failed = len(parsed) - len(rows_to_insert)
    print(f"Initialized '{DB_PATH.relative_to(ROOT_DIR).as_posix()}' with {len(rows_to_insert)} cards"
          f"{f' ({failed} skipped: image download failed)' if failed else ''}.")


if __name__ == "__main__":
    main()
```

### `scripts/02a_build_indices.py`

```python
"""Precompute the Stage 2 lookup indices (pHash, SIFT, ORB, foundation embeddings).

    python scripts/02a_build_indices.py                  # every index whose identifier exists
    python scripts/02a_build_indices.py --index phash    # just one

Every reference scan is first resized to the rectified crop size from camera.yaml (360x503),
so the indices describe exactly what the detector hands identifiers at query time. Files go
in paths.yaml's database.indices_dir under the names in its `indices` section; settings come
from benchmark.yaml's `identifiers`.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Iterator, Tuple

import cv2
import faiss
import imagehash
import numpy as np
from PIL import Image
from tqdm import tqdm

# Make `src` importable when run as a script from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# The identifiers build their query detectors / embeddings and read their indices with these same
# helpers, so the index files written here always match what they expect
from src.identification.features import build_global_index, create_detector, write_global_index
from src.identification.foundation import FoundationIdentifier, build_embedding_index, meta_path
from src.utils.config import ProjectConfig, load_project_config
from src.utils.db import CardDatabase, CardRecord
from src.utils.device import clear_memory

INDEX_NAMES = ["phash", "sift", "orb", "dinov3", "radio"]


def iter_reference_crops(
    db: CardDatabase, cfg: ProjectConfig, desc: str, grayscale: bool = False
) -> Iterator[Tuple[CardRecord, np.ndarray]]:
    """Yield (record, image) for every card, resized to the rectified crop size.

    Location scans are already sideways (portrait), the same orientation the detector's warp
    produces, so every reference is used as-is.
    """
    rect = cfg.camera["rectification"]
    size = (int(rect["target_width"]), int(rect["target_height"]))
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    for rec in tqdm(db.all_records(), desc=desc):
        img_path = db.resolve_image_path(rec)
        img = cv2.imread(str(img_path), flag) if img_path.exists() else None
        if img is None:
            tqdm.write(f"Warning: missing or unreadable reference image for card ID {rec.id}: {img_path}")
            continue
        yield rec, cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def build_phash_index(db: CardDatabase, cfg: ProjectConfig, output_path: Path) -> None:
    """Computes perceptual hashes for all reference cards and saves to .npz."""
    hash_size = int(cfg.benchmark["identifiers"]["phash"]["hash_size"])
    ids, hashes = [], []
    for rec, crop in iter_reference_crops(db, cfg, "pHash"):
        pil_img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        ids.append(rec.id)
        hashes.append(imagehash.phash(pil_img, hash_size=hash_size).hash.flatten())

    np.savez_compressed(
        output_path,
        ids=np.array(ids, dtype=np.int32),
        hashes=np.array(hashes, dtype=np.uint8),  # (cards, hash_size**2) bits as 0/1
        hash_size=np.int32(hash_size),
    )
    print(f"Saved pHash index: {output_path} ({len(ids)} records, {hash_size ** 2}-bit hashes)")


def build_features_index(
    db: CardDatabase, cfg: ProjectConfig, algorithm: str, output_path: Path, faiss_path: Path
) -> None:
    """Extracts SIFT or ORB keypoints and descriptors for all reference cards and saves to .pkl,
    then builds the global descriptor index over all of them (.faiss + .ids.npy).

    Pickle layout:
        {"detector": "SIFT" | "ORB", "max_keypoints": int, "target_size": (w, h),
         "cards": {card_id: {"pts": float32 array (n, 7): x, y, size, angle, response, octave, class_id,
                             "desc": uint8 array (n, 128 SIFT | 32 ORB)}}}

    SIFT descriptors are whole numbers 0-255, so storing them as uint8 is lossless and 4x
    smaller; convert back with desc.astype(np.float32) before L2 matching.
    """
    feat_cfg = cfg.benchmark["identifiers"]["features"]
    max_keypoints = int(feat_cfg["max_keypoints"])
    detector = create_detector(algorithm, max_keypoints)
    detector_name = algorithm.upper()

    rect = cfg.camera["rectification"]
    feature_data = {}
    for rec, crop in iter_reference_crops(db, cfg, f"{detector_name} features", grayscale=True):
        keypoints, descriptors = detector.detectAndCompute(crop, None)
        if descriptors is None:
            tqdm.write(f"Warning: no {detector_name} keypoints for card ID {rec.id}")
            continue
        # Keypoints as one float32 row each (millions of Python tuples would bloat the pickle
        # and load slowly); descriptors as compact uint8 arrays
        pts = np.array([(*kp.pt, kp.size, kp.angle, kp.response, kp.octave, kp.class_id)
                        for kp in keypoints], dtype=np.float32)
        feature_data[rec.id] = {"pts": pts, "desc": descriptors.astype(np.uint8)}

    with open(output_path, "wb") as f:
        pickle.dump({
            "detector": detector_name,
            "max_keypoints": max_keypoints,
            "target_size": (int(rect["target_width"]), int(rect["target_height"])),
            "cards": feature_data,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    size_mb = output_path.stat().st_size / 1e6
    print(f"Saved {detector_name} feature index: {output_path} ({len(feature_data)} cards, {size_mb:.0f} MB)")

    # Global descriptor index for the shortlist. Rows follow the .pkl's card order; the ids
    # file names each row's card, so the identifier can check the two files line up.
    descriptors = [card["desc"] for card in feature_data.values()]
    index = build_global_index(algorithm, descriptors, int(feat_cfg["index_nlist"]))
    write_global_index(index, algorithm, faiss_path)
    ids_path = faiss_path.with_suffix(".ids.npy")
    row_ids = np.repeat(np.array(list(feature_data), dtype=np.int32), [len(d) for d in descriptors])
    np.save(ids_path, row_ids)
    size_mb = faiss_path.stat().st_size / 1e6
    print(f"Saved {detector_name} global index: {faiss_path} and {ids_path} "
          f"({len(row_ids):,} descriptors, {size_mb:.0f} MB)")


def build_faiss_index(
    db: CardDatabase, cfg: ProjectConfig, model_name: str, output_path: Path
) -> None:
    """Embeds every reference card with DINOv3 or RADIO and saves an exact cosine FAISS index
    (.faiss), its row -> card id mapping (.ids.npy) and the settings it was built with
    (.meta.json), which the identifier checks against the config on load."""
    identifier = FoundationIdentifier(db, cfg.paths, cfg.benchmark, model_name=model_name,
                                      camera_cfg=cfg.camera, load_index=False)
    print(f"Embedding with {model_name.upper()} on {identifier.device}")
    embeddings, ids, batch = [], [], []

    def flush() -> None:
        embeddings.append(identifier.extract_embeddings([crop for _, crop in batch]))
        ids.extend(rec.id for rec, _ in batch)
        batch.clear()

    for rec, crop in iter_reference_crops(db, cfg, model_name.upper()):
        batch.append((rec, crop))
        if len(batch) == identifier.build_batch_size:
            flush()
    if batch:
        flush()

    # Free the model before the next one loads (DINOv3 and RADIO build back to back with --index all)
    device = identifier.device
    identifier.model = None
    clear_memory(device)

    if not embeddings:
        raise RuntimeError(f"No embeddings extracted for {model_name}. Check reference images.")

    index = build_embedding_index(np.vstack(embeddings))
    faiss.write_index(index, str(output_path))

    # Row i of the index is card ids[i]
    ids_path = output_path.with_suffix(".ids.npy")
    np.save(ids_path, np.array(ids, dtype=np.int32))
    with open(meta_path(output_path), "w", encoding="utf-8") as f:
        json.dump(identifier.index_settings(index.d), f, indent=2)
    print(f"Saved {model_name.upper()} FAISS index: {output_path} and {ids_path} "
          f"({len(ids)} vectors, {index.d}-d)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 2 lookup indices for Visionborn.")
    parser.add_argument(
        "--index",
        choices=INDEX_NAMES + ["all"],
        default="all",
        help="Which index artifact to build (all = every index whose identifier exists).",
    )
    args = parser.parse_args()

    cfg = load_project_config()
    db = CardDatabase(cfg.path("database", "sqlite_path"), cfg.root_dir)
    selected = INDEX_NAMES if args.index == "all" else [args.index]

    indices_dir = cfg.path("database", "indices_dir")
    indices_dir.mkdir(parents=True, exist_ok=True)

    for name in selected:
        output_path = indices_dir / cfg.paths["indices"][name]

        if name == "phash":
            build_phash_index(db, cfg, output_path)
        elif name in ("sift", "orb"):
            faiss_path = indices_dir / cfg.paths["indices"][f"{name}_faiss"]
            build_features_index(db, cfg, name, output_path, faiss_path)
        else:
            build_faiss_index(db, cfg, name, output_path)

    print("Index building completed.")


if __name__ == "__main__":
    main()
```

### `scripts/02b_generate_detector_scenes.py`

```python
"""Generate a synthetic YOLO-OBB dataset of Lorcana cards on tabletops, for scripts/02c_train_yolo_obb.py.

    python scripts/02b_generate_detector_scenes.py                       # generate.yaml: 7000 train / 1500 val / 1500 test
    python scripts/02b_generate_detector_scenes.py --train-count 16000 --val-count 2000 --test-count 2000
    python scripts/02b_generate_detector_scenes.py --train-count 70 --val-count 15 --test-count 15 --preview 10   # quick look

Every scene pastes reference scans (paths.yaml database.reference_images_dir) onto a table at
known corners, so labels are exact and nothing is annotated by hand:

  1. Background: with card-free photos in detector_training.backgrounds_dir (your table,
     playmats), half the scenes (--photo-background-probability) use a photo as is. The rest
     are synthetic, drawn evenly from: playmat gradient, wood grain, textured solid, cluttered
     mat (dice / counter shapes as hard negatives), a recoloured photo (hue rotation,
     desaturated or oversaturated, tint, posterized) and a collage of photo panels. Without
     photos, every scene uses one of the first four.
  2. Cards: the scans are full-bleed rectangles, so each gets an anti-aliased rounded-corner
     alpha mask (die-cut corners), brightness / contrast shifts, optional sleeve or foil glare
     and an optional coloured sleeve rim.
  3. Placement: half the scenes (--overlap-layout-probability) are laid out like a real game,
     with most cards pushed against an earlier one: rows of cards in play, exerted cards turned
     90 degrees, stacks / piles, and fanned hands. The rest scatter cards at a random centre,
     size and rotation. Either way, a card is only kept if no card ends up more than 55%
     covered (--max-covered) by the cards and objects on top of it.
     Occluders: some scenes (--occluder-probability) also get hands, dice or lore tokens lying
     over cards, inside the same coverage limit.
  4. Camera: most scenes get one shared tilt (perspective + rotation), as a webcam over a table.
  5. Degradation (corruption.yaml): cast shadow, uneven lighting, white balance, low
     resolution, blur, noise and JPEG.

Settings: configs/generate.yaml detector_scenes (scenes per split, split seeds, file format,
scene size and composition) and configs/corruption.yaml (covering, sleeves, glare, shadow,
lighting and camera damage, shared with 03c). Command-line flags override some for one run.

Output (paths.yaml detector_training.dataset_dir):
    train/images/train_00000.jpg   train/labels/train_00000.txt   # class x1 y1 ... x4 y4, in [0, 1]
    val/images/...                 val/labels/...                 # 02c picks best.pt on this
    test/images/...                test/labels/...                # held out: tests/test_yolo_detector.py scores on it
    lorcana_obb.yaml               # Ultralytics dataset config (train / val / test)
    {train,val,test}_scenes.jsonl  # per-scene provenance: scans, corners, layout, occluders
    preview/                       # --preview N: first N train scenes with labels drawn

Label corners are [TL, TR, BR, BL] of the card as printed, and always the whole card, even where
other cards or objects hide part of it: the detector learns a partly covered card's full outline,
which the perspective warp needs. Every scene is seeded from (split seed, index), with the
split seeds in generate.yaml detector_scenes.split_seeds, so scenes render in parallel and any
one can be reproduced alone.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

# Make `src` importable when run as a script from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import CONFIG_DIR, load_project_config, load_yaml
from src.utils.corruptions import SLEEVE_COLORS, CorruptionSettings, Corruptor, DegradeProfile

CLASS_NAMES = ["card"]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
NOMINAL_SCAN_HEIGHT = 2048  # LorcanaJSON scans are 1468x2048; only picks the JPEG decode scale
SPLITS = ("train", "val", "test")
CANVAS_ASPECTS = ((1, 1), (16, 9), (9, 16))  # square, landscape webcam, portrait phone
MIN_PHOTO_SIDE = 300  # smaller "photos" are icons or thumbnails, not usable backgrounds


@dataclass(frozen=True)
class SceneSettings:
    imgsz: int = 1024                      # long side of each scene; the short side follows the aspect
    max_cards: int = 20
    max_covered_fraction: float = 0.55     # no card may be hidden more than this by later cards / objects
    overlap_layout_probability: float = 0.5  # game-like stacks / rows / fans instead of a scatter
    occluder_probability: float = 0.3      # hands, dice or tokens lying over cards
    card_aspect: float = 63.0 / 88.0       # width / height (camera.yaml card_aspect_ratio)
    corner_radius_ratio: float = 0.042     # of card width: Lorcana's die-cut corner
    glare_probability: float = 0.45
    sleeve_probability: float = 0.40
    camera_view_probability: float = 0.60  # shared tilted-camera projection
    empty_scene_probability: float = 0.05  # card-free scenes, to learn what is not a card
    photo_background_probability: float = 0.5  # real photo as is; the rest are synthetic
    glare_opacity: Tuple[float, float] = (0.25, 0.65)
    card_contrast: Tuple[float, float] = (0.82, 1.18)
    card_brightness: Tuple[float, float] = (-22.0, 22.0)
    sleeve_scale: Tuple[float, float] = (1.025, 1.05)
    sleeve_opacity: Tuple[float, float] = (0.6, 1.0)
    # Whole-scene lighting / camera damage (CorruptionSettings.scene_profile from corruption.yaml)
    degrade: DegradeProfile = DegradeProfile()

    def validate(self) -> None:
        if self.imgsz < 64 or self.max_cards < 1:
            raise ValueError("imgsz must be >= 64 and max_cards >= 1")
        for name in ("max_covered_fraction", "overlap_layout_probability", "occluder_probability",
                     "glare_probability", "sleeve_probability",
                     "camera_view_probability", "empty_scene_probability",
                     "photo_background_probability"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")


# ==============================================================================
# Card templates
# ==============================================================================
def load_card_paths(images_dir: Path) -> List[Path]:
    """Every reference scan under images_dir (one folder per set)."""
    return sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def load_card(path: Path, target_height: float) -> np.ndarray:
    """Read a scan as BGR at the smallest JPEG decode scale (1/8, 1/4, 1/2) still sharp enough.

    Cards in a scene are a few hundred pixels tall, so this is several times faster than
    decoding the full 2048-px scan, with no visible difference.
    """
    flag = cv2.IMREAD_COLOR
    for factor, reduced in ((8, cv2.IMREAD_REDUCED_COLOR_8), (4, cv2.IMREAD_REDUCED_COLOR_4),
                            (2, cv2.IMREAD_REDUCED_COLOR_2)):
        if NOMINAL_SCAN_HEIGHT / factor >= 1.25 * target_height:
            flag = reduced
            break
    image = cv2.imread(str(path), flag)
    if image is None:
        raise ValueError(f"Could not load card scan: {path}")
    return image


def create_rounded_card_rgba(bgr: np.ndarray, corner_radius_ratio: float = 0.042) -> np.ndarray:
    """Add an anti-aliased rounded-corner alpha mask to a sharp-cornered scan (BGRA out)."""
    h, w = bgr.shape[:2]
    radius = max(2, int(round(min(w, h) * corner_radius_ratio)))
    # Drawn at 4x and averaged down, for a clean die-cut edge
    scale = 4
    sh, sw, sr = h * scale, w * scale, radius * scale
    mask = np.zeros((sh, sw), np.uint8)
    cv2.rectangle(mask, (sr, 0), (sw - 1 - sr, sh - 1), 255, -1)
    cv2.rectangle(mask, (0, sr), (sw - 1, sh - 1 - sr), 255, -1)
    for cx, cy in ((sr, sr), (sw - 1 - sr, sr), (sr, sh - 1 - sr), (sw - 1 - sr, sh - 1 - sr)):
        cv2.circle(mask, (cx, cy), sr, 255, -1)
    rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)
    return rgba


def apply_card_lighting_and_glare(card_rgba: np.ndarray, settings: SceneSettings,
                                  rng: random.Random) -> np.ndarray:
    """Brightness / contrast shift, plus an optional soft sleeve or foil glare streak."""
    corrupt = Corruptor(rng)
    out = corrupt.brightness_contrast(card_rgba, settings.card_contrast, settings.card_brightness)
    if rng.random() < settings.glare_probability:
        out = corrupt.glare(out, opacity=settings.glare_opacity)
    return out


# ==============================================================================
# Backgrounds
# ==============================================================================
def canvas_size(imgsz: int, rng: random.Random) -> Tuple[int, int]:
    """(width, height): long side imgsz, short side by a random aspect, multiples of 32."""
    aw, ah = rng.choice(CANVAS_ASPECTS)
    long, short = imgsz, max(32, int(round(imgsz * min(aw, ah) / max(aw, ah) / 32)) * 32)
    return (long, short) if aw >= ah else (short, long)


def usable_photos(paths: Sequence[Path]) -> Tuple[List[Path], List[Tuple[Path, str]]]:
    """Split background files into usable photos and (path, reason) for skipped ones.

    Checks each file once, up front, so a bad file is reported instead of crashing a worker
    halfway through the dataset. Only the image header is read, so this is quick.
    """
    usable, skipped = [], []
    for path in paths:
        try:
            with Image.open(path) as image:
                width, height = image.size
        except Exception:  # not an image Pillow can read (truncated, unsupported, misnamed)
            skipped.append((path, "unreadable"))
            continue
        if max(width, height) < MIN_PHOTO_SIDE:
            skipped.append((path, f"too small ({width}x{height})"))
        else:
            usable.append(path)
    return usable, skipped


@lru_cache(maxsize=8)
def load_photo(path: Path) -> np.ndarray:
    """A background photo as BGR, cached per worker (scenes reuse the same few photos).

    OpenCV first; Pillow for formats OpenCV can't decode, e.g. AVIF files that web pages save
    with a .jpg name.
    """
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        try:
            with Image.open(path) as pil:
                image = cv2.cvtColor(np.asarray(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
        except Exception as exc:
            raise ValueError(f"Could not load background photo: {path}") from exc
    return image


def photo_crop(image: np.ndarray, width: int, height: int, rng: random.Random) -> np.ndarray:
    """A random crop of a photo at the canvas aspect ratio, resized to width x height."""
    h, w = image.shape[:2]
    target = width / height
    crop_w, crop_h = (round(h * target), h) if w / h > target else (w, round(w / target))
    # Zoom in sometimes, so one photo yields many different views
    zoom = rng.uniform(0.6, 1.0) if rng.random() < 0.5 else 1.0
    crop_w, crop_h = max(8, round(crop_w * zoom)), max(8, round(crop_h * zoom))
    top, left = rng.randint(0, h - crop_h), rng.randint(0, w - crop_w)
    crop = image[top:top + crop_h, left:left + crop_w]
    if rng.random() < 0.5:
        crop = crop[:, ::-1]  # a mirrored table is still a table
    interp = cv2.INTER_AREA if crop_w >= width else cv2.INTER_CUBIC
    return cv2.resize(crop, (width, height), interpolation=interp)


def recolor_photo(image: np.ndarray, rng: random.Random) -> np.ndarray:
    """Turn a real photo into a new surface: hue rotation, washed-out or vivid saturation,
    brightness, and sometimes a channel swap, colour tint or posterized print look."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(0, 180)) % 180  # OpenCV hue runs 0-179
    saturation = rng.choice((rng.uniform(0.0, 0.4), rng.uniform(0.6, 1.0), rng.uniform(1.2, 1.8)))
    hsv[..., 1] *= saturation  # desaturated / natural / oversaturated
    hsv[..., 2] *= rng.uniform(0.7, 1.2)
    hsv = np.clip(hsv, 0, (179, 255, 255)).astype(np.uint8)
    out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    if rng.random() < 0.3:
        out = np.ascontiguousarray(out[:, :, rng.sample([0, 1, 2], 3)])
    if rng.random() < 0.3:
        tint = np.array([rng.randint(0, 255) for _ in range(3)], np.float32)
        strength = rng.uniform(0.1, 0.35)
        out = (out.astype(np.float32) * (1 - strength) + tint * strength).astype(np.uint8)
    if rng.random() < 0.2:
        step = 256 // rng.choice((4, 6, 8))
        out = np.clip((out // step) * step + step // 2, 0, 255).astype(np.uint8)
    return out


def photo_collage(photos: Sequence[Path], width: int, height: int, rng: random.Random) -> np.ndarray:
    """Panels cut from random photos (half of them recoloured), like a patchwork playmat."""
    layout = rng.choice(("columns", "rows", "grid"))

    def cuts(length: int, n: int) -> List[int]:
        inner = [round(length * i / n + rng.uniform(-0.15, 0.15) * length / n) for i in range(1, n)]
        return [0, *inner, length]

    xs = cuts(width, rng.randint(2, 4)) if layout == "columns" else \
        cuts(width, 2) if layout == "grid" else [0, width]
    ys = cuts(height, rng.randint(2, 4)) if layout == "rows" else \
        cuts(height, 2) if layout == "grid" else [0, height]
    canvas = np.empty((height, width, 3), np.uint8)
    for y0, y1 in zip(ys, ys[1:]):
        for x0, x1 in zip(xs, xs[1:]):
            panel = photo_crop(load_photo(rng.choice(photos)), x1 - x0, y1 - y0, rng)
            canvas[y0:y1, x0:x1] = recolor_photo(panel, rng) if rng.random() < 0.5 else panel
    return canvas


SYNTHETIC_STYLES = ("playmat_gradient", "wood_grain", "textured_solid", "cluttered_mat")
PHOTO_STYLES = ("photo_recolor", "photo_collage")  # synthetic, but built from your photos


def make_background(photos: Sequence[Path], width: int, height: int, photo_probability: float,
                    rng: random.Random) -> Tuple[np.ndarray, str]:
    """(background, source). With photos, `photo_probability` of scenes use a real photo as is;
    the rest are synthetic, drawn evenly from the four generated styles plus recoloured
    photos and photo collages. Without photos every scene uses a generated style."""
    if photos and rng.random() < photo_probability:
        path = rng.choice(photos)
        return photo_crop(load_photo(path), width, height, rng), f"photo:{path.name}"
    style = rng.choice(SYNTHETIC_STYLES + (PHOTO_STYLES if photos else ()))
    if style == "photo_recolor":
        path = rng.choice(photos)
        return recolor_photo(photo_crop(load_photo(path), width, height, rng), rng), \
            f"photo_recolor:{path.name}"
    if style == "photo_collage":
        return photo_collage(photos, width, height, rng), "photo_collage"
    return generate_synthetic_background(width, height, rng, style), f"synthetic:{style}"


def generate_synthetic_background(width: int, height: int, rng: random.Random,
                                  style: str | None = None) -> np.ndarray:
    """A playmat gradient, wood grain, textured solid or cluttered mat surface."""
    style = style or rng.choice(SYNTHETIC_STYLES)
    np_rng = np.random.default_rng(rng.randrange(2**32))
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    theta = rng.uniform(0, math.pi)  # gradient / grain direction
    along = x * math.cos(theta) + y * math.sin(theta)

    if style == "playmat_gradient":
        c1 = np.array([rng.randint(20, 180) for _ in range(3)], np.float32)
        c2 = np.array([rng.randint(20, 180) for _ in range(3)], np.float32)
        t = ((along - along.min()) / (np.ptp(along) + 1e-6))[..., None]
        bg = c1 * (1.0 - t) + c2 * t
    elif style == "wood_grain":
        base = np.array([rng.randint(35, 75), rng.randint(65, 115), rng.randint(105, 165)], np.float32)
        wobble = cv2.GaussianBlur(np_rng.normal(0, 1, (height, width)).astype(np.float32), (0, 0), 40)
        wobble *= rng.uniform(10, 40) / (wobble.std() + 1e-6)
        wave = np.sin((along + wobble) * rng.uniform(0.03, 0.12)) * rng.uniform(8.0, 22.0)
        bg = base + wave[..., None]
    else:
        bg = np.empty((height, width, 3), np.float32)
        bg[:] = [rng.randint(25, 215) for _ in range(3)]
        if style == "cluttered_mat":
            # Dice, lore counters, tokens: never card-shaped, so they teach what isn't a card
            bg8 = bg.astype(np.uint8)
            for _ in range(rng.randint(3, 10)):
                color = [rng.randint(10, 245) for _ in range(3)]
                cx, cy = rng.randint(0, width), rng.randint(0, height)
                r = int(min(width, height) * rng.uniform(0.015, 0.055))
                if rng.random() < 0.5:
                    cv2.circle(bg8, (cx, cy), r, color, -1, cv2.LINE_AA)
                else:
                    box = cv2.boxPoints(((cx, cy), (2 * r, 2 * r), rng.uniform(0, 90))).astype(np.int32)
                    cv2.fillConvexPoly(bg8, box, color, cv2.LINE_AA)
            bg = bg8.astype(np.float32)

    noise = np_rng.normal(0, rng.uniform(3.0, 10.0), bg.shape)
    return np.clip(bg + noise, 0, 255).astype(np.uint8)


# ==============================================================================
# Placement
# ==============================================================================
def card_quad(center: Tuple[float, float], card_w: float, aspect: float, angle_deg: float) -> np.ndarray:
    """The card's 4 corners [TL, TR, BR, BL] as printed, rotated about its centre."""
    card_h = card_w / aspect
    quad = np.array([[-card_w / 2, -card_h / 2], [card_w / 2, -card_h / 2],
                     [card_w / 2, card_h / 2], [-card_w / 2, card_h / 2]], np.float32)
    a = math.radians(angle_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], np.float32)
    return quad @ rot.T + np.array(center, np.float32)


def covered_fractions(quads: Sequence[np.ndarray]) -> List[float]:
    """For each card (drawn in list order), the fraction of it covered by cards drawn later."""
    fractions = []
    for i, quad in enumerate(quads):
        area = cv2.contourArea(quad)
        covered = sum(cv2.intersectConvexConvex(quad, later)[0] for later in quads[i + 1:])
        fractions.append(covered / area if area > 0 else 1.0)
    return fractions


OVERLAP_LAYOUTS = ("cluster", "fan")


def choose_layout(settings: SceneSettings, rng: random.Random) -> str:
    """'scatter', or with overlap_layout_probability one of the game-like OVERLAP_LAYOUTS."""
    return rng.choice(OVERLAP_LAYOUTS) if rng.random() < settings.overlap_layout_probability else "scatter"


def fits(quads: Sequence[np.ndarray], quad: np.ndarray, width: int, height: int,
         max_covered: float, margin: float = 2.0) -> bool:
    """`quad` lies inside the canvas, and drawing it on top leaves no card more than max_covered hidden."""
    lo, hi = quad.min(axis=0), quad.max(axis=0)
    if lo[0] < margin or lo[1] < margin or hi[0] > width - margin or hi[1] > height - margin:
        return False
    return max(covered_fractions([*quads, quad])) <= max_covered


def place_cards(width: int, height: int, count: int, settings: SceneSettings,
                rng: random.Random, layout: str = "scatter") -> List[np.ndarray]:
    """Up to `count` card quads in drawing order (later cards lie on top), every card in frame
    and none hidden more than max_covered_fraction.

    scatter: independent random size, position and rotation per card.
    cluster: one card size per scene (one camera distance); most cards are pushed against an
        earlier card (square to it, exerted at 90 degrees or upside down) and offset by a fraction
        of a card: rows in play, stacks and piles, so cards overlap a lot.
    fan: a fanned hand of 3-8 cards around one pivot, then the rest as in cluster.
    """
    short = min(width, height)
    # Crowded scenes use smaller cards so they still fit
    min_w = short * (0.11 if count > 10 else 0.15)
    max_w = short * (0.20 if count > 10 else 0.30)
    base_w = rng.uniform(min_w, max_w)
    quads: List[np.ndarray] = []
    poses: List[Tuple[float, float, float, float]] = []  # centre x, centre y, width, angle

    def add(cx: float, cy: float, card_w: float, angle: float) -> None:
        quad = card_quad((cx, cy), card_w, settings.card_aspect, angle)
        if fits(quads, quad, width, height, settings.max_covered_fraction):
            quads.append(quad)
            poses.append((cx, cy, card_w, angle))

    if layout == "fan":
        pivot = (rng.uniform(0.25, 0.75) * width, rng.uniform(0.3, 0.8) * height)
        step = rng.uniform(10.0, 22.0)
        n = min(count, rng.randint(3, 8))
        first = rng.uniform(-180.0, 180.0) - step * (n - 1) / 2
        # Pivot below the card centres, so the cards' lower corners bunch together
        radius = base_w / settings.card_aspect * rng.uniform(0.3, 0.6)
        for k in range(n):
            angle = first + k * step
            a = math.radians(angle)
            # A card's "up" direction at angle a is (sin a, -cos a), as card_quad rotates it
            add(pivot[0] + radius * math.sin(a), pivot[1] - radius * math.cos(a), base_w, angle)

    for _ in range(count * 4):
        if len(quads) >= count:
            break
        if layout != "scatter" and poses and rng.random() < 0.8:
            ax, ay, aw, angle = rng.choice(poses)
            card_w = aw * rng.uniform(0.95, 1.05)
            turn = rng.choice((0.0, 0.0, 90.0, -90.0, 180.0)) + rng.gauss(0.0, 6.0)
            dist = rng.uniform(0.3, 1.0) * card_w / settings.card_aspect
            d = rng.uniform(-math.pi, math.pi)
            add(ax + dist * math.cos(d), ay + dist * math.sin(d), card_w, angle + turn)
        else:
            card_w = rng.uniform(min_w, max_w) if layout == "scatter" else base_w * rng.uniform(0.9, 1.1)
            add(rng.uniform(0, width), rng.uniform(0, height), card_w, rng.uniform(-180.0, 180.0))
    return quads


# ==============================================================================
# Occluders
# ==============================================================================
SKIN_TONES = ((190, 210, 245), (150, 180, 225), (110, 150, 205), (80, 115, 165), (55, 80, 120))  # BGR
OCCLUDER_KINDS = ("hand", "die", "token")


def occluder_polygon(kind: str, center: np.ndarray, card_w: float, rng: random.Random) -> np.ndarray:
    """A convex polygon (N x 2): a hand / finger (long ellipse), die (square) or token (disc)."""
    if kind == "die":
        side = card_w * rng.uniform(0.2, 0.35)
        return cv2.boxPoints(((float(center[0]), float(center[1])), (side, side),
                              rng.uniform(0, 90))).astype(np.float32)
    if kind == "hand":
        rx, ry = card_w * rng.uniform(0.3, 0.6), card_w * rng.uniform(0.8, 1.6)
    else:
        rx = ry = card_w * rng.uniform(0.12, 0.25)
    t = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    a = rng.uniform(0, math.pi)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return (np.stack([rx * np.cos(t), ry * np.sin(t)], axis=1) @ rot.T + center).astype(np.float32)


def place_occluders(quads: Sequence[np.ndarray], settings: SceneSettings,
                    rng: random.Random) -> List[Dict[str, Any]]:
    """With occluder_probability, 1-3 hands / dice / tokens over or at the edge of cards.

    One is kept only if no card ends up more than max_covered_fraction hidden by later cards and
    objects together. A hand may reach in from outside the frame.
    """
    if not quads or rng.random() >= settings.occluder_probability:
        return []
    card_w = float(np.median([np.linalg.norm(q[1] - q[0]) for q in quads]))
    wanted = rng.randint(1, 3)
    occluders: List[Dict[str, Any]] = []
    for _ in range(wanted * 6):
        if len(occluders) >= wanted:
            break
        kind = rng.choice(OCCLUDER_KINDS)
        quad = rng.choice(quads)
        middle = quad.mean(axis=0)
        # Somewhere between the card's middle and a little past one of its corners
        center = middle + (quad[rng.randrange(4)] - middle) * rng.uniform(0.3, 1.3)
        poly = occluder_polygon(kind, center, card_w, rng)
        shapes = [*quads, *(o["poly"] for o in occluders), poly]
        if max(covered_fractions(shapes)[:len(quads)]) > settings.max_covered_fraction:
            continue
        if kind == "hand":
            color = np.array(rng.choice(SKIN_TONES), np.float32) * rng.uniform(0.85, 1.1)
        elif kind == "die" and rng.random() < 0.5:
            color = np.full(3, 235.0, np.float32)
        else:
            color = np.array([rng.randint(15, 240) for _ in range(3)], np.float32)
        occluders.append({"kind": kind, "poly": poly, "color": color})
    return occluders


def draw_occluder(canvas: np.ndarray, poly: np.ndarray, color: np.ndarray, rng: random.Random) -> None:
    """A solid object with a soft drop shadow, lit brighter toward its middle, plus texture noise.
    Only the region around it is processed."""
    ch, cw = canvas.shape[:2]
    size = float(np.ptp(poly, axis=0).max())
    pad = size * 0.1 + 4
    x0, y0 = np.maximum(np.floor(poly.min(axis=0) - pad), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(poly.max(axis=0) + pad), (cw, ch)).astype(int)
    if x1 <= x0 or y1 <= y0:
        return
    roi = canvas[y0:y1, x0:x1]
    mask8 = np.zeros(roi.shape[:2], np.uint8)
    cv2.fillPoly(mask8, [np.round(poly - (x0, y0)).astype(np.int32)], 255, cv2.LINE_AA)
    mask = mask8.astype(np.float32) / 255.0

    shift = size * 0.03 + 2
    shadow = cv2.warpAffine(mask, np.float32([[1, 0, shift], [0, 1, shift]]), mask.shape[::-1])
    shadow = cv2.GaussianBlur(shadow, (0, 0), max(1.0, size * 0.03)) * rng.uniform(0.25, 0.45)
    out = roi.astype(np.float32) * (1.0 - shadow[..., None])

    depth = cv2.distanceTransform((mask8 > 127).astype(np.uint8), cv2.DIST_L2, 5)
    shade = 0.7 + 0.4 * np.clip(depth / (depth.max() + 1e-6), 0, 1)
    noise = np.random.default_rng(rng.randrange(2**32)).normal(0, 6.0, out.shape)
    fill = color * shade[..., None] + noise
    out = fill * mask[..., None] + out * (1.0 - mask[..., None])
    roi[:] = np.clip(out, 0, 255).astype(np.uint8)


def project_quads(quads: List[np.ndarray], width: int, height: int,
                  rng: random.Random) -> List[np.ndarray]:
    """One shared tilted-camera view (perspective + rotation), refit so every card stays in frame."""
    src = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    strength = rng.uniform(0.0, 0.18)
    dst = src + np.array([[rng.uniform(-1, 1) * width * strength,
                           rng.uniform(-1, 1) * height * strength] for _ in range(4)], np.float32)
    transform = np.eye(3)
    transform[:2] = cv2.getRotationMatrix2D((width / 2, height / 2), rng.uniform(-35, 35), 1.0)
    transform = transform @ cv2.getPerspectiveTransform(src, dst)

    projected = [cv2.perspectiveTransform(q[None].astype(np.float64), transform)[0] for q in quads]
    points = np.concatenate(projected)
    lo, hi = points.min(axis=0), points.max(axis=0)
    margin = min(width, height) * 0.02
    scale = min(1.0, (width - 2 * margin) / (hi[0] - lo[0]), (height - 2 * margin) / (hi[1] - lo[1]))
    center = (lo + hi) / 2
    fit = np.array([[scale, 0, width / 2 - scale * center[0]],
                    [0, scale, height / 2 - scale * center[1]], [0, 0, 1]])
    return [cv2.perspectiveTransform(q[None].astype(np.float64), fit @ transform)[0].astype(np.float32)
            for q in quads]


# ==============================================================================
# Rendering
# ==============================================================================
def composite_card(canvas: np.ndarray, card_rgba: np.ndarray, quad: np.ndarray,
                   rng: random.Random, sleeved: bool,
                   sleeve_scale: Tuple[float, float] = (1.025, 1.05),
                   sleeve_opacity: Tuple[float, float] = (0.6, 1.0)) -> None:
    """Warp a BGRA card onto `canvas` at exactly `quad`, with a soft drop shadow and sleeve rim.

    Only the region around the card is processed. The label is `quad` itself: shadow and
    sleeve rim lie outside it.
    """
    th, tw = card_rgba.shape[:2]
    ch, cw = canvas.shape[:2]
    card_px = float(np.linalg.norm(quad[1] - quad[0]))
    pad = card_px * 0.1 + 4
    x0, y0 = np.maximum(np.floor(quad.min(axis=0) - pad), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(quad.max(axis=0) + pad), (cw, ch)).astype(int)
    roi = canvas[y0:y1, x0:x1]
    local = (quad - np.array([x0, y0], np.float32)).astype(np.float32)
    size = (roi.shape[1], roi.shape[0])

    # Pixel centres run 0..w-1, so the card's outer edges sit at -0.5 and w-0.5
    src = np.array([[-0.5, -0.5], [tw - 0.5, -0.5], [tw - 0.5, th - 0.5], [-0.5, th - 0.5]], np.float32)
    matrix = cv2.getPerspectiveTransform(src, local)
    alpha = card_rgba[:, :, 3].astype(np.float32) / 255.0
    warped_alpha = cv2.warpPerspective(alpha, matrix, size, flags=cv2.INTER_LINEAR)
    warped = cv2.warpPerspective(card_rgba[:, :, :3].astype(np.float32) * alpha[..., None], matrix,
                                 size, flags=cv2.INTER_AREA)
    out = roi.astype(np.float32)

    # Soft drop shadow: the card's own (rounded) silhouette, shifted down-right and blurred
    dx, dy = card_px * 0.012 + 1, card_px * 0.018 + 2
    shadow = cv2.warpAffine(warped_alpha, np.float32([[1, 0, dx], [0, 1, dy]]), size)
    shadow = cv2.GaussianBlur(shadow, (0, 0), max(1.0, card_px * 0.01)) * rng.uniform(0.18, 0.35)
    out *= 1.0 - shadow[..., None]

    if sleeved:
        # Coloured-back sleeves show a thin rim of colour around the card
        center = local.mean(axis=0)
        rim = np.round((local - center) * rng.uniform(*sleeve_scale) + center).astype(np.int32)
        rim_mask = np.zeros(out.shape[:2], np.float32)
        cv2.fillConvexPoly(rim_mask, rim, 1.0, cv2.LINE_AA)
        color = np.array(rng.choice(SLEEVE_COLORS), np.float32)
        rim_mask *= rng.uniform(*sleeve_opacity)
        out = out * (1 - rim_mask[..., None]) + color * rim_mask[..., None]

    out = warped + out * (1.0 - warped_alpha[..., None])
    roi[:] = np.clip(out, 0, 255).astype(np.uint8)


def degrade_full_scene(scene: np.ndarray, rng: random.Random,
                       profile: Optional[DegradeProfile] = None) -> np.ndarray:
    """Cast shadow, uneven lighting, white balance, low resolution, blur, sensor noise and JPEG
    artefacts (corruption.yaml, via SceneSettings.degrade)."""
    return Corruptor(rng).random_degrade(scene, profile)


# ==============================================================================
# Scenes
# ==============================================================================
def obb_label_line(quad: np.ndarray, width: int, height: int, class_id: int = 0) -> str:
    """`class x1 y1 ... x4 y4`, corners normalized to [0, 1] by the canvas size."""
    norm = np.clip(np.asarray(quad, np.float64) / (width, height), 0.0, 1.0)
    return f"{class_id} " + " ".join(f"{v:.6f}" for v in norm.reshape(-1))


def render_scene(index: int, seed: int, card_paths: Sequence[Path], backgrounds: Sequence[Path],
                 settings: SceneSettings) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Render one scene. Returns (BGR image, record of its cards' scans and corners)."""
    rng = random.Random(f"{seed}:{index}")
    width, height = canvas_size(settings.imgsz, rng)
    canvas, bg_source = make_background(backgrounds, width, height,
                                        settings.photo_background_probability, rng)

    count = 0 if rng.random() < settings.empty_scene_probability else rng.randint(1, settings.max_cards)
    layout = choose_layout(settings, rng)
    quads = place_cards(width, height, count, settings, rng, layout) if count else []
    tilted = bool(quads) and rng.random() < settings.camera_view_probability
    if tilted:
        quads = project_quads(quads, width, height, rng)
    # In image space, after the camera tilt, so the coverage check sees what the camera sees
    occluders = place_occluders(quads, settings, rng)

    cards = []
    for quad, path in zip(quads, rng.sample(list(card_paths), k=len(quads))):
        on_screen_h = max(np.linalg.norm(quad[3] - quad[0]), np.linalg.norm(quad[2] - quad[1]))
        card = create_rounded_card_rgba(load_card(Path(path), on_screen_h), settings.corner_radius_ratio)
        card = apply_card_lighting_and_glare(card, settings, rng)
        sleeved = rng.random() < settings.sleeve_probability
        composite_card(canvas, card, quad, rng, sleeved, settings.sleeve_scale, settings.sleeve_opacity)
        cards.append({"scan": Path(path).as_posix(), "sleeved": sleeved,
                      "quad": np.round(quad, 3).tolist()})

    for occ in occluders:
        draw_occluder(canvas, occ["poly"], occ["color"], rng)

    record = {"width": width, "height": height, "background": bg_source, "layout": layout,
              "tilted": tilted, "cards": cards,
              "occluders": [{"kind": o["kind"], "poly": np.round(o["poly"], 1).tolist()}
                            for o in occluders]}
    return degrade_full_scene(canvas, rng, settings.degrade), record


def scene_labels(record: Dict[str, Any]) -> str:
    """The YOLO-OBB label file for a scene (empty for card-free scenes)."""
    return "".join(obb_label_line(np.array(c["quad"]), record["width"], record["height"]) + "\n"
                   for c in record["cards"])


def draw_labels(image: np.ndarray, record: Dict[str, Any]) -> np.ndarray:
    """Preview: each label in green, its TL corner (card as printed) marked red, occluders blue."""
    view = image.copy()
    t = max(2, round(min(view.shape[:2]) / 400))
    for occ in record.get("occluders", []):
        poly = np.round(np.array(occ["poly"])).astype(np.int32)
        cv2.polylines(view, [poly], True, (255, 0, 0), t, cv2.LINE_AA)
    for card in record["cards"]:
        quad = np.round(np.array(card["quad"])).astype(np.int32)
        cv2.polylines(view, [quad], True, (0, 255, 0), t, cv2.LINE_AA)
        cv2.circle(view, tuple(int(v) for v in quad[0]), t * 3, (0, 0, 255), -1)
    return view


# ==============================================================================
# Dataset
# ==============================================================================
_WORKER: Dict[str, Any] = {}  # set once per worker process, so each task only sends an index


def _init_worker(card_paths: List[Path], backgrounds: List[Path], settings: SceneSettings) -> None:
    cv2.setNumThreads(1)  # one scene per process already fills every core
    _WORKER.update(card_paths=card_paths, backgrounds=backgrounds, settings=settings)


def _render_to_disk(job: Tuple[str, int, int, Path, int, str, int]) -> Dict[str, Any]:
    split, index, seed, out_dir, preview, fmt, quality = job
    image, record = render_scene(index, seed, _WORKER["card_paths"], _WORKER["backgrounds"],
                                 _WORKER["settings"])
    stem = f"{split}_{index:05d}"
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality] if fmt == "jpg" else []
    if not cv2.imwrite(str(out_dir / split / "images" / f"{stem}.{fmt}"), image, params):
        raise OSError(f"Could not write {stem}.{fmt}")
    (out_dir / split / "labels" / f"{stem}.txt").write_text(scene_labels(record), encoding="utf-8")
    if index < preview:
        cv2.imwrite(str(out_dir / "preview" / f"{stem}.jpg"), draw_labels(image, record))
    return {"scene": stem, "seed": seed, **record}


def build_split(pool: ProcessPoolExecutor, split: str, count: int, seed: int, out_dir: Path,
                preview: int, fmt: str, quality: int) -> None:
    for sub in ("images", "labels"):
        (out_dir / split / sub).mkdir(parents=True, exist_ok=True)
    jobs = [(split, i, seed, out_dir, preview, fmt, quality) for i in range(count)]
    with (out_dir / f"{split}_scenes.jsonl").open("w", encoding="utf-8") as manifest:
        # map keeps scene order, so the manifest lines up with the file names
        for record in tqdm(pool.map(_render_to_disk, jobs, chunksize=8), total=count,
                           desc=split, unit="scene"):
            manifest.write(json.dumps(record) + "\n")


def write_dataset_yaml(out_dir: Path) -> Path:
    names = "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASS_NAMES))
    yaml_path = out_dir / "lorcana_obb.yaml"
    yaml_path.write_text(
        "# Written by scripts/02b_generate_detector_scenes.py\n"
        f"path: {json.dumps(out_dir.resolve().as_posix())}\n"
        + "".join(f"{split}: {split}/images\n" for split in SPLITS)
        + f"names:\n{names}", encoding="utf-8")
    return yaml_path


def main() -> None:
    cfg = load_project_config()
    train_cfg = cfg.paths["detector_training"]
    gen = load_yaml(CONFIG_DIR / "generate.yaml")["detector_scenes"]
    try:
        corruption = CorruptionSettings.load()
    except (TypeError, ValueError) as exc:
        sys.exit(f"configs/corruption.yaml: {exc}")
    profile = corruption.profile
    d = {**gen, "max_covered_fraction": profile.max_covered_fraction,  # flag defaults
         "occluder_probability": profile.occluder_probability,
         "glare_probability": profile.glare_probability,
         "sleeve_probability": corruption.sleeve_probability}

    parser = argparse.ArgumentParser(description="Generate a synthetic YOLO-OBB dataset of Lorcana cards.")
    parser.add_argument("--images-dir", type=Path, default=cfg.path("database", "reference_images_dir"))
    parser.add_argument("--backgrounds-dir", type=Path, default=cfg.resolve_path(train_cfg["backgrounds_dir"]))
    parser.add_argument("--out-dir", type=Path, default=cfg.resolve_path(train_cfg["dataset_dir"]))
    for split in SPLITS:
        parser.add_argument(f"--{split}-count", type=int, default=int(gen[f"{split}_count"]),
                            help=f"{split} scenes (default: generate.yaml detector_scenes.{split}_count)")
    parser.add_argument("--format", choices=("jpg", "png"), default=str(gen["format"]))
    parser.add_argument("--quality", type=int, default=int(gen["quality"]),
                        help="JPEG quality of the saved scenes (default: generate.yaml)")
    parser.add_argument("--imgsz", type=int, default=int(d["imgsz"]), help="Long side of each scene")
    parser.add_argument("--max-cards", type=int, default=int(d["max_cards"]))
    parser.add_argument("--max-covered", type=float, default=float(d["max_covered_fraction"]),
                        help="Largest fraction of a card other cards and objects may cover")
    parser.add_argument("--overlap-layout-probability", type=float, default=float(d["overlap_layout_probability"]),
                        help="Share of scenes laid out as stacks / rows / fans instead of a scatter")
    parser.add_argument("--occluder-probability", type=float, default=float(d["occluder_probability"]),
                        help="Share of scenes with hands, dice or tokens over cards")
    parser.add_argument("--glare-probability", type=float, default=float(d["glare_probability"]))
    parser.add_argument("--sleeve-probability", type=float, default=float(d["sleeve_probability"]))
    parser.add_argument("--camera-view-probability", type=float, default=float(d["camera_view_probability"]))
    parser.add_argument("--empty-scene-probability", type=float, default=float(d["empty_scene_probability"]))
    parser.add_argument("--photo-background-probability", type=float,
                        default=float(d["photo_background_probability"]),
                        help="Share of scenes on a real background photo; the rest are synthetic")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--preview", type=int, default=12, help="Save the first N train scenes with labels drawn")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing dataset in --out-dir")
    args = parser.parse_args()
    counts = {split: getattr(args, f"{split}_count") for split in SPLITS}
    seeds = {split: int(gen["split_seeds"][split]) for split in SPLITS}
    if len(set(seeds.values())) < len(seeds):
        sys.exit(f"generate.yaml detector_scenes.split_seeds must differ per split, got {seeds}")
    if min(counts.values()) <= 0:
        parser.error(f"Every split needs at least one scene, got {counts}")

    settings = SceneSettings(
        imgsz=args.imgsz, max_cards=args.max_cards, max_covered_fraction=args.max_covered,
        overlap_layout_probability=args.overlap_layout_probability,
        occluder_probability=args.occluder_probability,
        card_aspect=float(gen["card_aspect"]),
        corner_radius_ratio=float(gen["corner_radius_ratio"]),
        glare_probability=args.glare_probability, sleeve_probability=args.sleeve_probability,
        camera_view_probability=args.camera_view_probability,
        empty_scene_probability=args.empty_scene_probability,
        photo_background_probability=args.photo_background_probability,
        glare_opacity=profile.glare_opacity, card_contrast=corruption.card_contrast,
        card_brightness=corruption.card_brightness, sleeve_scale=corruption.sleeve_scale,
        sleeve_opacity=corruption.sleeve_opacity, degrade=corruption.scene_profile())
    try:
        settings.validate()
    except ValueError as exc:
        parser.error(str(exc))

    card_paths = load_card_paths(args.images_dir)
    if len(card_paths) < settings.max_cards:
        sys.exit(f"Only {len(card_paths)} card scans in {args.images_dir}; "
                 "run scripts/01_ingest_catalog.py first")
    found = load_card_paths(args.backgrounds_dir) if args.backgrounds_dir.is_dir() else []
    backgrounds, skipped = usable_photos(found)
    if skipped:
        print(f"Skipping {len(skipped)} of {len(found)} files in {args.backgrounds_dir}:")
        for path, reason in skipped[:10]:
            print(f"  {path.relative_to(args.backgrounds_dir)}: {reason}")
        if len(skipped) > 10:
            print(f"  ... and {len(skipped) - 10} more")

    # Never mix scenes from two runs: stale files from a larger earlier run would stay behind
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        if not args.overwrite:
            sys.exit(f"{args.out_dir} already has a dataset; pass --overwrite to replace it")
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True)
    if args.preview:
        (args.out_dir / "preview").mkdir()

    if backgrounds:
        share = round(settings.photo_background_probability * 100)
        bg_text = (f"{len(backgrounds)} background photos ({share}% of scenes; the rest synthetic, "
                   "incl. recoloured photos and collages)")
    else:
        bg_text = f"no photos in {args.backgrounds_dir} (synthetic backgrounds only)"
    print(f"{len(card_paths)} card scans, {bg_text}, {args.workers} workers -> {args.out_dir}")
    print("Scenes: " + " / ".join(f"{n} {split}" for split, n in counts.items()))
    with ProcessPoolExecutor(args.workers, initializer=_init_worker,
                             initargs=(card_paths, backgrounds, settings)) as pool:
        for split, n in counts.items():
            build_split(pool, split, n, seeds[split], args.out_dir,
                        args.preview if split == "train" else 0, args.format, args.quality)

    yaml_path = write_dataset_yaml(args.out_dir)
    print(f"Dataset ready -> {yaml_path}\nTrain with: python scripts/02c_train_yolo_obb.py")


if __name__ == "__main__":
    main()
```

### `scripts/02c_train_yolo_obb.py`

```python
"""Train an Ultralytics YOLO26 OBB card detector on the synthetic dataset from 02b_generate_detector_scenes.py.

    python scripts/02c_train_yolo_obb.py                                  # yolo26n-obb, settings from configs/train.yaml
    python scripts/02c_train_yolo_obb.py --base-model models/best.pt --epochs 20   # fine-tune an existing detector
    python scripts/02c_train_yolo_obb.py --resume results/detector_runs/lorcana_yolo26/weights/last.pt

The best weights are copied to models/best.pt (paths.yaml models.yolo_obb_weights), the weights
YOLOOBBDetector (src/detection/yolo_obb.py) loads, so the sandbox and benchmark use the new
model straight away. The full Ultralytics run folder (last.pt, best.pt, plots, logs) is kept in
results/detector_runs/<name>/ (a repeated --name gets a numbered suffix: lorcana_yolo262, ...),
which an interrupted run needs for --resume. The pretrained checkpoint (yolo26n-obb.pt) is
downloaded once into results/detector_runs/ and reused by later runs.

Starts from Ultralytics' pretrained YOLO26 OBB weights. Epochs, patience, batch, workers, run
name and augmentation come from configs/train.yaml yolo_obb (flags override them for one run).
Augmentations that make no sense here are off there: mosaic / mixup, since every scene is
already a composite of up to 20 overlapping cards, and flips, since a mirrored card doesn't
exist. Rotation, scale and brightness jitter stay on, lightly. --imgsz defaults to benchmark.yaml detectors.yolo_obb.imgsz (640), the size
YOLOOBBDetector runs at, so the model is trained at the size it is used at. If you train at a
different size, change benchmark.yaml to match.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

# Make `src` importable when run as a script from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src  # noqa: F401  (sets the MPS fallback before torch is imported)

# isort: split
from src.utils.config import CONFIG_DIR, load_project_config, load_yaml
from src.utils.device import get_device


def ultralytics_device(requested: str) -> str:
    """'auto' / 'cuda' / 'mps' / 'cpu' -> what Ultralytics expects ('0' for the first GPU)."""
    device = get_device(None if requested == "auto" else requested)
    return str(device.index or 0) if device.type == "cuda" else device.type


def resolve_base_model(name: str, root_dir: Path, cache_dir: Path) -> str:
    """A local checkpoint path is used as is; an official name (yolo26n-obb.pt) is looked up in
    cache_dir, and if it isn't there yet Ultralytics downloads it there, so later runs reuse it."""
    for candidate in (Path(name), root_dir / name):
        if candidate.is_file():
            return str(candidate.resolve())
    return str(cache_dir / Path(name).name)


def save_best(save_dir: Path, weights_path: Path) -> None:
    best = save_dir / "weights" / "best.pt"
    if not best.is_file():
        sys.exit(f"Training produced no best.pt in {best.parent}; {weights_path} left unchanged")
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, weights_path)
    print(f"Saved YOLO26 OBB best weights -> {weights_path}")


def main() -> None:
    cfg = load_project_config()
    train_cfg = cfg.paths["detector_training"]
    weights_path = cfg.path("models", "yolo_obb_weights")
    train = load_yaml(CONFIG_DIR / "train.yaml")["yolo_obb"]

    parser = argparse.ArgumentParser(description="Train Ultralytics YOLO26 OBB on synthetic Lorcana cards.")
    parser.add_argument("--data", type=Path,
                        default=cfg.resolve_path(train_cfg["dataset_dir"]) / "lorcana_obb.yaml")
    parser.add_argument("--base-model", default=train_cfg["base_model"],
                        help="yolo26n-obb.pt (default) or a local checkpoint")
    parser.add_argument("--epochs", type=int, default=int(train["epochs"]),
                        help="Most passes over the train scenes (default: train.yaml)")
    parser.add_argument("--patience", type=int, default=int(train["patience"]),
                        help="Stop early after this many epochs without a better val score (0 = never)")
    parser.add_argument("--imgsz", type=int, default=int(cfg.benchmark["detectors"]["yolo_obb"]["imgsz"]),
                        help="Training size; defaults to the size the detector runs at (benchmark.yaml)")
    parser.add_argument("--batch", type=int, default=int(train["batch"]), help="-1 = CUDA auto-batch")
    parser.add_argument("--workers", type=int, default=int(train["workers"]))
    parser.add_argument("--device", default=str(cfg.benchmark["runtime"]["device"]),
                        help="auto, cuda, mps or cpu")
    parser.add_argument("--name", default=str(train["name"]), help="Run folder name in runs_dir")
    parser.add_argument("--resume", type=Path, help="last.pt of an interrupted run")
    args = parser.parse_args()
    if args.epochs <= 0 or args.imgsz <= 0 or args.workers < 0 or args.patience < 0:
        parser.error("--epochs and --imgsz must be positive, --workers and --patience >= 0")
    if args.resume and not args.resume.is_file():
        parser.error(f"No checkpoint at {args.resume}")
    if not args.resume and not args.data.is_file():
        sys.exit(f"No dataset config at {args.data}\n"
                 "Generate one first: python scripts/02b_generate_detector_scenes.py")

    augment = dict(train.get("augment") or {})
    from ultralytics import YOLO  # heavy: only once the arguments are known to be good

    device = ultralytics_device(args.device)
    runs_dir = cfg.resolve_path(train_cfg["runs_dir"])
    resume = args.resume.resolve() if args.resume else None
    data = args.data.resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)
    base_model = None if resume else resolve_base_model(args.base_model, cfg.root_dir, runs_dir)
    cwd = Path.cwd()
    # Ultralytics drops helper files in the working directory (e.g. the AMP-check model on
    # CUDA), so train from inside runs_dir rather than the project root
    os.chdir(runs_dir)
    try:
        if resume:
            print(f"Resuming {resume} on device={device}")
            results = YOLO(str(resume)).train(resume=True, device=device)
        else:
            print(f"Training {Path(base_model).name} on device={device} | data={data}")
            results = YOLO(base_model).train(
                data=str(data), epochs=args.epochs, patience=args.patience or args.epochs,
                imgsz=args.imgsz, batch=args.batch,
                workers=args.workers, device=device,
                project=str(runs_dir), name=args.name,
                **augment,  # train.yaml yolo_obb.augment
            )
        save_best(Path(results.save_dir), weights_path)
        print(f"Run folder -> {results.save_dir}")
    finally:
        os.chdir(cwd)


if __name__ == "__main__":
    main()
```

### `scripts/03a_capture_video.py`

```python

```

### `scripts/03b_live_sandbox.py`

```python
"""Live (or still-image) debugger for the Stage 1 detectors and Stage 2 identifiers.

    # Auto-detects usb_webcam_1080p on Windows / iphone_16 on macOS.
    # Defaults: --detector yolo_obb, and every live-usable identifier side by side
    python scripts/03b_live_sandbox.py --mode full
    python scripts/03b_live_sandbox.py --mode identifier
    python scripts/03b_live_sandbox.py --mode detector

    # One identifier / another detector
    python scripts/03b_live_sandbox.py --mode identifier --identifier ocr
    python scripts/03b_live_sandbox.py --mode full --detector classical --identifier dinov3

    # Run on photos instead of a camera (a file or a folder of them)
    python scripts/03b_live_sandbox.py --mode full --image tests/images

Modes:
    detector   outlines every detected card and shows the rectified crops
    identifier  identifies the card held inside the on-screen guide (or a whole card image)
    full        detects every card, then identifies each rectified crop

Without --identifier, the identifiers take turns on the newest crop(s) in one background
process, so each one's latency is measured without the others competing for the CPU / GPU.
The *_exhaustive identifiers are left out: one pass takes 40 s to 2 min.

Keys: q / Esc quits. With --image, any other key moves to the next image.
"""
from __future__ import annotations

import argparse
import math
import os
import platform
import sys
import threading
import time
from collections import Counter
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Make `src` importable when run as a script from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detection.base import DetectedCard

# Shared with the benchmark, so the sandbox and 04a build every module the same way
from src.evaluation.harness import DETECTORS, IDENTIFIERS, build_detector, build_identifier
from src.identification.base import BaseIdentifier, IdentificationResult
from src.utils.config import ProjectConfig, load_project_config
from src.utils.db import CardDatabase

# Default (no --identifier): every identifier fast enough to run live (exhaustive passes take minutes)
ALL_IDENTIFIERS = [n for n in IDENTIFIERS if not n.endswith("_exhaustive")]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}

DISPLAY_WIDTH = 960  # width of the main window
THUMB_W, THUMB_H = 120, 168  # rectified-crop thumbnails in detector mode
# Min seconds between identification passes on a live camera. Passes run in the background
# process, so slow identifiers (OCR) simply run back to back; fast ones (pHash) update 5x/s.
IDENTIFY_INTERVAL = 0.2
# CPU cores the identification process may use, leaving the rest for the video loop
IDENTIFY_THREADS = max(1, (os.cpu_count() or 2) // 2)
MATCH_RADIUS = 150  # px a card may move between passes and keep its label (full resolution)
GREEN, YELLOW, ORANGE, WHITE = (80, 220, 80), (0, 255, 255), (0, 160, 255), (255, 255, 255)
GRAY = (150, 150, 150)
# Every-identifier table: x of the name and ms columns, then the label column(s)
TABLE_COLS = (10, 150, 230)
CARD_COL_W = 250  # full mode: width of each card's label column
ROW_H = 24


def open_camera(
    index: int, width: int, height: int, fps: float = 30.0
) -> cv2.VideoCapture:
    """Open webcam at requested resolution (uses DirectShow + MJPG on Windows)."""
    windows = platform.system() == "Windows"
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if windows else cv2.VideoCapture(index)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    if windows:
        # Uncompressed 1080p (YUY2) only manages ~2 fps over USB; MJPG allows 30. DirectShow
        # resets the codec whenever the resolution changes, so MJPG must be requested last.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {index}.")
    return cap


def build_or_exit(kind: str, name: str, builder, *args):
    """Build a module, turning an unwritten one into a clear message instead of a traceback."""
    try:
        return builder(name, *args)
    except ImportError as exc:
        sys.exit(f"The '{name}' {kind} isn't implemented yet ({exc}).")


def selected_identifiers(name: Optional[str]) -> List[str]:
    """The one identifier asked for, or by default every live-usable one."""
    return [name] if name else list(ALL_IDENTIFIERS)


def build_identifiers(
    names: List[str], db: CardDatabase, cfg: ProjectConfig, threads: int = -1
) -> Tuple[Dict[str, BaseIdentifier], Dict[str, str]]:
    """Build each identifier; returns (built, {name: why it couldn't be built}).

    A single identifier only tolerates ImportError (not written yet), as before. With several,
    any failure (e.g. a missing index) just drops that one, so the rest can still be compared.
    """
    built, errors = {}, {}
    for name in names:
        try:
            built[name] = build_identifier(name, db, cfg, threads)
            if len(names) > 1:
                print(f"  loaded {name}")
        except ImportError as exc:
            errors[name] = f"The '{name}' identifier isn't implemented yet ({exc})."
        except Exception as exc:
            if len(names) == 1:
                raise
            errors[name] = f"The '{name}' identifier failed to load ({type(exc).__name__}: {exc})."
    return built, errors


def draw_title_box_preview(crop: np.ndarray, title_box: list[float]) -> np.ndarray:
    """Overlay the normalized OCR title_box onto a copy of the rectified crop."""
    vis = crop.copy()
    h, w = vis.shape[:2]
    x1, y1 = int(title_box[0] * w), int(title_box[1] * h)
    x2, y2 = int(title_box[2] * w), int(title_box[3] * h)
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
    return vis


def resolve_device_config(
    cfg: ProjectConfig, device_arg: str | None, camera_override: int | None
) -> tuple[str, int, int, int, float]:
    """Resolve active camera profile from camera.yaml with OS auto-detection."""
    devices = cfg.camera["devices"]
    name = device_arg or ("iphone_16" if platform.system() == "Darwin" else "usb_webcam_1080p")
    if name not in devices:
        raise ValueError(f"Unknown device '{name}'; camera.yaml defines {list(devices)}")
    device = devices[name]
    index = camera_override if camera_override is not None else int(device.get("device_index", 0))
    width, height = device["resolution"]
    return name, index, int(width), int(height), float(device.get("target_fps", 30))


# ── Drawing helpers ──────────────────────────────────────────────────────────

def put_lines(img: np.ndarray, lines: List[Tuple[str, Tuple[int, int, int]]], x: int = 10,
              y: int = 24, scale: float = 0.6) -> None:
    """Draw text lines with a dark outline so they stay readable on any background."""
    for i, (text, color) in enumerate(lines):
        # OpenCV's fonts are ASCII-only
        text = text.encode("ascii", "replace").decode()
        org = (x, y + i * int(28 * scale / 0.6))
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def fit_width(img: np.ndarray, width: int) -> Tuple[np.ndarray, float]:
    scale = width / img.shape[1]
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), scale


def crop_strip(crops: List[np.ndarray], width: int) -> Optional[np.ndarray]:
    """Rectified crops as thumbnails, wrapped onto as many rows as needed."""
    if not crops:
        return None
    cols = max(1, width // THUMB_W)
    thumbs = [cv2.resize(c, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA) for c in crops]
    for i, t in enumerate(thumbs, 1):
        put_lines(t, [(f"#{i}", YELLOW)], x=4, y=16, scale=0.5)
    while len(thumbs) % cols:
        thumbs.append(np.zeros_like(thumbs[0]))
    rows = [np.hstack(thumbs[i:i + cols]) for i in range(0, len(thumbs), cols)]
    strip = np.vstack(rows)
    return cv2.copyMakeBorder(strip, 0, 0, 0, width - strip.shape[1], cv2.BORDER_CONSTANT)


def draw_detections(img: np.ndarray, cards: List[DetectedCard], scale: float,
                    labels: Optional[List[str]] = None) -> None:
    for i, card in enumerate(cards, 1):
        quad = (card.quad_points * scale).astype(np.int32)
        cv2.polylines(img, [quad], True, GREEN, 2)
        x, y = quad.min(axis=0)
        text = f"#{i}" + (f" {labels[i - 1]}" if labels else "")
        put_lines(img, [(text, YELLOW)], x=int(x), y=max(16, int(y) - 6), scale=0.5)


def describe(result: IdentificationResult, db: CardDatabase,
             max_name: Optional[int] = None) -> Tuple[str, Tuple[int, int, int]]:
    """One-line label for a result: Top-1 name and score, flagged when not confident.

    max_name shortens the name (not the score) to fit a table cell.
    """
    if result.top1_id is None:
        return "no match", ORANGE
    record = db.get_by_id(result.top1_id)
    name = record.simple_name if record else f"id {result.top1_id}"
    if max_name:
        name = short(name, max_name)
    confident = result.metadata.get("confident", True)
    return f"{name} ({result.top1_score:.2f}){'' if confident else ' ?'}", GREEN if confident else ORANGE


def raw_suffix(result: IdentificationResult) -> str:
    """'  raw=...' for identifiers that read text (OCR), else nothing."""
    return f"  raw={result.metadata['raw_text']!r}" if "raw_text" in result.metadata else ""


def result_lines(result: IdentificationResult, db: CardDatabase, ms: float):
    lines = [(f"identify: {ms:.0f} ms", WHITE)]
    if "raw_text" in result.metadata:
        lines.append((f"OCR: {result.metadata['raw_text'] or '<no text>'}", WHITE))
    for rank, (card_id, score) in enumerate(zip(result.predicted_ids, result.scores), 1):
        record = db.get_by_id(card_id)
        name = record.simple_name if record else f"id {card_id}"
        color = describe(result, db)[1] if rank == 1 else WHITE
        lines.append((f"{rank}. {name}  #{card_id}  {score:.2f}", color))
    if not result.predicted_ids:
        lines.append(("no match", ORANGE))
    return lines


def short(text: str, n: int = 24) -> str:
    return text if len(text) <= n else text[:n - 1] + "~"


def draw_table(img: np.ndarray, rows: List[List[Tuple[str, Tuple[int, int, int]]]],
               cols: List[int], y: int = 24, scale: float = 0.5) -> int:
    """Draw rows of (text, color) cells at the given column x positions; returns the next y."""
    for row in rows:
        for x, (text, color) in zip(cols, row):
            put_lines(img, [(text, color)], x=x, y=y, scale=scale)
        y += ROW_H
    return y


# ── Background identification ────────────────────────────────────────────
# Identification runs in its own process: on the video loop (or a thread, which would hold
# Python's GIL) every pass would freeze the picture for ~100-400 ms per card.
_worker: dict = {}


def _init_worker(names: List[str]) -> None:
    cfg = load_project_config()
    db = CardDatabase(cfg.path("database", "sqlite_path"), cfg.root_dir)
    _worker["identifiers"], _worker["errors"] = build_identifiers(names, db, cfg,
                                                                  threads=IDENTIFY_THREADS)


def _identify_batch(name: str, crops: List[np.ndarray],
                    top_k: int) -> Tuple[List[IdentificationResult], float]:
    """Identify every crop with one identifier; returns (results, ms spent identifying)."""
    if name in _worker["errors"]:
        raise RuntimeError(_worker["errors"][name])
    identifier = _worker["identifiers"][name]
    start = time.perf_counter()
    results = [identifier.identify(crop, top_k=top_k) for crop in crops]
    return results, (time.perf_counter() - start) * 1000


class BackgroundIdentifier:
    """Identifies crops in a worker process; the video loop polls for finished passes.

    With several identifiers they take turns, one pass each, so every pass has the worker to
    itself and its latency (timed inside the worker) is comparable across identifiers.
    """

    def __init__(self, names: List[str], top_k: int) -> None:
        self.top_k = top_k
        self.names = list(names)  # identifiers still in the rotation
        self.single = len(names) == 1
        self.errors: Dict[str, str] = {}  # identifiers dropped from the rotation, and why
        self.turn = 0
        # Keep each identifier's refresh near IDENTIFY_INTERVAL when they share the worker
        self.interval = IDENTIFY_INTERVAL / len(names)
        # The worker loads its models while the video starts
        self.pool = ProcessPoolExecutor(max_workers=1, initializer=_init_worker,
                                        initargs=(self.names,))
        self.pending: Optional[Tuple[str, Future, Any]] = None
        self.last_submit = 0.0

    def poll(self) -> Optional[Tuple[str, List[IdentificationResult], Any, float]]:
        """(name, results, payload, ms) of a pass that just finished, else None. Never blocks."""
        if not self.pending or not self.pending[1].done():
            return None
        name, future, payload = self.pending
        self.pending = None
        try:
            results, ms = future.result()
        except Exception as exc:
            if self.single:
                if isinstance(exc, RuntimeError):
                    sys.exit(str(exc))
                raise
            # One identifier failing shouldn't end the comparison: drop it and carry on
            self.errors[name] = str(exc) or type(exc).__name__
            self.names.remove(name)
            print(f"Dropped {name}: {self.errors[name]}")
            if not self.names:
                sys.exit("None of the identifiers could run.")
            return None
        return name, results, payload, ms

    def submit(self, crops: List[np.ndarray], payload: Any) -> None:
        """Start the next identifier's pass unless one is running or the last began too recently."""
        if self.pending or time.time() - self.last_submit < self.interval:
            return
        self.last_submit = time.time()
        name = self.names[self.turn % len(self.names)]
        self.turn += 1
        self.pending = (name, self.pool.submit(_identify_batch, name, crops, self.top_k), payload)

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)


# ── Modes ────────────────────────────────────────────────────────────────────

class Debugger:
    def __init__(self, args: argparse.Namespace, cfg: ProjectConfig, live: bool) -> None:
        self.args, self.cfg = args, cfg
        rect = cfg.camera["rectification"]
        self.target_size = (int(rect["target_width"]), int(rect["target_height"]))
        self.aspect = float(rect["card_aspect_ratio"])
        self.names = selected_identifiers(args.identifier)
        self.compare = len(self.names) > 1  # every identifier (the default)

        self.detector = self.background = self.db = None
        self.identifiers: Dict[str, BaseIdentifier] = {}
        self.load_errors: Dict[str, str] = {}
        if args.mode in ("detector", "full"):
            self.detector = build_or_exit("detector", args.detector, build_detector, cfg)
        if args.mode in ("identifier", "full"):
            self.db = CardDatabase(cfg.path("database", "sqlite_path"), cfg.root_dir)
            if self.compare:
                print(f"Comparing {', '.join(self.names)} (models load before the first pass)")
            if live:
                self.background = BackgroundIdentifier(self.names, args.top_k)
            else:
                # Stills wait for each result, so identify in this process
                self.identifiers, self.load_errors = build_identifiers(self.names, self.db, cfg)
                if self.load_errors and not self.compare:
                    sys.exit(next(iter(self.load_errors.values())))
                for message in self.load_errors.values():
                    print(message)
                if not self.identifiers:
                    sys.exit("None of the identifiers could be loaded.")

        # Each identifier's latest finished pass, reused until its next one finishes:
        # name -> (results, payload, ms). In full mode the payload is the cards' centers.
        self.reads: Dict[str, Tuple[List[IdentificationResult], Any, float]] = {}

    @property
    def errors(self) -> Dict[str, str]:
        return self.background.errors if self.background else self.load_errors

    def close(self) -> None:
        if self.background:
            self.background.close()

    def process(self, frame: np.ndarray, still: bool) -> List[np.ndarray]:
        """Run the selected mode on one frame; returns the image(s) to show."""
        return getattr(self, f"_{self.args.mode}")(frame, still)

    def _refresh(self, crops: List[np.ndarray], payload: Any) -> None:
        """Update self.reads: live, collect / start background passes; on stills, identify now."""
        if self.background:
            finished = self.background.poll()
            if finished:
                name, results, done_payload, ms = finished
                self.reads[name] = (results, done_payload, ms)
            if crops:
                self.background.submit(crops, payload)
            return
        for name, identifier in self.identifiers.items():
            start = time.perf_counter()
            results = [identifier.identify(c, top_k=self.args.top_k) for c in crops]
            ms = (time.perf_counter() - start) * 1000
            self.reads[name] = (results, payload, ms)
            tag = f"{name:<12} " if self.compare else ""
            if self.args.mode == "full":
                if self.compare:
                    print(f"  {tag}{ms:.0f} ms")
                for i, r in enumerate(results, 1):
                    print(f"  {'  ' if self.compare else ''}#{i}: {describe(r, self.db)[0]}"
                          f"{raw_suffix(r)}")
            else:
                print(f"  {tag}{describe(results[0], self.db)[0]}{raw_suffix(results[0])}"
                      f"  ({ms:.0f} ms)")

    def _detector(self, frame: np.ndarray, still: bool) -> List[np.ndarray]:
        start = time.perf_counter()
        cards = self.detector.detect_and_rectify(frame)
        ms = (time.perf_counter() - start) * 1000

        view, scale = fit_width(frame, DISPLAY_WIDTH)
        draw_detections(view, cards, scale)
        put_lines(view, [(f"{self.args.detector}: {len(cards)} card(s), {ms:.0f} ms", WHITE)])
        strip = crop_strip([c.rectified_crop for c in cards], view.shape[1])
        return [view if strip is None else np.vstack([view, strip])]

    def _identifier(self, frame: np.ndarray, still: bool) -> List[np.ndarray]:
        if still and frame.shape[0] > frame.shape[1]:
            # A portrait still is taken to be a whole card (e.g. a reference image)
            crop = cv2.resize(frame, self.target_size, interpolation=cv2.INTER_AREA)
            view = None
        else:
            # Live: the card goes inside a card-shaped guide in the middle of the frame
            h, w = frame.shape[:2]
            gh = int(h * 0.8)
            gw = int(gh * self.aspect)
            x0, y0 = (w - gw) // 2, (h - gh) // 2
            crop = cv2.resize(frame[y0:y0 + gh, x0:x0 + gw], self.target_size,
                              interpolation=cv2.INTER_AREA)
            view, scale = fit_width(frame, DISPLAY_WIDTH)
            cv2.rectangle(view, (int(x0 * scale), int(y0 * scale)),
                          (int((x0 + gw) * scale), int((y0 + gh) * scale)), YELLOW, 2)
            put_lines(view, [("Fill the yellow guide with the card", YELLOW)])

        self._refresh([crop], None)

        # Always show the live crop, so the panel moves with the camera; the text is each
        # identifier's latest finished pass
        card_view = crop
        if "ocr" in self.names:
            card_view = draw_title_box_preview(card_view, self.cfg.camera["ocr_regions"]["title_box"])
        if self.compare:
            panel = self._compare_panel(card_view.shape[0])
        else:
            read = self.reads.get(self.names[0])
            # Before the first pass finishes, the worker is still loading its models
            lines = [("Reading...", YELLOW)] if read is None else \
                result_lines(read[0][0], self.db, read[2])
            panel = np.zeros((card_view.shape[0], 520, 3), np.uint8)
            put_lines(panel, lines, scale=0.5)
        if panel.shape[0] > card_view.shape[0]:
            card_view = cv2.copyMakeBorder(card_view, 0, panel.shape[0] - card_view.shape[0],
                                           0, 0, cv2.BORDER_CONSTANT)
        side = np.hstack([card_view, panel])
        return [side] if view is None else [view, side]

    def _compare_panel(self, height: int) -> np.ndarray:
        """Every identifier, one card: each identifier's Top-1 and latency, plus the consensus."""
        rows = [[("identifier", GRAY), ("ms", GRAY), ("top-1 (score)", GRAY)]]
        ocr_text = None
        for name in self.names:
            read = self.reads.get(name)
            if name in self.errors:
                rows.append([(name, GRAY), ("--", GRAY), ("unavailable (see console)", ORANGE)])
            elif read is None:
                rows.append([(name, WHITE), ("...", GRAY), ("waiting for first pass", GRAY)])
            else:
                (result,), _, ms = read
                rows.append([(name, WHITE), (f"{ms:.0f}", WHITE), describe(result, self.db, 26)])
                if "raw_text" in result.metadata:
                    ocr_text = result.metadata["raw_text"] or "<no text>"
        results = [read[0][0] for read in self.reads.values()]

        panel = np.zeros((max(height, ROW_H * (len(rows) + 5)), 620, 3), np.uint8)
        y = draw_table(panel, rows, list(TABLE_COLS))
        y += ROW_H // 2
        put_lines(panel, [("agreement:", GRAY)], y=y, scale=0.5)
        put_lines(panel, [agreement(results, self.db)], x=TABLE_COLS[2], y=y, scale=0.5)
        if ocr_text is not None:
            put_lines(panel, [(f"OCR read: {short(ocr_text, 44)}", WHITE)], y=y + ROW_H, scale=0.5)
        put_lines(panel, [("ms = one identify() in the worker; identifiers take turns", GRAY)],
                  y=panel.shape[0] - 10, scale=0.45)
        return panel

    def _full(self, frame: np.ndarray, still: bool) -> List[np.ndarray]:
        start = time.perf_counter()
        cards = self.detector.detect_and_rectify(frame)
        det_ms = (time.perf_counter() - start) * 1000
        centers = [tuple(card.quad_points.mean(axis=0)) for card in cards]

        self._refresh([c.rectified_crop for c in cards], centers)

        view, scale = fit_width(frame, DISPLAY_WIDTH)
        timing = f"{self.args.detector}: {det_ms:.0f} ms"
        if self.compare:
            # Card numbers here match the table's columns
            draw_detections(view, cards, scale)
            put_lines(view, [(timing + " | identifiers: see table window", WHITE)])
            return [view, self._full_table(centers)]

        name = self.names[0]
        labels = []
        for cx, cy in centers:
            result = self._near(name, cx, cy)
            labels.append(describe(result, self.db)[0] if result else "...")
        draw_detections(view, cards, scale, labels)
        if name in self.reads:
            timing += f" | last {name} pass: {self.reads[name][2]:.0f} ms"
        put_lines(view, [(timing, WHITE)])
        return [view]

    def _full_table(self, centers: List[Tuple[float, float]]) -> np.ndarray:
        """Every identifier, every card: one row per identifier, one column per card."""
        cols = list(TABLE_COLS[:2]) + [TABLE_COLS[2] + i * CARD_COL_W
                                       for i in range(max(1, len(centers)))]
        header = [("identifier", GRAY), ("ms/pass", GRAY)]
        header += [(f"#{i}", YELLOW) for i in range(1, len(centers) + 1)] or [("no cards", GRAY)]
        rows = [header]
        per_card: List[List[IdentificationResult]] = [[] for _ in centers]
        for name in self.names:
            if name in self.errors:
                rows.append([(name, GRAY), ("--", GRAY), ("unavailable (see console)", ORANGE)])
                continue
            read = self.reads.get(name)
            row = [(name, WHITE), (f"{read[2]:.0f}" if read else "...", WHITE if read else GRAY)]
            for i, (cx, cy) in enumerate(centers):
                result = self._near(name, cx, cy)
                if result is None:
                    row.append(("...", GRAY))
                else:
                    per_card[i].append(result)
                    row.append(describe(result, self.db, 17))
            rows.append(row)
        rows.append([("agreement", GRAY), ("", GRAY)] + [agreement(r, self.db) for r in per_card])

        table = np.zeros((ROW_H * (len(rows) + 2), cols[-1] + CARD_COL_W, 3), np.uint8)
        draw_table(table, rows, cols)
        put_lines(table, [("ms/pass = one identifier over every card, timed in the worker; "
                           "identifiers take turns", GRAY)], y=table.shape[0] - 10, scale=0.45)
        return table

    def _near(self, name: str, x: float, y: float) -> Optional[IdentificationResult]:
        # Cards move between identification passes, so reuse the result read nearest this card
        read = self.reads.get(name)
        if read is None:
            return None
        results, read_centers, _ = read
        nearby = [(math.hypot(x - lx, y - ly), i) for i, (lx, ly) in enumerate(read_centers)]
        nearby = [n for n in nearby if n[0] < MATCH_RADIUS]
        return results[min(nearby)[1]] if nearby else None


def agreement(results: List[IdentificationResult],
              db: CardDatabase) -> Tuple[str, Tuple[int, int, int]]:
    """The most common Top-1 among identifiers, e.g. 'Ancient Dragon 6/8'; green if a majority."""
    ids = [r.top1_id for r in results if r.top1_id is not None]
    if not ids:
        return "--", GRAY
    card_id, votes = Counter(ids).most_common(1)[0]
    record = db.get_by_id(card_id)
    name = record.simple_name if record else f"id {card_id}"
    return f"{short(name, 20)} {votes}/{len(results)}", GREEN if votes * 2 > len(results) else ORANGE


def show(images: List[np.ndarray]) -> None:
    for i, img in enumerate(images):
        cv2.imshow(f"Visionborn debug {i + 1}" if i else "Visionborn debug", img)


def quit_key(key: int) -> bool:
    return key in (ord("q"), 27)


def run_images(debugger: Debugger, path: Path) -> None:
    paths = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES) \
        if path.is_dir() else [path]
    if not paths:
        sys.exit(f"No images found at {path}")
    for p in paths:
        frame = cv2.imread(str(p))
        if frame is None:
            print(f"{p}: could not read image")
            continue
        print(f"{p.name}")
        show(debugger.process(frame, still=True))
        if quit_key(cv2.waitKey(0) & 0xFF):
            break


class FrameGrabber:
    """Reads the camera on its own thread and keeps only the newest frame.

    Without it, frames queue up in the camera's buffer whenever a loop iteration runs long,
    and the window shows the table as it was seconds ago.
    """

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self.cap = cap
        self.frame: Optional[np.ndarray] = None
        self.count = 0  # frames read so far
        self.running = True
        self.new_frame = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                self.running = False
                break
            self.frame, self.count = frame, self.count + 1
            self.new_frame.set()
        self.new_frame.set()

    def stop(self) -> None:
        self.running = False
        self.thread.join(timeout=1.0)


def run_camera(debugger: Debugger, cfg: ProjectConfig, args: argparse.Namespace) -> None:
    name, index, width, height, fps = resolve_device_config(cfg, args.device, args.camera)
    cap = open_camera(index, width, height, fps)
    print(f"Device profile: {name} (camera {index}), "
          f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
          f" @ {cap.get(cv2.CAP_PROP_FPS):.0f} fps. Press q to quit.")
    grabber = FrameGrabber(cap)
    handled = 0
    try:
        while grabber.running or grabber.count > handled:
            if grabber.count == handled:  # no new frame yet: wait for one, keeping windows responsive
                grabber.new_frame.wait(timeout=0.05)
                grabber.new_frame.clear()
                if quit_key(cv2.waitKey(1) & 0xFF):
                    break
                continue
            handled, frame = grabber.count, grabber.frame
            show(debugger.process(frame, still=False))
            if quit_key(cv2.waitKey(1) & 0xFF):
                break
        else:
            print("Camera stopped returning frames.")
    finally:
        grabber.stop()
        cap.release()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Debug the detectors and identifiers on a live camera or still images.")
    parser.add_argument("--mode", choices=["detector", "identifier", "full"], required=True)
    parser.add_argument("--detector", choices=DETECTORS, default="yolo_obb",
                        help="default: yolo_obb")
    parser.add_argument("--identifier", choices=IDENTIFIERS, default=None,
                        help="run only this identifier (default: every identifier side by side, "
                             "except the *_exhaustive ones)")
    parser.add_argument("--device", help="camera.yaml device profile (default: auto by OS)")
    parser.add_argument("--camera", type=int, help="override the profile's camera index")
    parser.add_argument("--image", type=Path, help="image file or folder to use instead of a camera")
    parser.add_argument("--top-k", type=int, default=5, help="candidates to show per card")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_project_config()
    debugger = Debugger(args, cfg, live=args.image is None)
    try:
        if args.image:
            run_images(debugger, args.image)
        else:
            run_camera(debugger, cfg, args)
    finally:
        debugger.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
```

### `scripts/03c_generate_corrupted_cards.py`

```python
"""Generate corrupted single-card crops for testing identifiers on their own, without a detector.

    python scripts/03c_generate_corrupted_cards.py                     # generate.yaml count (2000)
    python scripts/03c_generate_corrupted_cards.py --count 500 --seed 7 --overwrite

Settings come from two config files; --count, --seed, --format and --quality override
generate.yaml for one run:
    configs/generate.yaml     corrupted_cards: count, seed, format, quality, table_color
    configs/corruption.yaml   the corruptions and their strengths, shared with 02b's scenes

Each image is one random reference scan (paths.yaml database.reference_images_dir), as an
identifier receives it from a detector. The card gets its own brightness / contrast shift
(card_contrast, card_brightness) and lies on a table (generate.yaml table_color), sometimes in
a coloured sleeve (sleeve_probability), and is warped to the rectified size (camera.yaml rectification,
360 x 503) from corners each misplaced by up to crop_jitter of the card's width / height, as a
detector's corners never land exactly: the crop may lose a sliver of card or show a sliver of
sleeve or table. It is then degraded (Corruptor.random_degrade): uneven lighting, white
balance, low resolution, blur, motion blur, sensor noise and JPEG, and sometimes a residual
tilt, a card or object covering up to max_covered_fraction of it, a cast shadow or glare.

Cards are drawn with replacement, so a card can appear more than once.

Output (paths.yaml identification_testing.corrupted_cards_dir):
    00000.jpg, 00001.jpg, ...   # corrupted crops
    labels.csv                  # file, card_id, simple_name, source_image, corruptions

card_id and simple_name come from the SQLite catalog (scripts/01_ingest_catalog.py); they are
blank for a scan the catalog does not list. corruptions names the optional corruptions drawn
for that crop, separated by "+". Every crop is seeded from (--seed, index), so any one can be
reproduced alone.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

# Make `src` importable when run as a script from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import CONFIG_DIR, load_project_config, load_yaml  # noqa: E402
from src.utils.corruptions import CorruptionSettings, Corruptor, DegradeProfile  # noqa: E402

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
NOMINAL_SCAN_HEIGHT = 2048  # LorcanaJSON scans are 1468x2048; only picks the JPEG decode scale

# Set per worker by _init_worker
_CROP_SIZE: Tuple[int, int] = (360, 503)
_SETTINGS = CorruptionSettings(profile=DegradeProfile())
_TABLE_COLOR: Tuple[int, int] = (10, 90)


def load_card_paths(images_dir: Path) -> List[Path]:
    """Every reference scan under images_dir (one folder per set)."""
    return sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def catalog_by_image() -> Dict[Path, Tuple[int, str]]:
    """Resolved scan path -> (card id, simple_name), from the SQLite catalog. Empty without one."""
    try:
        from src.utils.db import CardDatabase
        db = CardDatabase()
    except FileNotFoundError as exc:
        print(f"Warning: {exc}\nLabels will have no card_id / simple_name.")
        return {}
    return {db.resolve_image_path(r).resolve(): (r.id, r.simple_name) for r in db.all_records()}


def load_card(path: Path, target_height: int) -> np.ndarray:
    """Read a scan as BGR at the smallest JPEG decode scale still at least 1.25x target_height."""
    flag = cv2.IMREAD_COLOR
    for factor, reduced in ((4, cv2.IMREAD_REDUCED_COLOR_4), (2, cv2.IMREAD_REDUCED_COLOR_2)):
        if NOMINAL_SCAN_HEIGHT / factor >= 1.25 * target_height:
            flag = reduced
            break
    image = cv2.imread(str(path), flag)
    if image is None:
        raise ValueError(f"Could not load card scan: {path}")
    return image


def rectified_crop(scan: np.ndarray, size: Tuple[int, int], settings: CorruptionSettings,
                   table_color: Tuple[int, int], sleeved: bool, rng: random.Random) -> np.ndarray:
    """The scan on a table (each channel drawn from table_color), in a sleeve if `sleeved`,
    warped to `size` (w, h) as a detector's rectification would: from the card's corners, each
    moved by up to settings.crop_jitter x the card's width / height."""
    h, w = scan.shape[:2]
    jitter = settings.crop_jitter
    rim = settings.sleeve_scale[1] - 1.0
    pad = int(np.ceil((rim + jitter) * max(w, h))) + 2  # room for the sleeve rim and the jitter
    table = tuple(rng.randint(*table_color) for _ in range(3))
    canvas = np.empty((h + 2 * pad, w + 2 * pad, 3), np.uint8)
    canvas[:] = table
    quad = np.array([[pad, pad], [pad + w, pad], [pad + w, pad + h], [pad, pad + h]], np.float32)
    if sleeved:
        canvas = Corruptor(rng).sleeve_rim(canvas, quad, settings.sleeve_scale, settings.sleeve_opacity)
    canvas[pad:pad + h, pad:pad + w] = scan

    src = quad + np.array([[rng.uniform(-jitter, jitter) * w, rng.uniform(-jitter, jitter) * h]
                           for _ in range(4)], np.float32)
    dst = np.array([[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]], np.float32)
    return cv2.warpPerspective(canvas, cv2.getPerspectiveTransform(src, dst), size,
                               flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT,
                               borderValue=table)


def _init_worker(crop_size: Tuple[int, int], settings: CorruptionSettings,
                 table_color: Tuple[int, int]) -> None:
    global _CROP_SIZE, _SETTINGS, _TABLE_COLOR
    _CROP_SIZE, _SETTINGS, _TABLE_COLOR = crop_size, settings, table_color


def _render_to_disk(job: Tuple[int, int, str, str, int]) -> Tuple[int, List[str]]:
    """Render and save one corrupted crop. Returns (index, corruptions applied)."""
    index, seed, scan_path, out_path, quality = job
    rng = random.Random(f"{seed}:{index}")
    sleeved = rng.random() < _SETTINGS.sleeve_probability
    corrupt = Corruptor(rng)
    scan = corrupt.brightness_contrast(load_card(Path(scan_path), _CROP_SIZE[1]),
                                       _SETTINGS.card_contrast, _SETTINGS.card_brightness)
    crop = rectified_crop(scan, _CROP_SIZE, _SETTINGS, _TABLE_COLOR, sleeved, rng)
    applied: List[str] = ["sleeve"] if sleeved else []
    image = corrupt.random_degrade(crop, _SETTINGS.profile, applied)
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality] if out_path.endswith(".jpg") else []
    if not cv2.imwrite(out_path, image, params):
        raise OSError(f"Could not write {out_path}")
    return index, applied


def main() -> None:
    cfg = load_project_config()
    rect = cfg.camera["rectification"]
    gen = load_yaml(CONFIG_DIR / "generate.yaml")["corrupted_cards"]

    parser = argparse.ArgumentParser(description="Generate corrupted single-card crops for identifier tests.")
    parser.add_argument("--images-dir", type=Path, default=cfg.path("database", "reference_images_dir"))
    parser.add_argument("--out-dir", type=Path,
                        default=cfg.path("identification_testing", "corrupted_cards_dir"))
    parser.add_argument("--count", type=int, default=int(gen["count"]),
                        help="Corrupted crops to generate (default: generate.yaml)")
    parser.add_argument("--seed", type=int, default=int(gen["seed"]),
                        help="Picks the cards and seeds every crop (default: generate.yaml)")
    parser.add_argument("--format", choices=("jpg", "png"), default=str(gen["format"]))
    parser.add_argument("--quality", type=int, default=int(gen["quality"]),
                        help="JPEG quality of the saved files (default: generate.yaml)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--overwrite", action="store_true", help="Replace existing crops in --out-dir")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be >= 1")
    try:
        corruption = CorruptionSettings.load()
    except (TypeError, ValueError) as exc:
        sys.exit(f"configs/corruption.yaml: {exc}")

    card_paths = load_card_paths(args.images_dir)
    if not card_paths:
        sys.exit(f"No card scans in {args.images_dir}; run scripts/01_ingest_catalog.py first")
    catalog = catalog_by_image()

    # Never mix crops from two runs: stale files from a larger earlier run would stay behind
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        if not args.overwrite:
            sys.exit(f"{args.out_dir} already has files; pass --overwrite to replace them")
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    chosen = random.Random(args.seed).choices(card_paths, k=args.count)
    digits = max(5, len(str(args.count - 1)))
    names = [f"{i:0{digits}d}.{args.format}" for i in range(args.count)]
    jobs = [(i, args.seed, str(path), str(args.out_dir / name), args.quality)
            for i, (path, name) in enumerate(zip(chosen, names))]

    crop_size = (int(rect["target_width"]), int(rect["target_height"]))
    print(f"{len(card_paths)} card scans -> {args.count} corrupted {crop_size[0]}x{crop_size[1]} "
          f"crops, {args.workers} workers -> {args.out_dir}")
    applied: Dict[int, List[str]] = {}
    with ProcessPoolExecutor(args.workers, initializer=_init_worker,
                             initargs=(crop_size, corruption, tuple(int(v) for v in gen["table_color"]))) as pool:
        for index, corruptions in tqdm(pool.map(_render_to_disk, jobs, chunksize=16),
                                       total=len(jobs), desc="crops", unit="crop"):
            applied[index] = corruptions

    unlabeled = 0
    with (args.out_dir / "labels.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "card_id", "simple_name", "source_image", "corruptions"])
        for i, (path, name) in enumerate(zip(chosen, names)):
            entry: Optional[Tuple[int, str]] = catalog.get(path.resolve())
            unlabeled += entry is None
            try:
                source = path.resolve().relative_to(cfg.root_dir).as_posix()
            except ValueError:
                source = path.resolve().as_posix()
            writer.writerow([name, entry[0] if entry else "", entry[1] if entry else "", source,
                             "+".join(applied[i])])

    if unlabeled:
        print(f"Warning: {unlabeled} crops come from scans the catalog does not list (blank card_id)")
    print(f"Done -> {args.out_dir / 'labels.csv'}")


if __name__ == "__main__":
    main()
```

### `scripts/04a_run_benchmark.py`

```python
"""Benchmark every identifier and detector + identifier pipeline on identical inputs.

    python scripts/04a_run_benchmark.py                                  # the full run
    python scripts/04a_run_benchmark.py --limit 200 --scene-limit 100    # quick smoke run
    python scripts/04a_run_benchmark.py --source corrupted_cards --identifiers phash,dinov3 --sweep blur
    python scripts/04a_run_benchmark.py --source scenes --detectors yolo_obb --pipeline-identifiers none,dinov3
    python scripts/04a_run_benchmark.py --run-name full_1208 --resume    # carry on after a crash / Ctrl-C
    python scripts/04a_run_benchmark.py --run-name full_1208 --summarize-only
    python scripts/04a_run_benchmark.py --dry-run                        # print the plan, run nothing

What runs (src/evaluation/harness.py does the work, one model in memory at a time):

  1. Identifiers on scripts/03c's corrupted crops (--source corrupted_cards).
     --identifiers: "all" (default), "live" (only those fast enough for live use: drops
     orb_exhaustive / sift_exhaustive), or a comma list. The *_exhaustive baselines take seconds
     per card, so they get only the first --exhaustive-limit crops (default 100) and
     --exhaustive-warmup warm-up calls; exhaustive.csv compares each with its shortlist version
     on exactly those crops.
  2. The same crops at every benchmark.yaml corruption_sweeps level (--sweep, default all four:
     blur, tilt, glare, occlusion; level 0 is the plain run). Each model is loaded once for
     its plain run and all its sweep levels. --sweep-identifiers defaults to the identifiers
     above minus the *_cpu baselines (same model and accuracy as the GPU run, ~10x the time) and
     the *_exhaustive ones.
  3. Detector + identifier pipelines on scripts/02b's held-out scenes (--source scenes):
     every --detectors x --pipeline-identifiers pair ("none" = the detector alone).

Every run measures, per model:
  * startup:        load_ms (build: weights, index, sessions) and first_call_ms (the cold
                    first inference, before warm-up). torch, faiss, transformers and scipy's FFT are imported
                    and the GPU context is created before any timing, so these are the model's
                    own costs, not one-off process costs charged to whichever model runs first.
  * warm latency:   median / p95 / mean ms after benchmark.yaml runtime.warmup_frames
                    untimed passes, with GPU syncs around every stage (detect, identify and,
                    for pipelines, the whole frame).
  * accuracy:       Top-1 / Top-5 by exact printing and by card name, the `confident` flag's
                    coverage / precision / recall, and confident calls on non-cards.
  * per corruption: Top-1 on the plain crops split by the corruptions 03c drew for each one
                    (its labels.csv), raw and adjusted for the other corruptions on the crop.
  * detection:      precision, recall, mean IoU, false detections on card-free scenes.
  * peak GPU memory.

Output (paths.yaml evaluation.*, one folder per --run-name, default the start time):
    results/raw_logs/<run>/<source>__<pipeline>.{cards,frames}.csv, .meta.json   (raw rows)
    results/summary_tables/<run>/
        identifiers.csv     identifier only, plain crops: accuracy, warm latency, startup, memory
        sweeps.csv          accuracy and latency per identifier, corruption and level (long)
        sweeps_top1.csv     Top-1 per identifier (rows) x corruption level (columns)
        sweeps_top5.csv     the same for Top-5
        exhaustive.csv      sift / orb shortlist vs. their *_exhaustive baseline on the same
                            crops: Top-1, agreement, who got which card right, speed-up
        corruptions.csv     Top-1 per identifier and 03c corruption: with / without, raw
                            difference, effect adjusted for the crop's other corruptions
        detectors.csv       detector alone: precision, recall, IoU, detect latency, startup
        pipelines.csv       detector + identifier: end-to-end and found-card accuracy, detect /
                            identify / total ms per frame, end-to-end fps, startup, memory,
                            and accuracy by card height in the frame (benchmark.yaml
                            evaluation.card_height_bands_px) and by crop orientation
        startup.csv         every model: load, cold first call, warm median, cold / warm ratio
        latency.csv         every run and stage: count, mean, median, p95, min, max, fps
        run.json            arguments, hardware, git commit

Each run's raw logs are saved as soon as it finishes, so an interrupted benchmark loses at most
the run in progress: start it again with the same --run-name and --resume. Plots of these tables
are scripts/05_generate_plots.py's job.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import importlib
import json
import logging
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from tqdm import tqdm

# Make `src` importable when run as a script from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.harness import (  # noqa: E402
    DETECTORS,
    IDENTIFIERS,
    CropSample,
    Harness,
    RunResult,
    load_corrupted_cards,
    load_scenes,
    sweep,
)
from src.evaluation.metrics import (  # noqa: E402
    corruption_summary,
    detection_summary,
    identification_summary,
    mean_ci,
    ratio_ci,
    size_orientation_summary,
)
from src.utils.config import get_config  # noqa: E402
from src.utils.corruptions import sweep_levels  # noqa: E402
from src.utils.db import CardDatabase  # noqa: E402
from src.utils.device import get_device, sync_device  # noqa: E402
from src.utils.timer import latency_stats  # noqa: E402

LIVE_IDENTIFIERS = [n for n in IDENTIFIERS if not n.endswith("_exhaustive")]
DEFAULT_PIPELINE_IDENTIFIERS = ["none", "phash", "orb", "dinov3"]
PLAIN_SOURCE = "corrupted_cards"


# ==============================================================================
# Arguments
# ==============================================================================

def _names(value: str, known: Sequence[str], what: str,
           presets: Optional[Dict[str, List[str]]] = None) -> List[str]:
    """A comma list (or a preset name) checked against the known names, in the order given."""
    presets = presets or {}
    if value in presets:
        return list(presets[value])
    names = [v.strip() for v in value.split(",") if v.strip()]
    unknown = [n for n in names if n not in known]
    if unknown:
        raise SystemExit(f"Unknown {what}: {', '.join(unknown)}. Choose from: {', '.join(known)}"
                         + (f" (or {', '.join(presets)})" if presets else ""))
    return list(dict.fromkeys(names))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["all", "corrupted_cards", "scenes"], default="all",
                   help="crops for identifiers alone, scenes for detector + identifier, or both")
    p.add_argument("--identifiers", default="all",
                   help="identifiers on the crops: all (default), live (drops *_exhaustive), or "
                        "a comma list")
    p.add_argument("--sweep", default="all",
                   help="corruption sweeps: all (default), none, or a comma list of "
                        "blur,tilt,glare,occlusion")
    p.add_argument("--sweep-identifiers", default="auto",
                   help="identifiers to sweep: auto (default: --identifiers minus *_cpu and "
                        "*_exhaustive), same, or a comma list")
    p.add_argument("--detectors", default=",".join(DETECTORS),
                   help=f"detectors on the scenes (default {','.join(DETECTORS)}), or none")
    p.add_argument("--pipeline-identifiers", default=",".join(DEFAULT_PIPELINE_IDENTIFIERS),
                   help="identifiers after each detector; none = detector alone "
                        f"(default {','.join(DEFAULT_PIPELINE_IDENTIFIERS)})")
    p.add_argument("--split", default="test", help="02b scene split (default test)")
    p.add_argument("--limit", type=int, default=None, help="use only the first N crops")
    p.add_argument("--scene-limit", type=int, default=None, help="use only the first N scenes")
    p.add_argument("--warmup", type=int, default=None,
                   help="untimed passes before timing (default benchmark.yaml warmup_frames)")
    p.add_argument("--exhaustive-limit", type=int, default=100,
                   help="crops for *_exhaustive identifiers (default 100; they take seconds each)")
    p.add_argument("--exhaustive-warmup", type=int, default=1,
                   help="warm-up calls for *_exhaustive identifiers (default 1)")
    p.add_argument("--seed", type=int, default=0, help="sweep corruption seed (default 0)")
    p.add_argument("--run-name", default=None,
                   help="output folder name under raw_logs / summary_tables (default: start time)")
    p.add_argument("--resume", action="store_true",
                   help="skip runs already saved under --run-name")
    p.add_argument("--summarize-only", action="store_true",
                   help="rebuild the summary tables of --run-name from its raw logs, run nothing")
    p.add_argument("--dry-run", action="store_true", help="print the planned runs and exit")
    args = p.parse_args()

    if (args.resume or args.summarize_only) and not args.run_name:
        p.error("--resume and --summarize-only need --run-name")
    args.run_name = args.run_name or _dt.datetime.now().strftime("%Y%m%d_%H%M%S")

    args.identifiers = _names(args.identifiers, IDENTIFIERS, "identifier",
                              {"live": LIVE_IDENTIFIERS, "all": IDENTIFIERS})
    kinds = list(sweep_levels(get_config().benchmark))
    args.sweep = _names(args.sweep, kinds, "sweep", {"all": kinds, "none": []})
    gpu_like = [n for n in args.identifiers if not n.endswith(("_cpu", "_exhaustive"))]
    args.sweep_identifiers = _names(args.sweep_identifiers, IDENTIFIERS, "sweep identifier",
                                    {"auto": gpu_like, "same": args.identifiers})
    args.sweep_identifiers = [n for n in args.sweep_identifiers if not n.endswith("_exhaustive")]
    args.detectors = _names(args.detectors, DETECTORS, "detector", {"none": []})
    pipeline_ids = _names(args.pipeline_identifiers, IDENTIFIERS + ["none"], "identifier")
    args.pipeline_identifiers = [None if n == "none" else n for n in pipeline_ids]
    return args


# ==============================================================================
# Running
# ==============================================================================

def run_name(source: str, detector: Optional[str], identifier: Optional[str]) -> str:
    """The harness's file name for a run (Harness.run_identifier / run_pipeline defaults)."""
    if detector is None:
        return f"{source}__{identifier}"
    return f"{source}__{detector}+{identifier}" if identifier else f"{source}__{detector}"


def sweep_sources(crops: Sequence[CropSample], kinds: Sequence[str],
                  seed: int) -> Dict[str, List[CropSample]]:
    """{source name: swept crops} for every non-zero level of each sweep kind (lazy images)."""
    levels = sweep_levels(get_config().benchmark)
    return {f"sweep_{kind}_{level:g}": list(sweep(crops, kind, level, seed))
            for kind in kinds for level in levels[kind] if level != 0}


class Progress:
    """Harness progress callback: one tqdm bar per run, closed by `done`."""

    def __init__(self) -> None:
        self.bar: Optional[tqdm] = None

    def __call__(self, done: int, total: int) -> None:
        if self.bar is None:
            self.bar = tqdm(total=total, unit="sample", leave=False, dynamic_ncols=True)
        self.bar.update(done - self.bar.n)

    def done(self) -> None:
        if self.bar is not None:
            self.bar.close()
            self.bar = None


def _fmt_ms(value: Any) -> str:
    return "-" if value is None or value != value else f"{value:,.1f} ms"


def make_saver(out_dir: Path, progress: Progress):
    """on_result callback: save the run's raw logs at once and print a one-line result."""
    def save(result: RunResult) -> None:
        progress.done()
        result.save(out_dir)
        meta, startup = result.meta, result.meta.get("startup", {})
        cards = result.cards_df()
        parts = [result.name]
        if "rank" in cards:
            labelled = cards[cards["true_id"].notna()]
            ranks = pd.to_numeric(labelled["rank"], errors="coerce").fillna(-1)
            parts.append(f"top1 {(ranks == 0).mean():.1%}")
        if result.frames:
            frames = result.frames_df()
            parts.append(f"recall {frames['n_matched'].sum() / max(frames['n_gt'].sum(), 1):.1%}")
            parts.append(f"frame {_fmt_ms(frames['total_ms'].median())}")
        stage = "identify" if meta["kind"] == "identifier" else "detect"
        parts.append(f"{stage} {_fmt_ms(meta['latency'].get(stage, {}).get('median_ms'))}")
        load = sum(v for k, v in startup.items() if k.endswith("load_ms") and v is not None)
        parts.append(f"load {_fmt_ms(load)}")
        tqdm.write("  done: " + " | ".join(parts))
    return save


def prepare_process() -> None:
    """Pay the one-off process costs before any timing, so no model is charged for them.

    Imports the heavy libraries models load lazily (torch, faiss, transformers' model code, and
    scipy's FFT, which imagehash imports on pHash's first call), then creates the CUDA / MPS
    context and runs a matmul and a conv in FP32 and FP16 so cuBLAS / cuDNN are set up. Left
    alone, all of this lands in the first GPU model's startup (~15 s on CUDA), whichever it is.
    """
    for module in ("torch", "faiss", "transformers", "transformers.modeling_utils",
                   "scipy.fftpack"):
        try:
            importlib.import_module(module)
        except ImportError:
            pass
    try:
        import torch
    except ImportError:
        return
    device = get_device(str(get_config().benchmark["runtime"]["device"]))
    if not str(device).startswith("cpu"):
        dtypes = [torch.float32] + ([torch.float16] if str(device).startswith("cuda") else [])
        with torch.inference_mode():
            for dtype in dtypes:
                x = torch.randn(1, 3, 64, 64, device=device, dtype=dtype)
                w = torch.randn(8, 3, 3, 3, device=device, dtype=dtype)
                torch.nn.functional.conv2d(x, w)
                m = torch.randn(64, 64, device=device, dtype=dtype)
                torch.nn.functional.softmax(m @ m, dim=-1)
        sync_device(device)
    # RapidOCR logs a warning for every crop with no text found: thousands in a full run
    logging.getLogger("RapidOCR").addFilter(lambda record: record.levelno >= logging.ERROR)


def run(args: argparse.Namespace, db: CardDatabase, raw_dir: Path) -> None:
    cfg = get_config()
    done = {p.name[:-len(".meta.json")] for p in raw_dir.glob("*.meta.json")}
    if done and not args.resume and not args.dry_run:
        raise SystemExit(f"{raw_dir} already holds {len(done)} runs: add --resume to carry on, "
                         "or pick a new --run-name")

    def skip_identifier(identifier: str, source: str) -> bool:
        return run_name(source, None, identifier) in done

    def skip_pipeline(detector: str, identifier: Optional[str]) -> bool:
        return run_name(f"scenes_{args.split}", detector, identifier) in done

    # ---- plan ----------------------------------------------------------------------
    plan: List[str] = []
    crops: List[CropSample] = []
    swept: Dict[str, List[CropSample]] = {}
    scenes: list = []
    fast = [n for n in args.identifiers if not n.endswith("_exhaustive")]
    slow = [n for n in args.identifiers if n.endswith("_exhaustive")]
    if args.source in ("all", "corrupted_cards"):
        crops = load_corrupted_cards(db, limit=args.limit)
        swept = sweep_sources(crops, args.sweep, args.seed)
        sources = {PLAIN_SOURCE: crops, **swept}
        for name in dict.fromkeys(fast + args.sweep_identifiers):
            for src in sources:
                if (src == PLAIN_SOURCE and name in fast) or \
                        (src != PLAIN_SOURCE and name in args.sweep_identifiers):
                    if not skip_identifier(name, src):
                        plan.append(f"{run_name(src, None, name)}  ({len(crops)} crops)")
        n_slow = min(len(crops), args.exhaustive_limit)
        plan += [f"{run_name(PLAIN_SOURCE, None, n)}  ({n_slow} crops)"
                 for n in slow if not skip_identifier(n, PLAIN_SOURCE)]
    if args.source in ("all", "scenes") and args.detectors:
        scenes = load_scenes(db, args.split, limit=args.scene_limit)
        plan += [f"{run_name(f'scenes_{args.split}', d, i)}  ({len(scenes)} scenes)"
                 for d in args.detectors for i in args.pipeline_identifiers
                 if not skip_pipeline(d, i)]

    print(f"Run '{args.run_name}': {len(plan)} runs to do"
          + (f", {len(done)} already saved" if done else ""))
    for line in plan:
        print("  " + line)
    if args.dry_run or not plan:
        return

    prepare_process()
    progress = Progress()
    save = make_saver(raw_dir, progress)
    harness = Harness(db, cfg, warmup=args.warmup, progress=progress)
    print(f"Warm-up: {harness.warmup} untimed passes per run")

    # ---- 1 + 2: identifiers on the crops, plain and swept ------------------------------
    if crops:
        for name in dict.fromkeys(fast + args.sweep_identifiers):
            todo: Dict[str, List[CropSample]] = {}
            if name in fast:
                todo[PLAIN_SOURCE] = crops
            if name in args.sweep_identifiers:
                todo.update(swept)
            tqdm.write(f"\n[{name}] {len(todo)} sources")
            harness.run_identifiers([name], todo, on_result=save, skip=skip_identifier)
        if slow:
            slow_harness = Harness(db, cfg, warmup=args.exhaustive_warmup, progress=progress)
            subset = crops[:args.exhaustive_limit]
            for name in slow:
                tqdm.write(f"\n[{name}] {len(subset)} crops (exhaustive search)")
                slow_harness.run_identifiers([name], subset, PLAIN_SOURCE, on_result=save,
                                             skip=skip_identifier)

    # ---- 3: detector + identifier on the scenes ---------------------------------------
    if scenes:
        for detector in args.detectors:
            tqdm.write(f"\n[{detector}] {len(scenes)} scenes x "
                       f"{', '.join(i or 'none' for i in args.pipeline_identifiers)}")
            harness.run_pipelines([detector], args.pipeline_identifiers, scenes,
                                  f"scenes_{args.split}", on_result=save, skip=skip_pipeline)


# ==============================================================================
# Summary tables
# ==============================================================================

def load_runs(raw_dir: Path) -> List[Dict[str, Any]]:
    """Every saved run in raw_dir: its meta plus cards / frames DataFrames."""
    runs = []
    for meta_path in sorted(raw_dir.glob("*.meta.json")):
        name = meta_path.name[:-len(".meta.json")]
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cards_path, frames_path = raw_dir / f"{name}.cards.csv", raw_dir / f"{name}.frames.csv"
        cards = pd.read_csv(cards_path) if cards_path.is_file() and cards_path.stat().st_size else pd.DataFrame()
        frames = pd.read_csv(frames_path) if frames_path.is_file() else pd.DataFrame()
        runs.append({"name": name, "meta": meta, "cards": cards, "frames": frames})
    return runs


def _startup(meta: Dict[str, Any], key: str) -> float:
    value = meta.get("startup", {}).get(key)
    return float(value) if value is not None else float("nan")


def _device(meta: Dict[str, Any]) -> str:
    return ",".join(dict.fromkeys(meta.get("devices") or ["cpu"]))


def _stat(meta: Dict[str, Any], stage: str, field: str) -> float:
    value = meta.get("latency", {}).get(stage, {}).get(field)
    return float(value) if value is not None else float("nan")


def identifier_table(runs: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in runs:
        m = r["meta"]
        if m["kind"] != "identifier" or m["source"] != PLAIN_SOURCE or r["cards"].empty:
            continue
        row = identification_summary(r["cards"], group_by=("identifier",), ci=True).iloc[0].to_dict()
        row.update({
            "device": _device(m),
            "mean_ms": _stat(m, "identify", "mean_ms"),
            "load_ms": _startup(m, "load_ms"),
            "first_call_ms": _startup(m, "first_call_ms"),
            "peak_gpu_mb": m.get("peak_gpu_memory_mb"),
            "errors": int(r["cards"]["error"].notna().sum()) if "error" in r["cards"] else 0,
        })
        row["startup_ms"] = row["load_ms"] + row["first_call_ms"]
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    cols = ["identifier", "device", "n", "top1", "top1_lo", "top1_hi", "top5", "top5_lo",
            "top5_hi", "name_top1",
            "name_top1_lo", "name_top1_hi", "name_top5", "coverage", "conf_precision",
            "conf_recall", "shortlist_recall",
            "miss_not_shortlisted", "miss_after_shortlist", "median_ms", "p95_ms", "mean_ms",
            "fps", "load_ms", "first_call_ms", "startup_ms", "peak_gpu_mb", "errors"]
    df = pd.DataFrame(rows)
    return df[[c for c in cols if c in df]].sort_values(["top1", "median_ms"],
                                                        ascending=[False, True])


def sweep_tables(runs: List[Dict[str, Any]]) -> tuple:
    swept = [r for r in runs if r["meta"]["kind"] == "identifier"
             and r["meta"]["source"].startswith("sweep_") and not r["cards"].empty]
    if not swept:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    cards = pd.concat([r["cards"] for r in swept], ignore_index=True)
    # Level 0 of every sweep is the plain run of the same crops
    plain = [r["cards"] for r in runs if r["meta"]["kind"] == "identifier"
             and r["meta"]["source"] == PLAIN_SOURCE
             and r["meta"]["identifier"] in set(cards["identifier"]) and not r["cards"].empty]
    for kind in cards["corruption"].dropna().unique():
        for df in plain:
            cards = pd.concat([cards, df.assign(corruption=kind, level=0.0)], ignore_index=True)
    long = identification_summary(cards, group_by=("identifier", "corruption", "level"), ci=True)
    long = long[[c for c in ["identifier", "corruption", "level", "n", "top1", "top1_lo",
                             "top1_hi", "top5", "top5_lo", "top5_hi", "name_top1",
                             "shortlist_recall", "coverage",
                             "conf_precision", "median_ms", "p95_ms"] if c in long]]
    labelled = long.assign(column=long["corruption"] + "_" + long["level"].map("{:g}".format))
    order = list(dict.fromkeys(labelled.sort_values(["corruption", "level"])["column"]))
    wide = {metric: labelled.pivot(index="identifier", columns="column", values=metric)[order]
            .reset_index() for metric in ("top1", "top5")}
    return long, wide["top1"], wide["top5"]


def exhaustive_table(runs: List[Dict[str, Any]]) -> pd.DataFrame:
    """Each *_exhaustive baseline vs. its shortlist identifier, on the same plain crops.

    The baseline only runs on the first --exhaustive-limit crops, so the shortlist run's rows are
    cut down to exactly those crops (matched by file name) before anything is compared.
    """
    plain = {r["meta"]["identifier"]: r["cards"] for r in runs
             if r["meta"]["kind"] == "identifier" and r["meta"]["source"] == PLAIN_SOURCE
             and not r["cards"].empty}
    rows = []
    for name, slow in plain.items():
        fast_name = name.removesuffix("_exhaustive")
        if fast_name == name or fast_name not in plain:
            continue
        slow = slow[slow["true_id"].notna()].astype({"sample": str})
        fast = plain[fast_name]
        fast = fast[fast["true_id"].notna()].astype({"sample": str})
        fast = fast[fast["sample"].isin(set(slow["sample"]))]
        both = slow.merge(fast, on="sample", suffixes=("_ex", "_sl"))
        if both.empty:
            continue
        ex_right = pd.to_numeric(both["rank_ex"], errors="coerce").fillna(-1) == 0
        sl_right = pd.to_numeric(both["rank_sl"], errors="coerce").fillna(-1) == 0
        s = identification_summary(fast[fast["sample"].isin(both["sample"])], ("identifier",)).iloc[0]
        e = identification_summary(slow[slow["sample"].isin(both["sample"])], ("identifier",)).iloc[0]
        rows.append({
            "identifier": fast_name, "baseline": name, "n": len(both),
            "shortlist_top1": s["top1"], "exhaustive_top1": e["top1"],
            "top1_diff": e["top1"] - s["top1"],
            # paired: both versions on the same crops, so resample crops, not each run alone
            **dict(zip(("top1_diff_lo", "top1_diff_hi"),
                       mean_ci(ex_right.to_numpy(float) - sl_right.to_numpy(float)))),
            "shortlist_name_top1": s["name_top1"], "exhaustive_name_top1": e["name_top1"],
            # numeric: a blank id read back from CSV makes the column float (128.0 vs 128)
            "same_top1": float((pd.to_numeric(both["top1_id_ex"], errors="coerce").astype(float)
                                == pd.to_numeric(both["top1_id_sl"], errors="coerce").astype(float)).mean()),
            "only_exhaustive_right": int((ex_right & ~sl_right).sum()),
            "only_shortlist_right": int((sl_right & ~ex_right).sum()),
            "shortlist_median_ms": s["median_ms"], "exhaustive_median_ms": e["median_ms"],
            "speedup": e["median_ms"] / s["median_ms"] if s["median_ms"] else float("nan"),
        })
    return pd.DataFrame(rows)


def corruption_labels_path() -> Path:
    """scripts/03c's labels.csv: the file name, card id and corruptions of every plain crop."""
    return get_config().path("identification_testing", "corrupted_cards_dir") / "labels.csv"


def corruption_table(runs: List[Dict[str, Any]], labels_path: Optional[Path] = None) -> pd.DataFrame:
    """Top-1 per identifier and 03c corruption on the plain crops (metrics.corruption_summary).

    Each identifier run's card rows are joined to labels.csv on the crop file name. If a joined
    row's card id disagrees with labels.csv, the crops were regenerated after the run: the table
    is skipped rather than pairing results with the wrong corruptions.
    """
    plain = [r["cards"] for r in runs if r["meta"]["kind"] == "identifier"
             and r["meta"]["source"] == PLAIN_SOURCE and not r["cards"].empty]
    labels_path = Path(labels_path) if labels_path else corruption_labels_path()
    if not plain or not labels_path.is_file():
        return pd.DataFrame()
    labels = pd.read_csv(labels_path, dtype={"file": str, "corruptions": str})
    cards = pd.concat(plain, ignore_index=True)
    cards = cards[cards["true_id"].notna()].astype({"sample": str})
    joined = cards.merge(labels[["file", "card_id", "corruptions"]], how="left",
                         left_on="sample", right_on="file", validate="many_to_one")
    unmatched = int(joined["file"].isna().sum())
    mismatched = int((joined["file"].notna()
                      & (pd.to_numeric(joined["card_id"], errors="coerce")
                         != pd.to_numeric(joined["true_id"], errors="coerce"))).sum())
    if unmatched or mismatched:
        print(f"Skipping corruptions.csv: {unmatched} crops missing from {labels_path} and "
              f"{mismatched} with a different card id (were the 03c crops regenerated after "
              "this run?)")
        return pd.DataFrame()
    return corruption_summary(joined, group_by=("identifier",))


def _detector_runs(runs: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Per detector, the run that best describes it alone (identifier none, else any)."""
    by_det: Dict[str, Dict[str, Any]] = {}
    for r in runs:
        m = r["meta"]
        if m["kind"] != "pipeline" or r["frames"].empty:
            continue
        current = by_det.get(m["detector"])
        if current is None or (m["identifier"] is None and current["meta"]["identifier"]):
            by_det[m["detector"]] = r
    return by_det


def detector_table(runs: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in _detector_runs(runs).values():
        m = r["meta"]
        row = detection_summary(r["frames"], r["cards"], group_by=("detector",), ci=True).iloc[0].to_dict()
        row.update({
            "device": _device(m),
            "load_ms": _startup(m, "detector_load_ms"),
            "first_call_ms": _startup(m, "detector_first_call_ms"),
            "peak_gpu_mb": m.get("peak_gpu_memory_mb") if m["identifier"] is None else None,
        })
        row["startup_ms"] = row["load_ms"] + row["first_call_ms"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("recall", ascending=False) if rows else pd.DataFrame()


def card_height_edges() -> List[float]:
    """benchmark.yaml evaluation.card_height_bands_px: the card-height band edges for pipelines.csv."""
    return list(get_config().benchmark.get("evaluation", {}).get("card_height_bands_px", [150, 190, 300]))


def pipeline_table(runs: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    edges = card_height_edges()
    for r in runs:
        m, cards, frames = r["meta"], r["cards"], r["frames"]
        if m["kind"] != "pipeline" or m["identifier"] is None or frames.empty:
            continue
        e2e = identification_summary(cards, group_by=("pipeline",), ci=True, cluster="sample").iloc[0]
        found = cards[cards["matched"].fillna(False).astype(bool)]
        found_top1 = (identification_summary(found, group_by=("pipeline",)).iloc[0]["top1"]
                      if not found.empty else float("nan"))
        n_gt = int(frames["n_gt"].sum())
        total = frames["total_ms"].dropna()
        startup = {k: _startup(m, k) for k in ("detector_load_ms", "detector_first_call_ms",
                                               "identifier_load_ms", "identifier_first_call_ms")}
        rows.append({
            "detector": m["detector"],
            "identifier": m["identifier"],
            "frames": len(frames),
            "cards": n_gt,
            "recall": frames["n_matched"].sum() / n_gt if n_gt else float("nan"),
            **dict(zip(("recall_lo", "recall_hi"), ratio_ci(frames["n_matched"], frames["n_gt"]))),
            "e2e_top1": e2e["top1"],          # labelled cards found AND named right
            "e2e_top1_lo": e2e["top1_lo"],    # error bars resample whole scenes
            "e2e_top1_hi": e2e["top1_hi"],
            "e2e_top5": e2e["top5"],
            "e2e_top5_lo": e2e.get("top5_lo"),
            "e2e_top5_hi": e2e.get("top5_hi"),
            "e2e_name_top1": e2e["name_top1"],
            "found_top1": found_top1,         # of the cards the detector found
            "conf_precision": e2e["conf_precision"],
            "fp_confident": e2e["fp_confident"],
            "detect_median_ms": float(frames["detect_ms"].median()),
            "identify_median_ms_card": _stat(m, "identify", "median_ms"),
            "identify_median_ms_frame": float(frames["identify_ms"].median()),
            "total_median_ms": float(total.median()) if len(total) else float("nan"),
            "total_p95_ms": float(np.percentile(total, 95)) if len(total) else float("nan"),
            "fps": 1000.0 / float(total.median()) if len(total) and total.median() > 0 else float("nan"),
            **startup,
            "startup_ms": float(np.nansum(list(startup.values()))),
            "peak_gpu_mb": m.get("peak_gpu_memory_mb"),
            "device": _device(m),
            # by card height in the frame and by crop orientation (runs logged before these
            # columns existed leave them out)
            **size_orientation_summary(cards, edges),
        })
    return (pd.DataFrame(rows).sort_values(["e2e_top1", "total_median_ms"], ascending=[False, True])
            if rows else pd.DataFrame())


def startup_table(runs: List[Dict[str, Any]]) -> pd.DataFrame:
    """One row per model: load, cold first call, warm median and how much slower cold is."""
    seen: Dict[tuple, Dict[str, Any]] = {}

    def add(kind: str, name: str, device: str, load: float, first: float, warm: float) -> None:
        if (kind, name) in seen or (load != load and first != first):
            return
        seen[(kind, name)] = {"kind": kind, "model": name, "device": device, "load_ms": load,
                              "first_call_ms": first, "startup_ms": load + first,
                              "warm_median_ms": warm,
                              "cold_vs_warm": first / warm if warm and warm == warm else float("nan")}

    for r in runs:  # identifier-only runs on plain crops first: the cleanest measurement
        m = r["meta"]
        if m["kind"] == "identifier" and m["source"] == PLAIN_SOURCE:
            add("identifier", m["identifier"], _device(m), _startup(m, "load_ms"),
                _startup(m, "first_call_ms"), _stat(m, "identify", "median_ms"))
    for r in _detector_runs(runs).values():  # the detector-alone run: its device is its own
        m = r["meta"]
        add("detector", m["detector"], _device(m), _startup(m, "detector_load_ms"),
            _startup(m, "detector_first_call_ms"), _stat(m, "detect", "median_ms"))
    for r in runs:
        m = r["meta"]
        if m["kind"] == "identifier":
            add("identifier", m["identifier"], _device(m), _startup(m, "load_ms"),
                _startup(m, "first_call_ms"), _stat(m, "identify", "median_ms"))
        elif m["kind"] == "pipeline":
            if m["identifier"]:
                add("identifier", m["identifier"], _device(m), _startup(m, "identifier_load_ms"),
                    _startup(m, "identifier_first_call_ms"), _stat(m, "identify", "median_ms"))
    df = pd.DataFrame(seen.values())
    return df.sort_values(["kind", "startup_ms"]) if not df.empty else df


def latency_table(runs: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in runs:
        m = r["meta"]
        stages = dict(m.get("latency", {}))
        if not r["frames"].empty and "total_ms" in r["frames"]:
            stages["frame_total"] = latency_stats(r["frames"]["total_ms"])
        for stage, stats in stages.items():
            rows.append({"run": r["name"], "kind": m["kind"], "source": m["source"],
                         "detector": m.get("detector"), "identifier": m.get("identifier"),
                         "device": _device(m), "stage": stage, **stats})
    return pd.DataFrame(rows)


def summarize(raw_dir: Path, out_dir: Path, args: argparse.Namespace) -> None:
    runs = load_runs(raw_dir)
    if not runs:
        print(f"No runs saved in {raw_dir}: nothing to summarize")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "identifiers": identifier_table(runs),
        "detectors": detector_table(runs),
        "pipelines": pipeline_table(runs),
        "startup": startup_table(runs),
        "latency": latency_table(runs),
        "corruptions": corruption_table(runs),
        "exhaustive": exhaustive_table(runs),
    }
    tables["sweeps"], tables["sweeps_top1"], tables["sweeps_top5"] = sweep_tables(runs)
    for name, df in tables.items():
        if not df.empty:
            df.to_csv(out_dir / f"{name}.csv", index=False)

    first = runs[0]["meta"]
    (out_dir / "run.json").write_text(json.dumps({
        "run_name": args.run_name,
        "summarized": _dt.datetime.now().isoformat(timespec="seconds"),
        "runs": len(runs),
        "git_commit": first.get("git_commit"),
        "hardware": first.get("hardware"),
        "arguments": {k: v for k, v in vars(args).items()},
    }, indent=2, default=str), encoding="utf-8")

    show = {
        "identifiers": ["identifier", "device", "n", "top1", "top1_lo", "top1_hi", "name_top1",
                        "conf_precision", "shortlist_recall", "median_ms", "p95_ms", "load_ms", "peak_gpu_mb"],
        "detectors": ["detector", "device", "frames", "precision", "recall", "mean_iou",
                      "empty_with_detections", "median_ms", "p95_ms", "fps", "load_ms",
                      "first_call_ms"],
        "pipelines": ["detector", "identifier", "recall", "e2e_top1", "found_top1",
                      "detect_median_ms", "identify_median_ms_frame", "total_median_ms",
                      "total_p95_ms", "fps", "startup_ms"],
        "startup": ["kind", "model", "device", "load_ms", "first_call_ms", "warm_median_ms",
                    "cold_vs_warm"],
        "sweeps_top1": None,
        "sweeps_top5": None,
        "exhaustive": ["identifier", "n", "shortlist_top1", "exhaustive_top1", "same_top1",
                       "only_exhaustive_right", "only_shortlist_right", "shortlist_median_ms",
                       "exhaustive_median_ms", "speedup"],
        "corruptions": ["identifier", "corruption", "n_with", "top1_with", "top1_without",
                        "raw_diff", "adjusted_effect"],
    }
    with pd.option_context("display.width", 200, "display.max_columns", 30,
                           "display.float_format", "{:,.3f}".format):
        for name, cols in show.items():
            df = tables[name]
            if df.empty:
                continue
            print(f"\n== {name} ==")
            print((df[[c for c in cols if c in df]] if cols else df).to_string(index=False))
    print(f"\nSummary tables -> {out_dir}")


# ==============================================================================
# Main
# ==============================================================================

def main() -> None:
    args = parse_args()
    cfg = get_config()
    raw_dir = cfg.path("evaluation", "raw_logs_dir") / args.run_name
    out_dir = cfg.path("evaluation", "summary_tables_dir") / args.run_name

    if not args.summarize_only:
        raw_dir.mkdir(parents=True, exist_ok=True)
        db = CardDatabase()
        try:
            run(args, db, raw_dir)
        except KeyboardInterrupt:
            print(f"\nInterrupted. Finished runs are saved; carry on with:\n"
                  f"  python scripts/04a_run_benchmark.py --run-name {args.run_name} --resume")
            sys.exit(130)
        if args.dry_run:
            if not any(raw_dir.iterdir()):
                raw_dir.rmdir()
            return
    elif not raw_dir.is_dir():
        raise SystemExit(f"No raw logs at {raw_dir}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # empty slices in partial runs
        summarize(raw_dir, out_dir, args)


if __name__ == "__main__":
    main()
```

### `scripts/04b_measure_startup.py`

```python
"""Cold startup and RAM of every detector / identifier, each in its own fresh process.

    python scripts/04b_measure_startup.py                                   # live models, 5 repeats
    python scripts/04b_measure_startup.py --models dinov3,dinov3_cpu --repeats 10
    python scripts/04b_measure_startup.py --between-runs "<command that empties the file cache>"
    python scripts/04b_measure_startup.py --run-name startup_1212 --resume    # carry on after Ctrl-C
    python scripts/04b_measure_startup.py --run-name startup_1212 --summarize-only
    python scripts/04b_measure_startup.py --dry-run                           # print the plan

Why a separate script: 04a_run_benchmark.py measures steady-state speed in one long process.
It pays the one-off costs (imports, CUDA context, cuBLAS / cuDNN) before timing anything, warms
every model up, and loads models one after another, so later ones start on a warm disk cache.
That's right for comparing models, but it hides what a user waits for when an app starts. Here
every measurement is a new Python process that loads exactly one model, with nothing paid ahead.

Each child process times, in order (time.perf_counter, GPU synced where a GPU is involved):
  * interpreter_ms:  process creation (psutil) -> this script's first line: Python itself
  * import_ms:       src + the harness (torch, OpenCV, pandas), shared by every model
  * device_init_ms:  GPU models only: CUDA / MPS context and a first tiny kernel (0 on the CPU)
  * db_ms:           identifiers only: the SQLite catalog (detectors don't need it)
  * load_ms:         building the model: its own library imports, weights, index, ONNX sessions
  * first_call_ms:   the cold first inference (cuBLAS / cuDNN and lazy CUDA modules land here)
  * warm_median_ms:  median of --warm-calls more calls, for comparison
  startup_ms = import + device_init + db + load + first_call   (script start -> first result)
  process_ms = interpreter + startup                           (process start -> first result)

and RAM (psutil resident memory, MiB) before / after each stage plus the process peak
(Windows peak working set; ru_maxrss elsewhere), and GPU memory resident after load / peak.
Test inputs (one 03c crop or one 02b test scene) are read before the model loads, untimed.

Disk cache: by default every model is first run once and thrown away ("prime"), so all repeats
see the same warm file cache. To measure true cold reads, clear the OS file cache before each
child with --between-runs (Windows: RAMMap -Ew, needs admin; Linux: drop_caches; macOS: purge);
priming is then skipped. Repeats run in a fresh shuffled order each round (--seed).

Output (paths.yaml evaluation.*):
    results/raw_logs/<run>/startup/<model>__r<k>.json   one child each (r0 = prime, not counted)
    results/summary_tables/<run>/
        startup_cold.csv          one row per counted child
        startup_cold_summary.csv  per model: median (min-max) stages, RAM, GPU memory; for
                                  dinov3 / radio, the extra GPU startup vs. the *_cpu twin, the
                                  time saved per card and the cards until the GPU pays off
        startup_cold.json         arguments, hardware, git commit
"""
from __future__ import annotations

import time

T0 = time.perf_counter()  # as early as possible: interpreter_ms ends here
T0_WALL = time.time()

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import psutil  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# Kept in step with src/evaluation/harness.py (checked by tests/test_evaluation.py), but not
# imported from it: importing the harness pulls in torch, which is one of the things timed here.
DETECTORS = ["classical", "yolo_obb"]
IDENTIFIERS = ["ocr", "phash", "sift", "orb", "sift_exhaustive", "orb_exhaustive",
               "dinov3", "radio", "dinov3_cpu", "radio_cpu"]
LIVE_MODELS = [n for n in IDENTIFIERS if not n.endswith("_exhaustive")] + DETECTORS
GPU_MODELS = {"dinov3", "radio", "yolo_obb"}  # run on benchmark.yaml's runtime device
CPU_TWINS = {"dinov3": "dinov3_cpu", "radio": "radio_cpu"}  # same model forced onto the CPU
EXHAUSTIVE_WARM_CALLS = 2  # *_exhaustive take seconds per call


# ==============================================================================
# Memory helpers
# ==============================================================================

def rss_mb(proc: psutil.Process) -> float:
    """Resident memory of the process right now, in MiB."""
    return proc.memory_info().rss / 2**20


def peak_rss_mb(proc: psutil.Process) -> float:
    """Most resident memory the process has held since it started, in MiB."""
    info = proc.memory_info()
    if hasattr(info, "peak_wset"):  # Windows
        return info.peak_wset / 2**20
    import resource  # macOS / Linux

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 1024  # bytes on macOS, KiB on Linux


# ==============================================================================
# Child: one model, one fresh process
# ==============================================================================

def measure(model: str, warm_calls: int) -> dict[str, Any]:
    """Load `model` in this (fresh) process and time every startup stage."""
    proc = psutil.Process()
    out: dict[str, Any] = {"model": model,
                           "kind": "detector" if model in DETECTORS else "identifier",
                           "interpreter_ms": (T0_WALL - proc.create_time()) * 1000,
                           "ram_start_mb": rss_mb(proc)}

    def since(t: float) -> float:
        return (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    import src  # noqa: F401  (sets the MPS fallback before torch loads)
    from src.evaluation.harness import (
        _git_commit,
        build_detector,
        build_identifier,
        load_corrupted_cards,
        load_scenes,
    )
    from src.evaluation.metrics import peak_memory_mb, reset_peak_memory
    from src.utils.config import get_config
    from src.utils.db import CardDatabase
    from src.utils.device import get_device, get_hardware_info, sync_device
    out["import_ms"] = since(t)
    out["ram_after_import_mb"] = rss_mb(proc)
    logging.getLogger("RapidOCR").addFilter(lambda record: record.levelno >= logging.ERROR)

    import torch

    cfg = get_config()
    device = (get_device(str(cfg.benchmark["runtime"]["device"])) if model in GPU_MODELS
              else torch.device("cpu"))
    out["device"] = str(device)
    t = time.perf_counter()
    if device.type != "cpu":
        torch.zeros(1, device=device).add_(1)
        sync_device(device)
    out["device_init_ms"] = since(t)

    t = time.perf_counter()
    db = CardDatabase()
    db_ms = since(t)
    out["db_ms"] = db_ms if out["kind"] == "identifier" else 0.0

    # Inputs, untimed: one 03c crop for identifiers, one 02b test scene for detectors
    if out["kind"] == "identifier":
        sample = load_corrupted_cards(db, limit=1)[0].load()
    else:
        sample = load_scenes(db, "test", limit=1)[0].load()
    out["ram_before_load_mb"] = rss_mb(proc)

    gpu = device if device.type != "cpu" else None
    reset_peak_memory(gpu)
    t = time.perf_counter()
    if out["kind"] == "identifier":
        built = build_identifier(model, db, cfg)
        call = built.identify
    else:
        built = build_detector(model, cfg)
        call = built.detect_and_rectify
    if gpu is not None:
        sync_device(gpu)
    out["load_ms"] = since(t)
    out["ram_after_load_mb"] = rss_mb(proc)
    if gpu is not None and gpu.type == "cuda":
        out["gpu_resident_mb"] = torch.cuda.memory_allocated(gpu) / 2**20

    def timed_call() -> float:
        t = time.perf_counter()
        call(sample)
        if gpu is not None:
            sync_device(gpu)
        return since(t)

    out["first_call_ms"] = timed_call()
    out["ram_after_first_mb"] = rss_mb(proc)

    n = min(warm_calls, EXHAUSTIVE_WARM_CALLS) if model.endswith("_exhaustive") else warm_calls
    warm = sorted(timed_call() for _ in range(n))
    out["warm_calls"] = n
    out["warm_median_ms"] = (warm[(n - 1) // 2] + warm[n // 2]) / 2 if n else math.nan
    out["ram_after_warm_mb"] = rss_mb(proc)
    out["ram_peak_mb"] = peak_rss_mb(proc)
    out["gpu_peak_mb"] = peak_memory_mb(gpu)

    out["startup_ms"] = sum(out[k] for k in ("import_ms", "device_init_ms", "db_ms", "load_ms",
                                             "first_call_ms"))
    out["process_ms"] = out["interpreter_ms"] + out["startup_ms"]
    out["ram_load_mb"] = out["ram_after_load_mb"] - out["ram_before_load_mb"]
    out["ram_model_mb"] = out["ram_after_warm_mb"] - out["ram_before_load_mb"]
    out["hardware"] = get_hardware_info(gpu or torch.device("cpu"))
    out["git_commit"] = _git_commit()
    return out


def child_main(model: str, out_path: Path, warm_calls: int) -> None:
    warnings.simplefilter("ignore")
    try:
        result = measure(model, warm_calls)
        code = 0
    except Exception as exc:  # report it to the parent instead of a bare traceback
        result = {"model": model, "error": f"{type(exc).__name__}: {exc}",
                  "traceback": traceback.format_exc()}
        code = 1
    out_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    sys.exit(code)


# ==============================================================================
# Parent: plan, launch children, summarize
# ==============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default="live",
                   help="live (default: every live identifier + both detectors), all (adds "
                        "*_exhaustive), or a comma list")
    p.add_argument("--repeats", type=int, default=5, help="counted runs per model (default 5)")
    p.add_argument("--warm-calls", type=int, default=20,
                   help="warm calls after the first, for warm_median_ms (default 20)")
    p.add_argument("--between-runs", default=None,
                   help="shell command run before every child, e.g. one that empties the OS "
                        "file cache; turns off priming")
    p.add_argument("--no-prime", action="store_true",
                   help="skip the thrown-away first run of each model")
    p.add_argument("--seed", type=int, default=0, help="shuffle seed for the run order")
    p.add_argument("--timeout", type=float, default=900, help="seconds per child (default 900)")
    p.add_argument("--run-name", default=None, help="default: startup_<start time>")
    p.add_argument("--resume", action="store_true", help="keep finished children, run the rest")
    p.add_argument("--summarize-only", action="store_true", help="rebuild the tables only")
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    p.add_argument("--child", default=None, help=argparse.SUPPRESS)
    p.add_argument("--out", default=None, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.child:
        return args

    if (args.resume or args.summarize_only) and not args.run_name:
        p.error("--resume and --summarize-only need --run-name")
    args.run_name = args.run_name or _dt.datetime.now().strftime("startup_%Y%m%d_%H%M%S")
    presets = {"live": LIVE_MODELS, "all": IDENTIFIERS + DETECTORS}
    names = presets.get(args.models) or [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in names if m not in IDENTIFIERS + DETECTORS]
    if unknown:
        p.error(f"unknown models: {', '.join(unknown)}")
    args.models = list(dict.fromkeys(names))
    args.prime = not args.no_prime and not args.between_runs
    return args


def cache_label(args: argparse.Namespace) -> str:
    if args.between_runs:
        return "after --between-runs"
    return "warm (primed)" if args.prime else "unprimed"


def plan_jobs(args: argparse.Namespace) -> list[tuple[str, int]]:
    """(model, repeat) in run order: primes first (repeat 0), then each round shuffled."""
    rng = random.Random(args.seed)
    jobs = [(m, 0) for m in args.models] if args.prime else []
    for r in range(1, args.repeats + 1):
        order = list(args.models)
        rng.shuffle(order)
        jobs += [(m, r) for m in order]
    return jobs


def run_children(args: argparse.Namespace, raw_dir: Path) -> None:
    jobs = plan_jobs(args)
    done = {p.stem for p in raw_dir.glob("*.json")} if raw_dir.is_dir() else set()
    if done and not args.resume and not args.dry_run:
        raise SystemExit(f"{raw_dir} already holds {len(done)} runs: add --resume to carry on, "
                         "or pick a new --run-name")
    todo = [(m, r) for m, r in jobs if f"{m}__r{r}" not in done]
    print(f"Run '{args.run_name}': {len(todo)} child processes to do"
          + (f", {len(jobs) - len(todo)} already saved" if len(todo) < len(jobs) else "")
          + f" | cache: {cache_label(args)}")
    if args.dry_run:
        for m, r in todo:
            print(f"  {m}  r{r}" + ("  (prime, not counted)" if r == 0 else ""))
        return
    raw_dir.mkdir(parents=True, exist_ok=True)
    for i, (model, rep) in enumerate(todo, 1):
        if args.between_runs:
            subprocess.run(args.between_runs, shell=True, check=False)
        out = raw_dir / f"{model}__r{rep}.json"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--child", model, "--out", str(out),
               "--warm-calls", str(args.warm_calls)]
        label = f"[{i}/{len(todo)}] {model} r{rep}" + (" (prime)" if rep == 0 else "")
        try:
            done_proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout,
                                       cwd=REPO, check=False)
        except subprocess.TimeoutExpired:
            out.write_text(json.dumps({"model": model, "error": f"timeout after {args.timeout} s"}),
                           encoding="utf-8")
            print(f"{label}: timed out")
            continue
        if not out.is_file():
            out.write_text(json.dumps({"model": model, "error": "child wrote no result",
                                       "stderr": done_proc.stderr[-2000:]}), encoding="utf-8")
        result = json.loads(out.read_text(encoding="utf-8"))
        result.update({"repeat": rep, "order": i, "cache": cache_label(args)})
        out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        if "error" in result:
            print(f"{label}: FAILED {result['error']}")
        else:
            print(f"{label}: startup {result['startup_ms']:,.0f} ms "
                  f"(load {result['load_ms']:,.0f}, first call {result['first_call_ms']:,.0f}) | "
                  f"RAM +{result['ram_model_mb']:,.0f} MiB, peak {result['ram_peak_mb']:,.0f} MiB")


STAGES = ["interpreter_ms", "import_ms", "device_init_ms", "db_ms", "load_ms", "first_call_ms",
          "startup_ms", "process_ms", "warm_median_ms"]
MEMORY = ["ram_after_import_mb", "ram_load_mb", "ram_model_mb", "ram_peak_mb", "gpu_resident_mb",
          "gpu_peak_mb"]


def summarize(raw_dir: Path, out_dir: Path, args: argparse.Namespace) -> None:
    import pandas as pd

    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(raw_dir.glob("*.json"))]
    if not rows:
        print(f"No runs saved in {raw_dir}: nothing to summarize")
        return
    failed = [r for r in rows if "error" in r]
    for r in failed:
        print(f"  failed: {r['model']} r{r.get('repeat')}: {r['error']}")
    counted = [r for r in rows if "error" not in r and r.get("repeat", 1) > 0]
    if not counted:
        print("No successful counted runs to summarize")
        return
    hardware, commit = counted[0].get("hardware"), counted[0].get("git_commit")
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("hardware", "git_commit")}
                       for r in counted])
    for col in STAGES + MEMORY:
        if col not in df:
            df[col] = float("nan")
    df = df.sort_values(["kind", "model", "repeat"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["model", "kind", "device", "repeat", "order", "cache"] + STAGES + \
        ["ram_start_mb", "ram_after_import_mb", "ram_before_load_mb", "ram_after_load_mb",
         "ram_after_first_mb", "ram_after_warm_mb"] + MEMORY[1:] + ["warm_calls"]
    df[[c for c in cols if c in df]].to_csv(out_dir / "startup_cold.csv", index=False)

    grouped = df.groupby(["kind", "model", "device"], sort=False)
    summary = grouped[STAGES + MEMORY].median()
    summary["startup_min_ms"] = grouped["startup_ms"].min()
    summary["startup_max_ms"] = grouped["startup_ms"].max()
    summary["n"] = grouped.size()
    summary = summary.reset_index()

    # When does the GPU pay off? Extra startup over the CPU twin / time saved per card.
    for gpu_name, cpu_name in CPU_TWINS.items():
        g, c = summary[summary["model"] == gpu_name], summary[summary["model"] == cpu_name]
        if g.empty or c.empty or str(g["device"].iloc[0]) == "cpu":
            continue
        extra = float(g["startup_ms"].iloc[0] - c["startup_ms"].iloc[0])
        saving = float(c["warm_median_ms"].iloc[0] - g["warm_median_ms"].iloc[0])
        cards = 0 if extra <= 0 else (math.ceil(extra / saving) if saving > 0 else float("nan"))
        summary.loc[g.index, ["cpu_twin", "gpu_extra_startup_ms", "saving_per_card_ms",
                              "breakeven_cards"]] = [cpu_name, extra, saving, cards]
    summary = summary.sort_values(["kind", "startup_ms"])
    summary.to_csv(out_dir / "startup_cold_summary.csv", index=False)

    (out_dir / "startup_cold.json").write_text(json.dumps({
        "run_name": args.run_name,
        "summarized": _dt.datetime.now().isoformat(timespec="seconds"),
        "children": len(rows), "counted": len(counted), "failed": len(failed),
        "cache": counted[0].get("cache"),
        "git_commit": commit, "hardware": hardware,
        "arguments": {k: v for k, v in vars(args).items() if k not in ("child", "out")},
    }, indent=2, default=str), encoding="utf-8")

    show = ["model", "device", "n", "import_ms", "device_init_ms", "load_ms", "first_call_ms",
            "startup_ms", "warm_median_ms", "ram_model_mb", "ram_peak_mb", "gpu_peak_mb",
            "breakeven_cards"]
    with pd.option_context("display.width", 220, "display.max_columns", 30,
                           "display.float_format", "{:,.1f}".format):
        print("\n== startup_cold_summary (medians) ==")
        print(summary[[c for c in show if c in summary]].to_string(index=False))
    print(f"\nSummary tables -> {out_dir}")


def main() -> None:
    args = parse_args()
    if args.child:
        child_main(args.child, Path(args.out), args.warm_calls)
        return
    from src.utils.config import get_config

    cfg = get_config()
    raw_dir = cfg.path("evaluation", "raw_logs_dir") / args.run_name / "startup"
    out_dir = cfg.path("evaluation", "summary_tables_dir") / args.run_name
    if not args.summarize_only:
        try:
            run_children(args, raw_dir)
        except KeyboardInterrupt:
            print(f"\nInterrupted. Finished runs are saved; carry on with:\n"
                  f"  python scripts/04b_measure_startup.py --run-name {args.run_name} --resume")
            sys.exit(130)
        if args.dry_run:
            return
    elif not raw_dir.is_dir():
        raise SystemExit(f"No raw logs at {raw_dir}")
    summarize(raw_dir, out_dir, args)


if __name__ == "__main__":
    main()
```

### `scripts/05_generate_plots.py`

```python
"""Charts from a finished scripts/04a_run_benchmark.py run (and the newest 04b run).

    python scripts/05_generate_plots.py                         # the newest 04a run
    python scripts/05_generate_plots.py --run-name full_1208
    python scripts/05_generate_plots.py --format svg --dpi 200

Reads results/summary_tables/<run>/ (and, for the distribution charts, results/raw_logs/<run>/)
and writes results/figures/<run>/. Where a summary has error bars (*_lo / *_hi, 95% bootstrap
ranges), the charts draw them.

From 04a_run_benchmark.py:
    identifier_accuracy_vs_latency   Top-1 on the corrupted crops vs warm median ms per card
                                     (log scale), GPU and CPU runs marked, 30 fps budget line
    identifier_latency_spread        per-card identify ms: box = quartiles, whiskers = p5-p95
    identifier_top1_vs_top5          Top-1 and Top-5 per identifier: how often the right card is
                                     the answer vs among the first five
    sweeps_top1                      Top-1 at every corruption level, one panel per corruption
    sweeps_top5                      the same for Top-5
    corruption_effects               heatmap: how much each 03c corruption changes each
                                     identifier's Top-1, adjusted for the crop's other ones
    exhaustive_vs_shortlist          sift / orb shortlist vs exhaustive Top-1 on the same crops
    shortlist_misses                 sift / orb: right, wrong though shortlisted, never shortlisted
    pipeline_accuracy                detector recall, Top-1 on found cards, end-to-end Top-1
    pipeline_accuracy_by_size        Top-1 on found cards per card-height band, one panel per
                                     detector, each band labelled with the cards scanned
    pipeline_accuracy_by_orientation Top-1 on found cards, upright vs turned (upside-down) crops
    pipeline_latency_breakdown       median detect + identify ms per frame, total median / p95
    pipeline_latency_vs_cards        median frame ms against the number of cards detected
    startup                          load + cold first call per model (warm process)

From 04b_measure_startup.py (this run's folder if it holds startup_cold_summary.csv, else the
newest folder that does):
    startup_cold                     process start -> first result, split into stages, per model
    memory_cold                      RAM each model adds, and its peak GPU memory

Each chart's numbers are in the summary CSV it is drawn from, which doubles as its table view.
A chart whose input is missing (e.g. a run without sweeps) is skipped with a note.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import (  # noqa: E402
    FuncFormatter,
    LogLocator,
    MaxNLocator,
    NullFormatter,
    PercentFormatter,
)

# Make `src` importable when run as a script from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import get_config  # noqa: E402

# ----------------------------------------------------------------------------------------------
# Style: categorical slots in fixed order (validated: adjacent CVD dE >= 11.8, normal >= 20.5 on
# white). Slots 2-5 sit below 3:1 contrast on white, so every chart that uses them also carries
# markers / direct labels, and the summary CSVs are the table view.
# ----------------------------------------------------------------------------------------------
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
MARKERS = ["o", "s", "D", "^", "v", "P", "X", "*"]

# Fixed identity -> slot, so an identifier keeps its colour in every chart and every run
IDENTIFIER_ORDER = ["sift", "orb", "dinov3", "radio", "ocr", "phash"]
DEVICE_COLOR = {"cuda": SERIES[0], "mps": SERIES[0], "cpu": SERIES[1]}
DEVICE_LABEL = {"cuda": "GPU", "mps": "GPU", "cpu": "CPU"}
FRAME_BUDGET_MS = 1000 / 30
# Diverging: red = hurts Top-1, blue = helps, neutral gray at zero (equal arms, symmetric scale)
DIVERGING = LinearSegmentedColormap.from_list("effect", ["#ec4647", "#efefef", "#2370cd"])

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_2,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "font.size": 9,
    "lines.linewidth": 2,
    "savefig.bbox": "tight",
    "savefig.facecolor": SURFACE,
})


def identifier_color(name: str) -> str:
    base = name.removesuffix("_cpu")
    return SERIES[IDENTIFIER_ORDER.index(base) % len(SERIES)] if base in IDENTIFIER_ORDER else TEXT_2


def identifier_marker(name: str) -> str:
    base = name.removesuffix("_cpu")
    return MARKERS[IDENTIFIER_ORDER.index(base) % len(MARKERS)] if base in IDENTIFIER_ORDER else "o"


def ms_formatter(value: float, _pos=None) -> str:
    if value >= 1000:
        return f"{value / 1000:g} s"
    return f"{value:g} ms"


def pipeline_label(detector: str, identifier) -> str:
    return f"{detector} + {identifier}" if isinstance(identifier, str) and identifier else f"{detector} alone"


def subtitle(fig: plt.Figure, text: str, y: float = -0.02) -> None:
    fig.text(0.0, y, text, ha="left", va="top", fontsize=7.5, color=TEXT_2, wrap=True)


def points(value: float) -> str:
    """A share as signed points, without a "-0" for tiny negatives."""
    rounded = round(value * 100)
    return f"{rounded:+d}" if rounded else "0"


def error_extent(df: pd.DataFrame, col: str) -> Optional[np.ndarray]:
    """[[below], [above]] distances from df[col] to its 95% range, or None without one."""
    lo, hi = f"{col}_lo", f"{col}_hi"
    if lo not in df or hi not in df or df[lo].isna().all():
        return None
    v = df[col].to_numpy(float)
    return np.vstack([np.clip(v - df[lo].to_numpy(float), 0, None),
                      np.clip(df[hi].to_numpy(float) - v, 0, None)])


def base_identifiers(names) -> List[str]:
    """Identifiers without their *_cpu / *_exhaustive twins (same model), in fixed order."""
    names = [n for n in dict.fromkeys(names) if not str(n).endswith(("_cpu", "_exhaustive"))]
    return [n for n in IDENTIFIER_ORDER if n in names] + sorted(set(names) - set(IDENTIFIER_ORDER))


# ----------------------------------------------------------------------------------------------
# Charts. Each takes (tables dir, raw logs dir, run info) and returns a figure, or None to skip.
# ----------------------------------------------------------------------------------------------

def plot_accuracy_vs_latency(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    df = read_csv(tables / "identifiers.csv")
    if df is None:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.axvline(FRAME_BUDGET_MS, color=TEXT_2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(FRAME_BUDGET_MS * 1.05, 0.02, "33 ms\n(one 30 fps frame)", transform=ax.get_xaxis_transform(),
            fontsize=7.5, color=TEXT_2, va="bottom")

    yerr = error_extent(df, "top1")
    if yerr is not None:
        ax.errorbar(df["median_ms"], df["top1"], yerr=yerr, fmt="none", ecolor=TEXT_2,
                    elinewidth=1, capsize=0, zorder=2)
    for _, r in df.iterrows():
        dev = str(r["device"])
        ax.scatter(r["median_ms"], r["top1"], s=64, color=DEVICE_COLOR.get(dev, TEXT_2),
                   edgecolor=SURFACE, linewidth=2, zorder=3)
    # Direct labels; GPU/CPU twins share Top-1, so place the CPU label below
    for _, r in df.iterrows():
        below = str(r["identifier"]).endswith("_cpu")
        ax.annotate(r["identifier"], (r["median_ms"], r["top1"]), xytext=(0, -12 if below else 8),
                    textcoords="offset points", ha="center", fontsize=8, color=TEXT)

    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(ms_formatter))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    lo = max(0.0, np.floor(df["top1"].min() * 10) / 10 - 0.05)
    ax.set_ylim(lo, 1.0)
    ax.set_xlim(df["median_ms"].min() / 2, df["median_ms"].max() * 2)
    ax.set_xlabel("Warm median identify time per card (log scale)")
    ax.set_ylabel("Top-1 accuracy (exact printing)")
    ax.set_title("Identifiers: accuracy vs latency on the corrupted crops")
    devices = sorted({DEVICE_LABEL.get(str(d), str(d)) for d in df["device"]})
    handles = [Line2D([], [], ls="", marker="o", ms=8, color=DEVICE_COLOR["cuda" if d == "GPU" else "cpu"],
                      label=d) for d in devices]
    ax.legend(handles=handles, loc="lower right")
    n = int(df["n"].max())
    bars = " Vertical lines: 95% range of Top-1." if yerr is not None else ""
    subtitle(fig, f"Up to {n:,} crops per identifier (the *_exhaustive baselines get fewer). "
                  f"Up and to the left is better.{bars} {hardware_note(info)}")
    return fig


def plot_latency_spread(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    files = sorted(raw.glob("corrupted_cards__*.cards.csv"))
    data: Dict[str, np.ndarray] = {}
    for f in files:
        name = f.name.split("__", 1)[1].removesuffix(".cards.csv")
        ms = pd.read_csv(f, usecols=["identify_ms"])["identify_ms"].dropna().to_numpy()
        if len(ms):
            data[name] = ms
    if not data:
        print("  (no raw corrupted_cards logs; skipping identifier_latency_spread)")
        return None
    names = sorted(data, key=lambda k: np.median(data[k]))
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(names) + 1.2))
    ax.axvline(FRAME_BUDGET_MS, color=TEXT_2, lw=1, ls=(0, (4, 3)), zorder=1)
    bp = ax.boxplot([data[n] for n in names], orientation="horizontal", whis=(5, 95), showfliers=False, widths=0.55,
                    patch_artist=True, medianprops=dict(color=TEXT, lw=2),
                    whiskerprops=dict(color=TEXT_2, lw=1), capprops=dict(color=TEXT_2, lw=1))
    for patch, n in zip(bp["boxes"], names):
        patch.set_facecolor(identifier_color(n))
        patch.set_edgecolor(SURFACE)
        patch.set_alpha(0.9)
    for i, n in enumerate(names, start=1):
        med, p95 = np.median(data[n]), np.percentile(data[n], 95)
        ax.text(p95 * 1.12, i, f"{ms_formatter(round(med, 1 if med < 10 else 0))} median",
                va="center", fontsize=7.5, color=TEXT_2,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1), zorder=4)
    ax.set_yticks(range(1, len(names) + 1), names, color=TEXT)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(ms_formatter))
    ax.set_xlim(right=max(np.percentile(v, 95) for v in data.values()) * 4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Identify time per card (log scale)")
    ax.set_title("Identifiers: per-card latency spread")
    subtitle(fig, "Box = 25th-75th percentile, line = median, whiskers = 5th-95th percentile. "
                  f"Dashed line = 33 ms (30 fps). {hardware_note(info)}")
    return fig


def plot_sweeps(tables: Path, raw: Path, info: dict, metric: str = "top1") -> Optional[plt.Figure]:
    df = read_csv(tables / "sweeps.csv")
    if df is None or df.empty:
        return None
    if metric not in df:
        print(f"  (sweeps.csv has no {metric}; skipping sweeps_{metric})")
        return None
    label = "Top-1" if metric == "top1" else "Top-5"
    corruptions = [c for c in ["blur", "tilt", "glare", "occlusion"] if c in set(df["corruption"])]
    corruptions += sorted(set(df["corruption"]) - set(corruptions))
    idents = [i for i in IDENTIFIER_ORDER if i in set(df["identifier"])]
    idents += sorted(set(df["identifier"]) - set(idents))
    x_labels = {"blur": "Gaussian blur kernel (px)", "tilt": "Perspective tilt (degrees)",
                "glare": "Glare opacity", "occlusion": "Share of card covered"}

    cols = 2 if len(corruptions) > 1 else 1
    rows = int(np.ceil(len(corruptions) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(8.5, 3.1 * rows + 0.4), sharey=True, squeeze=False)
    for ax, corr in zip(axes.flat, corruptions):
        sub = df[df["corruption"] == corr]
        for ident in idents:
            s = sub[sub["identifier"] == ident].sort_values("level")
            if s.empty:
                continue
            if f"{metric}_lo" in s and s[f"{metric}_lo"].notna().any():
                ax.fill_between(s["level"], s[f"{metric}_lo"], s[f"{metric}_hi"],
                                color=identifier_color(ident), alpha=0.15, lw=0)
            ax.plot(s["level"], s[metric], color=identifier_color(ident), marker=identifier_marker(ident),
                    ms=6, mec=SURFACE, mew=1.5, label=ident)
        ax.set_title(corr.capitalize())
        ax.set_xlabel(x_labels.get(corr, "Level"))
        levels = sorted(sub["level"].unique())
        ax.set_xticks(levels)
        if corr == "occlusion":
            ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        else:
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    for ax in axes.flat[len(corruptions):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(f"{label} accuracy")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[0, 0].set_ylim(0, 1.0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(f"Identifiers: {label} as each corruption gets stronger", x=0.0, ha="left", y=1.0,
                 fontsize=12, fontweight="bold", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.legend(handles, labels, loc="upper left", ncol=len(labels), bbox_to_anchor=(0.0, 0.97))
    n = int(df["n"].max())
    bands = " Shaded bands: 95% range." if f"{metric}_lo" in df else ""
    top5 = " Top-5: the right card is among the first five answers." if metric == "top5" else ""
    subtitle(fig, f"{n:,} crops per point; level 0 is the plain corrupted-crop run.{bands}{top5} "
                  f"Exact numbers: sweeps_{metric}.csv.")
    return fig


def plot_sweeps_top5(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    return plot_sweeps(tables, raw, info, metric="top5")


def plot_top1_vs_top5(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    df = read_csv(tables / "identifiers.csv")
    if df is None or "top5" not in df:
        return None
    # One row per model: the *_cpu twins score the same, the *_exhaustive ones saw fewer crops
    df = df[df["identifier"].isin(base_identifiers(df["identifier"]))]
    df = df.sort_values("top1", ascending=False).reset_index(drop=True)
    y = np.arange(len(df))
    h = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(df) + 1.4))
    for k, (col, lab) in enumerate([("top1", "Top-1 (the answer is right)"),
                                    ("top5", "Top-5 (right card among the first five)")]):
        offs = (k - 0.5) * (h + 0.04)
        ax.barh(y + offs, df[col], height=h, color=SERIES[k], edgecolor=SURFACE, linewidth=2, label=lab)
        xerr = error_extent(df, col)
        if xerr is not None:
            ax.errorbar(df[col], y + offs, xerr=xerr, fmt="none", ecolor=TEXT, elinewidth=1, capsize=0)
        ends = df[col].to_numpy(float) + (xerr[1] if xerr is not None else 0)
        for yi, v, end in zip(y + offs, df[col], ends):
            ax.text(end + 0.01, yi, f"{v:.1%}", va="center", fontsize=7, color=TEXT_2)
    ax.set_yticks(y, df["identifier"], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.2)
    ax.set_title("Identifiers: Top-1 vs Top-5 on the corrupted crops", pad=22)
    bars = " Black lines: 95% range." if error_extent(df, "top5") is not None else ""
    subtitle(fig, f"{int(df['n'].max()):,} crops per identifier, exact printing. The gap is how often the "
                  f"right card was a close runner-up, e.g. a pick list could recover it.{bars} "
                  "Numbers: identifiers.csv.")
    return fig


def plot_corruption_effects(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    df = read_csv(tables / "corruptions.csv")
    if df is None or df.empty:
        return None
    df = df[df["corruption"] != "(none)"]
    idents = base_identifiers(df["identifier"])
    df = df[df["identifier"].isin(idents)]
    grid = df.pivot(index="identifier", columns="corruption", values="adjusted_effect").reindex(idents)
    grid = grid[grid.mean().sort_values().index]  # most damaging corruption first
    has_ci = "adjusted_effect_lo" in df and df["adjusted_effect_lo"].notna().any()
    if has_ci:
        lo = df.pivot(index="identifier", columns="corruption", values="adjusted_effect_lo").reindex(
            index=grid.index, columns=grid.columns)
        hi = df.pivot(index="identifier", columns="corruption", values="adjusted_effect_hi").reindex(
            index=grid.index, columns=grid.columns)
    limit = float(np.nanmax(np.abs(grid.to_numpy()))) or 0.01

    fig, ax = plt.subplots(figsize=(0.75 * grid.shape[1] + 2.4, 0.5 * grid.shape[0] + 1.6))
    mesh = ax.pcolormesh(grid.to_numpy(), cmap=DIVERGING, vmin=-limit, vmax=limit,
                         edgecolors=SURFACE, linewidth=2)
    for i, ident in enumerate(grid.index):
        for j, corr in enumerate(grid.columns):
            v = grid.loc[ident, corr]
            if pd.isna(v):
                continue
            clear = has_ci and (lo.loc[ident, corr] > 0 or hi.loc[ident, corr] < 0)
            ax.text(j + 0.5, i + 0.5, points(v), ha="center", va="center", fontsize=7.5,
                    color=TEXT if clear or not has_ci else TEXT_2,
                    fontweight="bold" if clear else "normal")
    ax.set_xticks(np.arange(grid.shape[1]) + 0.5, [c.replace("_", " ") for c in grid.columns],
                  rotation=35, ha="right")
    ax.set_yticks(np.arange(grid.shape[0]) + 0.5, grid.index, color=TEXT)
    ax.invert_yaxis()
    ax.grid(False)
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    bar = fig.colorbar(mesh, ax=ax, fraction=0.04, pad=0.02)
    bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: points(v)))
    bar.set_label("Change in Top-1 (points)", color=TEXT_2)
    bar.outline.set_visible(False)
    ax.set_title("Identifiers: what each corruption costs, on the mixed 03c crops")
    note = " Bold = the 95% range excludes zero (a real effect); gray = could be noise." if has_ci else ""
    subtitle(fig, "Each crop carries several corruptions at once; a logistic regression holds the others "
                  f"apart. Red hurts, blue helps.{note} Numbers: corruptions.csv.", y=-0.12)
    return fig


def plot_exhaustive(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    df = read_csv(tables / "exhaustive.csv", quiet=True)
    if df is None or df.empty:
        print("  (exhaustive.csv not found; skipping exhaustive_vs_shortlist)")
        return None
    df = df.reset_index(drop=True)
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(7.5, 0.8 * len(df) + 1.4))
    for yi, r in df.iterrows():
        ax.plot([r["shortlist_top1"], r["exhaustive_top1"]], [yi, yi], color=GRID, lw=3, zorder=1)
    ax.scatter(df["shortlist_top1"], y, s=80, color=SERIES[0], edgecolor=SURFACE, linewidth=2,
               zorder=3, label="Shortlist (10 cards checked)")
    ax.scatter(df["exhaustive_top1"], y, s=80, color=SERIES[1], marker="s", edgecolor=SURFACE,
               linewidth=2, zorder=3, label="Exhaustive (every card checked)")
    for yi, r in df.iterrows():
        diff = f"{r['top1_diff'] * 100:+.0f} pts"
        if "top1_diff_lo" in r and pd.notna(r.get("top1_diff_lo")):
            diff += f" [{r['top1_diff_lo'] * 100:+.0f}, {r['top1_diff_hi'] * 100:+.0f}]"
        ax.text(1.01, yi, f"{diff} · shortlist {r['speedup']:.0f}x faster", va="center",
                fontsize=7.5, color=TEXT_2, transform=ax.get_yaxis_transform())
    ax.set_yticks(y, df["identifier"], color=TEXT)
    ax.invert_yaxis()
    ax.set_ylim(len(df) - 0.4, -0.6)
    low = float(min(df["shortlist_top1"].min(), df["exhaustive_top1"].min()))
    ax.set_xlim(max(0.0, np.floor(low * 10) / 10 - 0.05), 1.0)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.2)
    ax.set_xlabel("Top-1 accuracy (exact printing), same crops for both")
    ax.set_title("sift / orb: what the shortlist costs in accuracy", pad=22)
    subtitle(fig, f"{int(df['n'].max()):,} crops each. Brackets: 95% range of the difference (paired, "
                  "same crops). A range that includes 0 means no measurable loss. Numbers: exhaustive.csv.")
    return fig


def plot_shortlist_misses(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    df = read_csv(tables / "identifiers.csv")
    if df is None or "shortlist_recall" not in df or df["shortlist_recall"].isna().all():
        print("  (no shortlist_recall in identifiers.csv; skipping shortlist_misses)")
        return None
    df = df[df["shortlist_recall"].notna()].reset_index(drop=True)
    parts = [("top1", "Top-1 right"),
             ("miss_after_shortlist", "Wrong: true card shortlisted, RANSAC picked another"),
             ("miss_not_shortlisted", "Wrong: true card never shortlisted")]
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(df) + 1.6))
    left = np.zeros(len(df))
    for k, (col, lab) in enumerate(parts):
        vals = df[col].to_numpy(float)
        ax.barh(y, vals, left=left, height=0.55, color=SERIES[k], edgecolor=SURFACE, linewidth=2, label=lab)
        for yi, (l, v) in enumerate(zip(left, vals)):
            if v >= 0.04:
                ax.text(l + v / 2, yi, f"{v:.0%}", ha="center", va="center", fontsize=7.5, color=TEXT)
        left += vals
    ax.set_yticks(y, df["identifier"], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=1, borderaxespad=0.2)
    ax.set_title("sift / orb: where the misses happen", pad=52)
    subtitle(fig, "Plain 03c crops. A miss the shortlist caused needs a bigger shortlist "
                  "(shortlist_size, index_nprobe); one RANSAC caused needs a better match check. "
                  "Numbers: identifiers.csv.")
    return fig


def _pipelines(tables: Path) -> Optional[pd.DataFrame]:
    df = read_csv(tables / "pipelines.csv")
    if df is None:
        return None
    det = read_csv(tables / "detectors.csv", quiet=True)
    if det is not None:  # detector-alone rows, so the breakdown shows the detector's own cost
        alone = pd.DataFrame({"detector": det["detector"], "identifier": None, "recall": det["recall"],
                              "detect_median_ms": det["median_ms"], "identify_median_ms_frame": 0.0,
                              "total_median_ms": det["median_ms"], "total_p95_ms": det["p95_ms"]})
        df = pd.concat([alone, df], ignore_index=True)
    df["label"] = [pipeline_label(d, i) for d, i in zip(df["detector"], df["identifier"])]
    return df


def _height_bands(df: pd.DataFrame) -> List[Tuple[str, str]]:
    """(column suffix, axis label) for every card-height band pipelines.csv has, smallest first."""
    out = []
    for col in df.columns:
        if not col.startswith("cards_"):
            continue
        band = col[len("cards_"):]
        if band.startswith("lt"):
            label, key = f"<{band[2:]}", float(band[2:]) - 1e6
        elif band.startswith("ge"):
            label, key = f"{band[2:]}+", float(band[2:]) + 1e6
        else:
            lo, hi = band.split("_")
            label, key = f"{lo}\u2013{hi}", float(lo)
        out.append((key, band, label))
    return [(b, lab) for _, b, lab in sorted(out)]


def _bar_labels(ax, xs, vals, fontsize=6.5):
    for x, v in zip(xs, vals):
        if v == v:
            ax.text(x, v + 0.015, f"{v:.0%}", ha="center", va="bottom", fontsize=fontsize, color=TEXT_2)


def plot_pipeline_accuracy(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    df = read_csv(tables / "pipelines.csv")
    if df is None:
        return None
    df = df.assign(label=[pipeline_label(d, i) for d, i in zip(df["detector"], df["identifier"])])
    df = df.sort_values(["detector", "e2e_top1"], ascending=[False, False]).reset_index(drop=True)
    metrics = [("recall", "Detector recall"), ("found_top1", "Top-1 on found cards"),
               ("e2e_top1", "End-to-end Top-1 (found and named)")]
    y = np.arange(len(df))
    h = 0.26
    fig, ax = plt.subplots(figsize=(7.5, 0.75 * len(df) + 1.3))
    for k, (col, lab) in enumerate(metrics):
        offs = (k - 1) * (h + 0.02)
        ax.barh(y + offs, df[col], height=h, color=SERIES[k], edgecolor=SURFACE, linewidth=1, label=lab)
        xerr = error_extent(df, col)
        if xerr is not None:
            ax.errorbar(df[col], y + offs, xerr=xerr, fmt="none", ecolor=TEXT, elinewidth=1, capsize=0)
        ends = df[col].to_numpy(float) + (xerr[1] if xerr is not None else 0)
        for yi, v, end in zip(y + offs, df[col], ends):
            ax.text(end + 0.01, yi, f"{v:.0%}", va="center", fontsize=7, color=TEXT_2)
    ax.set_yticks(y, df["label"], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, borderaxespad=0.2)
    ax.set_title("Detector + identifier: accuracy on the test scenes", pad=24)
    frames = int(df["frames"].max())
    cards = int(df["cards"].max())
    bars = (" Black lines: 95% range (resampling whole scenes)."
            if error_extent(df, "e2e_top1") is not None else "")
    subtitle(fig, f"{frames:,} scenes, {cards:,} labelled cards. End-to-end Top-1 counts a missed card "
                  f"as wrong.{bars}")
    return fig


def _pipelines_with(tables: Path, col: str) -> Optional[pd.DataFrame]:
    """pipelines.csv with display labels, or None (with a note) if it lacks `col`."""
    df = read_csv(tables / "pipelines.csv")
    if df is None:
        return None
    if col not in df or df[col].isna().all():
        print(f"  (no {col} in pipelines.csv: a run from before these columns; skipping)")
        return None
    df = df.assign(label=[pipeline_label(d, i) for d, i in zip(df["detector"], df["identifier"])])
    return df.sort_values(["detector", "e2e_top1"], ascending=[False, False]).reset_index(drop=True)


def plot_pipeline_by_size(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    df = _pipelines_with(tables, "found_top1_lt150")
    if df is None:
        return None
    bands = _height_bands(df)
    detectors = list(dict.fromkeys(df["detector"]))
    idents = list(dict.fromkeys(df["identifier"]))
    palette = [SERIES[1], SERIES[0], SERIES[3], SERIES[4], SERIES[6]]
    color = {i: palette[k % len(palette)] for k, i in enumerate(idents)}
    fig, axes = plt.subplots(1, len(detectors), figsize=(5.2 * len(detectors), 4.6), sharey=True,
                             squeeze=False)
    for ax, det in zip(axes[0], detectors):
        sub = df[df["detector"] == det].reset_index(drop=True)
        x = np.arange(len(bands))
        w = 0.8 / max(len(sub), 1)
        for k, (_, r) in enumerate(sub.iterrows()):
            vals = [r[f"found_top1_{b}"] for b, _ in bands]
            xs = x + (k - (len(sub) - 1) / 2) * w
            ax.bar(xs, vals, width=w * 0.92, color=color[r["identifier"]], label=str(r["identifier"]))
            _bar_labels(ax, xs, vals, fontsize=6.5)
        scanned = [int(sub[f"found_{b}"].max()) for b, _ in bands]
        ax.set_xticks(x, [f"{lab}\nn = {n:,}" for (_, lab), n in zip(bands, scanned)], fontsize=8, color=TEXT)
        ax.set_xlabel("Card height in the frame (px)")
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.grid(axis="x", visible=False)
        ax.set_title(det, fontsize=10)
    axes[0][0].set_ylabel("Top-1 on found cards")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, 0.94), ncol=len(labels),
               frameon=False)
    fig.suptitle("Detector + identifier: Top-1 on found cards by card height", x=0.0, ha="left",
                 fontsize=11, fontweight="bold", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    subtitle(fig, "Card height: the labelled card's height in the frame. n = cards scanned (found and "
                  "identified) in each band; Top-1 is over those. Bands: benchmark.yaml "
                  "evaluation.card_height_bands_px. Numbers: pipelines.csv (found_top1_<band>, found_<band>).")
    return fig


def plot_pipeline_by_orientation(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    df = _pipelines_with(tables, "found_top1_turned")
    if df is None:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 0.62 * len(df) + 1.4))
    y = np.arange(len(df))
    h = 0.38
    for k, (c, n_col, lab, colr) in enumerate([
            ("found_top1_upright", "found_upright", "Upright crop", SERIES[2]),
            ("found_top1_turned", "found_turned", "Turned crop (almost all 180\u00b0)", SERIES[7])]):
        ys = y + (k - 0.5) * h
        ax.barh(ys, df[c], height=h * 0.92, color=colr, label=lab)
        for yi, v, n in zip(ys, df[c], df[n_col]):
            ax.text((v if v == v else 0) + 0.012, yi, f"{v:.0%}   n = {int(n):,}", va="center",
                    fontsize=7, color=TEXT_2)
    ax.set_yticks(y, df["label"], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.2)
    ax.set_title("Detector + identifier: Top-1 on found cards by crop orientation", pad=24)
    share = df.groupby("detector")["upright_share"].first()
    subtitle(fig, "How the detector's crop is turned against the printed card ("
                  + ", ".join(f"{d}: {v:.0%} upright" for d, v in share.items())
                  + "). n = found cards in each group. Numbers: pipelines.csv "
                    "(found_top1_upright / _turned, found_upright / _turned).")
    return fig


def plot_pipeline_latency(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    df = _pipelines(tables)
    if df is None:
        return None
    df = df.sort_values(["detector", "total_median_ms"], ascending=[False, True]).reset_index(drop=True)
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(df) + 1.3))
    ax.axvline(FRAME_BUDGET_MS, color=TEXT_2, lw=1, ls=(0, (4, 3)), zorder=1)
    det = df["detect_median_ms"].to_numpy(float)
    ide = df["identify_median_ms_frame"].fillna(0).to_numpy(float)
    ax.barh(y, det, height=0.6, color=SERIES[0], edgecolor=SURFACE, linewidth=2, label="Detect")
    ax.barh(y, ide, left=det, height=0.6, color=SERIES[1], edgecolor=SURFACE, linewidth=2,
            label="Identify (all cards in the frame)")
    for yi, (stack, tot, p95) in enumerate(zip(det + ide, df["total_median_ms"], df["total_p95_ms"])):
        ax.text(stack + 4, yi, f"{tot:.0f} ms median · {p95:.0f} ms p95", va="center", fontsize=7.5, color=TEXT_2,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1), zorder=4)
    ax.set_yticks(y, df["label"], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, (det + ide).max() * 1.55)
    ax.xaxis.set_major_formatter(FuncFormatter(ms_formatter))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_xlabel("Median time per frame")
    ax.set_title("Detector + identifier: where the frame time goes")
    subtitle(fig, "Bars are the median of each stage, so they need not add up to the median total printed "
                  f"beside them. Dashed line = 33 ms (30 fps). {hardware_note(info)}")
    return fig


def plot_latency_vs_cards(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    files = sorted(raw.glob("scenes_*__*.frames.csv"))
    if not files:
        print("  (no raw scene frame logs; skipping pipeline_latency_vs_cards)")
        return None
    frames = pd.concat([pd.read_csv(f, usecols=["detector", "identifier", "n_det", "total_ms"]) for f in files],
                       ignore_index=True)
    detectors = [d for d in ["yolo_obb", "classical"] if d in set(frames["detector"])]
    detectors += sorted(set(frames["detector"]) - set(detectors))
    fig, axes = plt.subplots(1, len(detectors), figsize=(4.4 * len(detectors), 3.6), squeeze=False)
    order = [None, "phash", "dinov3", "orb", "radio", "sift", "ocr"]
    for ax, det in zip(axes[0], detectors):
        sub = frames[frames["detector"] == det]
        idents = list(dict.fromkeys(i if isinstance(i, str) else None for i in sub["identifier"]))
        idents.sort(key=lambda i: order.index(i) if i in order else len(order))
        for ident in idents:
            s = sub[sub["identifier"].isna()] if ident is None else sub[sub["identifier"] == ident]
            g = s.groupby("n_det")["total_ms"].agg(["median", "size"])
            g = g[g["size"] >= 5]  # a median over fewer frames is noise
            if g.empty:
                continue
            color = TEXT_2 if ident is None else identifier_color(ident)
            ax.plot(g.index, g["median"], color=color, marker="o" if ident is None else identifier_marker(ident),
                    ms=5, mec=SURFACE, mew=1, label=ident or "detector alone",
                    ls=(0, (3, 2)) if ident is None else "-")
        ax.axhline(FRAME_BUDGET_MS, color=TEXT_2, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(ms_formatter))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(det)
        ax.set_xlabel("Cards detected in the frame")
        ax.legend(loc="upper left")
    axes[0, 0].set_ylabel("Median frame time (log scale)")
    fig.suptitle("Detector + identifier: frame time vs cards on the table", x=0.0, ha="left", y=1.03,
                 fontsize=12, fontweight="bold", color=TEXT)
    fig.tight_layout()
    subtitle(fig, "Points with fewer than 5 frames are left out. Dashed horizontal line = 33 ms (30 fps). "
                  f"{hardware_note(info)}")
    return fig


def plot_startup(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    df = read_csv(tables / "startup.csv")
    if df is None:
        return None
    df = df.sort_values("startup_ms").reset_index(drop=True)
    df["label"] = [f"{m} ({k})" if k == "detector" else str(m) for m, k in zip(df["model"], df["kind"])]
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(7.5, 0.4 * len(df) + 1.3))
    load = df["load_ms"].to_numpy(float)
    first = df["first_call_ms"].to_numpy(float)
    ax.barh(y, load, height=0.6, color=SERIES[0], edgecolor=SURFACE, linewidth=2, label="Load (weights, index)")
    ax.barh(y, first, left=load, height=0.6, color=SERIES[1], edgecolor=SURFACE, linewidth=2,
            label="Cold first call")
    for yi, (tot, warm) in enumerate(zip(df["startup_ms"], df["warm_median_ms"])):
        ax.text(tot + 15, yi, f"{tot / 1000:.2f} s  (warm call {warm:.0f} ms)" if warm >= 1
                else f"{tot / 1000:.2f} s  (warm call {warm:.1f} ms)", va="center", fontsize=7.5, color=TEXT_2)
    ax.set_yticks(y, df["label"], color=TEXT)
    ax.set_xlim(0, df["startup_ms"].max() * 1.45)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v / 1000:g} s"))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_xlabel("Time from build to first result")
    ax.set_title("Start-up cost per model")
    subtitle(fig, "Process-wide costs (imports, CUDA context) are paid before timing, so these are each model's own. "
                  f"{hardware_note(info)}")
    return fig


STAGES = [("interpreter_ms", "Python start"), ("import_ms", "Shared imports (torch, OpenCV)"),
          ("device_init_ms", "GPU setup"), ("db_ms", "Card catalog"),
          ("load_ms", "Model load (own imports, weights, index)"), ("first_call_ms", "Cold first call")]


def cold_summary(tables: Path) -> Optional[tuple]:
    """(04b's startup_cold_summary.csv, its run info): this run's folder, else the newest one."""
    found = [tables] if (tables / "startup_cold_summary.csv").exists() else sorted(
        (p for p in tables.parent.glob("*") if (p / "startup_cold_summary.csv").exists()),
        key=lambda p: p.stat().st_mtime)[-1:]
    if not found:
        print("  (no 04b run (startup_cold_summary.csv) found; skipping)")
        return None
    folder = found[0]
    meta_path = folder / "startup_cold.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta.setdefault("run_name", folder.name)
    return pd.read_csv(folder / "startup_cold_summary.csv"), meta


def model_label(model: str, kind: str, device: str) -> str:
    where = DEVICE_LABEL.get(str(device).split(":")[0], str(device))
    return f"{model} ({'detector, ' if kind == 'detector' else ''}{where})"


def plot_startup_cold(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    found = cold_summary(tables)
    if found is None:
        return None
    df, meta = found
    df = df.sort_values("process_ms").reset_index(drop=True)
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(df) + 1.9))
    left = np.zeros(len(df))
    for k, (col, lab) in enumerate(STAGES):
        vals = df[col].fillna(0).to_numpy(float) if col in df else np.zeros(len(df))
        ax.barh(y, vals, left=left, height=0.6, color=SERIES[k], edgecolor=SURFACE, linewidth=2, label=lab)
        left += vals
    for yi, r in df.iterrows():
        note = f"{r['process_ms'] / 1000:.1f} s"
        if pd.notna(r.get("breakeven_cards")):
            note += f" · GPU pays off after {r['breakeven_cards']:.0f} cards"
        ax.text(left[yi] + left.max() * 0.01, yi, note, va="center", fontsize=7.5, color=TEXT_2)
    ax.set_yticks(y, [model_label(m, k, d) for m, k, d in zip(df["model"], df["kind"], df["device"])],
                  color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, left.max() * 1.45)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v / 1000:g} s"))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, borderaxespad=0.2)
    ax.set_xlabel("Median time from process start to first result")
    ax.set_title("Cold start-up: what a user waits for, per model", pad=36)
    hw = meta.get("hardware", {})
    note = ", ".join(p for p in (hw.get("gpu_name"), hw.get("os")) if p)
    subtitle(fig, f"Each model in its own fresh process, median of {int(df['n'].max())} runs, "
                  f"disk cache: {meta.get('cache', 'unknown')}. Pays-off = cards after which the GPU's "
                  f"slower start is won back. {meta['run_name']}: {note}. Numbers: startup_cold_summary.csv.")
    return fig


def plot_memory_cold(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    found = cold_summary(tables)
    if found is None:
        return None
    df, meta = found
    df = df.sort_values("ram_model_mb").reset_index(drop=True)
    series = [("ram_model_mb", "RAM the model adds"), ("gpu_peak_mb", "Peak GPU memory")]
    series = [(c, lab) for c, lab in series if c in df and df[c].notna().any()]
    y = np.arange(len(df))
    h = 0.36 if len(series) > 1 else 0.6
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(df) + 1.6))
    for k, (col, lab) in enumerate(series):
        offs = (k - (len(series) - 1) / 2) * (h + 0.04)
        vals = df[col].to_numpy(float)
        ax.barh(y + offs, np.nan_to_num(vals), height=h, color=SERIES[k], edgecolor=SURFACE,
                linewidth=2, label=lab)
        for yi, v in zip(y + offs, vals):
            if pd.notna(v):
                ax.text(v + np.nanmax(df[[c for c, _ in series]].to_numpy()) * 0.01, yi, f"{v:,.0f} MiB",
                        va="center", fontsize=7, color=TEXT_2)
    ax.set_yticks(y, [model_label(m, k, d) for m, k, d in zip(df["model"], df["kind"], df["device"])],
                  color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, np.nanmax(df[[c for c, _ in series]].to_numpy()) * 1.25)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:,.0f} MiB"))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("Memory per model")
    subtitle(fig, "RAM the model adds = resident memory after its warm calls minus before it loaded (shared "
                  "imports excluded). GPU memory only for models on the GPU. "
                  f"{meta['run_name']}. Numbers: startup_cold_summary.csv.")
    return fig


CHARTS: Dict[str, Callable[[Path, Path, dict], Optional[plt.Figure]]] = {
    "identifier_accuracy_vs_latency": plot_accuracy_vs_latency,
    "identifier_latency_spread": plot_latency_spread,
    "identifier_top1_vs_top5": plot_top1_vs_top5,
    "sweeps_top1": plot_sweeps,
    "sweeps_top5": plot_sweeps_top5,
    "corruption_effects": plot_corruption_effects,
    "exhaustive_vs_shortlist": plot_exhaustive,
    "shortlist_misses": plot_shortlist_misses,
    "pipeline_accuracy": plot_pipeline_accuracy,
    "pipeline_accuracy_by_size": plot_pipeline_by_size,
    "pipeline_accuracy_by_orientation": plot_pipeline_by_orientation,
    "pipeline_latency_breakdown": plot_pipeline_latency,
    "pipeline_latency_vs_cards": plot_latency_vs_cards,
    "startup": plot_startup,
    "startup_cold": plot_startup_cold,
    "memory_cold": plot_memory_cold,
}


# ----------------------------------------------------------------------------------------------
# Plumbing
# ----------------------------------------------------------------------------------------------

def read_csv(path: Path, quiet: bool = False) -> Optional[pd.DataFrame]:
    if not path.exists():
        if not quiet:
            print(f"  ({path.name} not found; skipping)")
        return None
    return pd.read_csv(path)


def hardware_note(info: dict) -> str:
    hw = info.get("hardware", {})
    parts = [hw.get("gpu_name"), hw.get("os")]
    note = ", ".join(p for p in parts if p)
    return f"{info.get('run_name', '')}: {note}." if note else ""


def latest_run(tables_root: Path) -> str:
    """The newest 04a run (it writes run.json); a 04b-only folder only if there is no 04a run."""
    folders = [p for p in tables_root.iterdir() if p.is_dir()] if tables_root.exists() else []
    runs = [p for p in folders if (p / "run.json").exists()] or [p for p in folders if any(p.glob("*.csv"))]
    if not runs:
        raise SystemExit(f"No summarized runs in {tables_root}. Run scripts/04a_run_benchmark.py first.")
    return max(runs, key=lambda p: p.stat().st_mtime).name


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", help="Folder under results/summary_tables (default: the newest)")
    p.add_argument("--format", default="png", choices=["png", "svg", "pdf"], help="Image format (default png)")
    p.add_argument("--dpi", type=int, default=160, help="Raster resolution (default 160)")
    p.add_argument("--only", help=f"Comma list of charts to draw (default all): {', '.join(CHARTS)}")
    p.add_argument("--out-dir", type=Path, help="Override results/figures/<run>")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    cfg = get_config()
    tables_root = cfg.path("evaluation", "summary_tables_dir")
    run = args.run_name or latest_run(tables_root)
    tables = tables_root / run
    raw = cfg.path("evaluation", "raw_logs_dir") / run
    if not tables.is_dir():
        raise SystemExit(f"{tables} does not exist. Summarize the run with "
                         f"`python scripts/04a_run_benchmark.py --run-name {run} --summarize-only`.")
    out = args.out_dir or cfg.path("evaluation", "figures_dir") / run
    out.mkdir(parents=True, exist_ok=True)
    info_path = tables / "run.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {"run_name": run}

    wanted = [c.strip() for c in args.only.split(",")] if args.only else list(CHARTS)
    unknown = set(wanted) - set(CHARTS)
    if unknown:
        raise SystemExit(f"Unknown chart(s): {', '.join(sorted(unknown))}. Choose from {', '.join(CHARTS)}.")

    print(f"Run {run}  ->  {out}")
    written = 0
    for name in wanted:
        fig = CHARTS[name](tables, raw, info)
        if fig is None:
            continue
        path = out / f"{name}.{args.format}"
        fig.savefig(path, dpi=args.dpi)
        plt.close(fig)
        written += 1
        print(f"  {path.name}")
    print(f"{written} chart(s) written.")


if __name__ == "__main__":
    main()
```

### `src/__init__.py`

```python
import os

# Apple Silicon: run PyTorch ops that have no MPS (Apple GPU) kernel on the CPU instead of
# raising NotImplementedError. PyTorch reads this once, when torch is first imported, so it is
# set here: this package's __init__ runs before any src module (or worker process) imports torch.
# setdefault keeps an explicit PYTORCH_ENABLE_MPS_FALLBACK=0 from the shell, e.g. to find slow ops.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# macOS: the faiss-cpu and torch wheels each bundle libomp.dylib, and loading both copies crashes
# the process. This links faiss's copy to torch's the first time it finds them separate (e.g. in
# a fresh venv), so no setup step is needed. It must run before anything imports faiss.
from src._openmp import ensure_single_libomp  # noqa: E402

ensure_single_libomp()
```

### `src/_openmp.py`

```python
"""macOS only: make faiss-cpu share torch's OpenMP runtime, so both can load in one process.

The macOS pip wheels of faiss-cpu and torch each bundle their own copy of LLVM's libomp.dylib.
With both loaded (scripts/02a_build_indices.py, the foundation identifiers, the sandbox) the
second copy aborts the process with "OMP: Error #15 ... libomp.dylib already initialized", and
the suggested KMP_DUPLICATE_LIB_OK=TRUE workaround deadlocks the two runtimes instead.

ensure_single_libomp() replaces faiss's copy with a symlink to torch's, so only one runtime is
ever loaded. pip can't run post-install steps, so src/__init__.py calls this on every import:
it repairs a fresh venv (or one where pip just reinstalled faiss-cpu) once, and afterwards is
a quick check. It must run before faiss is first imported. Windows and Linux are untouched.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import warnings
from pathlib import Path
from typing import Optional


def _package_dir(name: str) -> Optional[Path]:
    """Folder of an installed top-level package, found without importing it."""
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(list(spec.submodule_search_locations)[0])


def ensure_single_libomp() -> None:
    if sys.platform != "darwin":
        return
    faiss_dir, torch_dir = _package_dir("faiss"), _package_dir("torch")
    if faiss_dir is None or torch_dir is None:
        return  # Only a clash when both are installed

    faiss_omp = faiss_dir / ".dylibs" / "libomp.dylib"
    torch_omp = torch_dir / "lib" / "libomp.dylib"
    if faiss_omp.is_symlink() or not faiss_omp.is_file() or not torch_omp.is_file():
        return  # Already linked, or a faiss/torch build that doesn't bundle its own copy

    target = os.path.relpath(torch_omp, faiss_omp.parent)
    backup = faiss_omp.with_name("libomp.dylib.bak")
    tmp = faiss_omp.with_name(f"libomp.dylib.{os.getpid()}.tmp")
    try:
        # Keep faiss's original for undoing (delete the link, rename .bak back). os.replace
        # swaps in the link atomically, so parallel processes never see the file missing.
        if not backup.exists():
            try:
                os.link(faiss_omp, backup)
            except FileExistsError:
                pass
        os.symlink(target, tmp)
        os.replace(tmp, faiss_omp)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        warnings.warn(
            f"Could not link faiss's OpenMP runtime to torch's ({exc}). Importing faiss and torch "
            f"in the same process will abort with 'OMP: Error #15'. Fix by hand with:\n"
            f"  mv '{faiss_omp}' '{backup}' && ln -s '{target}' '{faiss_omp}'",
            RuntimeWarning,
            stacklevel=2,
        )
```

### `src/detection/__init__.py`

```python

```

### `src/detection/base.py`

```python
"""Shared output contract for Stage 1 detectors, so the evaluation harness can treat the
classical (contour) and YOLO-OBB detectors interchangeably."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class DetectedCard:
    """Standardized output for a single detected and rectified card instance.

    Attributes:
        rectified_crop: Upright, perspective-warped BGR crop at camera.yaml's rectification
            size (360x503), cut from the full-resolution frame.
        quad_points: 4x2 float32 array of the frame coordinates that map to the crop's
            [TL, TR, BR, BL] corners. For a card lying sideways (exerted, or a location) these
            are the card's own corners, not the frame's top-left-first order.
        confidence: Detector confidence score in [0.0, 1.0]; 1.0 for detectors without one.
        metadata: Optional detector diagnostics (e.g., contour area ratio, OBB angle).
        visible_mask: uint8 mask the size of rectified_crop, 255 where the card itself shows,
            0 where another detected card lies on top of it (that area of rectified_crop is
            blacked out). None until occlusion masking runs.
    """

    rectified_crop: np.ndarray
    quad_points: np.ndarray
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    visible_mask: Optional[np.ndarray] = None


class BaseDetector(ABC):
    """Abstract base class for Stage 1 card detection and perspective rectification."""

    @abstractmethod
    def detect_and_rectify(self, frame: np.ndarray) -> List[DetectedCard]:
        """Detect card candidates in a raw camera frame and warp each to upright view.

        Args:
            frame: Raw BGR video frame from webcam, iPhone 16, or evaluation clip.

        Returns:
            List of DetectedCard instances sorted by descending confidence/area.
        """
        raise NotImplementedError


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points clockwise as [TL, TR, BR, BL].

    Sorts by angle around the centroid rather than by x+y / y-x, which can pick the same point
    twice when a card sits near 45 degrees.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    # Image y points down, so increasing atan2 angle runs clockwise on screen
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]
    # Start at the top-left (smallest x + y)
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def warp_card(frame: np.ndarray, corners: np.ndarray, width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
    """Warp a card's 4 frame corners to an upright width x height crop.

    Returns (crop, source corners used), the corners in the order that maps to the crop's
    [TL, TR, BR, BL]. Raises ValueError for a degenerate quad (collinear or repeated corners),
    which has no meaningful perspective transform.
    """
    src_pts = order_corners(corners)
    if abs(cv2.contourArea(src_pts)) < 1.0:
        raise ValueError(f"Degenerate card quad (zero area): {src_pts.tolist()}")
    tl, tr, _, bl = src_pts

    # A card lying sideways (exerted, or a location) has its long edge across: start the
    # corners at its bottom-left so the warp also turns it 90 degrees clockwise
    if np.linalg.norm(tr - tl) > np.linalg.norm(bl - tl):
        src_pts = np.roll(src_pts, 1, axis=0)

    # Every card is warped to the same upright size, so downstream crops and descriptors
    # see a consistent scale no matter how far the card is from the camera
    dst_pts = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                       dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return cv2.warpPerspective(frame, matrix, (width, height)), src_pts
```

### `src/detection/classical.py`

```python
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.detection.base import BaseDetector, DetectedCard, warp_card
from src.detection.occlusion import mask_overlapping_cards
from src.utils.config import get_config


class ClassicalDetector(BaseDetector):
    """Training-free classical computer vision card detector and rectifier.

    Pipeline:
      1. CLAHE on the LAB lightness channel to even out tabletop lighting.
      2. Gaussian blur + grayscale + Canny edge detection, plus a dilate/erode copy of the
         edges that bridges small gaps in card outlines.
      3. Contours from both edge maps, filtered by area (frame-size ratio), Lorcana aspect
         ratio (~63mm x 88mm -> ~0.716) and rectangularity, keeping the largest of any
         nested outlines.
      4. Corner ordering [TL, TR, BR, BL] (rotated for sideways cards) and a perspective
         warp of the full-resolution frame to upright dimensions (default 360x503).
    """

    # Step images edge_detection returns, in order
    STEP_NAMES = ["Original", "CLAHE normalized", "Gaussian blur", "Grayscale",
                  "Canny edges", "Dilate + erode", "Contours", "Bounds"]

    def __init__(
        self,
        camera_cfg: Optional[Dict[str, Any]] = None,
        benchmark_cfg: Optional[Dict[str, Any]] = None,
        detect_width: Optional[int] = None,
    ) -> None:
        camera_cfg = camera_cfg or get_config().camera
        benchmark_cfg = benchmark_cfg or get_config().benchmark

        # Target rectified dimensions from camera.yaml (default 360 x 503)
        rect_cfg = camera_cfg["rectification"]
        self.target_width: int = int(rect_cfg["target_width"])
        self.target_height: int = int(rect_cfg["target_height"])
        self.card_aspect_ratio: float = float(rect_cfg["card_aspect_ratio"])

        # Classical hyperparameters from benchmark.yaml
        cls_cfg = benchmark_cfg["detectors"]["classical"]
        self.clahe_clip_limit: float = float(cls_cfg["clahe_clip_limit"])
        self.canny_low, self.canny_high = (int(t) for t in cls_cfg["canny_thresholds"])
        self.min_area_ratio: float = float(cls_cfg["min_contour_area_ratio"])
        self.aspect_ratio_tol: float = float(cls_cfg["aspect_ratio_tolerance"])
        self.clahe_tile_grid: Tuple[int, int] = (8, 8)
        self.blur_kernel: int = 5
        self.morph_kernel: int = 5
        # The photo's own frame can pass every shape check, so skip near-full-image boxes
        self.max_area_ratio: float = 0.9
        self.mask_overlaps: bool = bool(benchmark_cfg["detectors"].get("mask_overlaps", True))
        # Hull area / rotated-rect area a real card outline reaches (see _find_cards)
        self.min_rectangularity: float = 0.9

        # Finding cards doesn't need full resolution, but reading them does: with detect_width
        # the search runs on a copy that wide, while cards are still warped out of the
        # full-resolution frame for OCR
        self.detect_width = detect_width

        self._clahe = cv2.createCLAHE(clipLimit=self.clahe_clip_limit, tileGridSize=self.clahe_tile_grid)

    def _warp_quad(self, frame: np.ndarray, box: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Warp a card's corners to an upright crop. Returns (crop, source corners used)."""
        return warp_card(frame, box, self.target_width, self.target_height)

    def _edge_pipeline(self, img: np.ndarray) -> Dict[str, np.ndarray]:
        """Lighting normalization through closed edges, keyed by step name."""
        # Normalize Lighting (CLAHE)
        l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
        l = self._clahe.apply(l)
        normalized = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

        blurred = cv2.GaussianBlur(normalized, (self.blur_kernel, self.blur_kernel), 0)
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)

        edges = cv2.Canny(gray, self.canny_low, self.canny_high)
        kernel = np.ones((self.morph_kernel, self.morph_kernel), np.uint8)
        closed = cv2.erode(cv2.dilate(edges, kernel, iterations=1), kernel, iterations=1)

        return {"normalized": normalized, "blurred": blurred, "gray": gray,
                "edges": edges, "closed": closed}

    def _find_cards(
        self, img: np.ndarray, edges: np.ndarray, closed: np.ndarray
    ) -> List[Tuple[np.ndarray, float, float]]:
        """Card outlines in `img` as (int box, area ratio, rectangularity), largest first."""
        # Find all contours, not just the outermost: a card whose outline touches another edge
        # (wood grain, the table's edge) merges into that shape's outer contour, but its own
        # outline still shows up as an inner one. The raw edges keep thin borders apart; the
        # closed edges bridge small gaps in an outline.
        contours = []
        for edge_map in (edges, closed):
            contours += cv2.findContours(edge_map, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]

        frame_area = img.shape[0] * img.shape[1]
        min_area = self.min_area_ratio * frame_area

        # Filter for card shape
        candidates = []
        for c in contours:
            # Cheap first pass: most contours are specks, and a rotated rect is never larger
            # than the upright bounding box
            _, _, bw, bh = cv2.boundingRect(c)
            if bw * bh < min_area:
                continue

            rect = cv2.minAreaRect(c)
            box = np.int32(cv2.boxPoints(rect))
            if len(box) != 4:
                continue

            w, h = rect[1]
            if w * h < min_area or w * h > self.max_area_ratio * frame_area:
                continue

            aspect_ratio = min(w, h) / max(w, h)
            if abs(aspect_ratio - self.card_aspect_ratio) > self.aspect_ratio_tol:
                continue

            # A card outline with small gaps at the corners traces along the edge line instead of
            # enclosing the card, so its own area is unreliable; its convex hull still fills the
            # rotated rect, while a merged blob of several cards does not.
            rectangularity = cv2.contourArea(cv2.convexHull(c)) / (w * h)
            if rectangularity < self.min_rectangularity:
                continue

            candidates.append((w * h, rect, box, rectangularity))

        # One card yields several nested outlines (card edge, inner edge of its border, ...), so
        # keep the largest and drop any candidate centered inside a card already kept
        cards = []
        for area, rect, box, rectangularity in sorted(candidates, key=lambda c: -c[0]):
            if any(cv2.pointPolygonTest(kept.astype(np.float32), rect[0], False) >= 0
                   for kept, _, _ in cards):
                continue
            cards.append((box, area / frame_area, rectangularity))
        return cards

    def edge_detection(
        self, frame: np.ndarray, detect_width: Optional[int] = None
    ) -> Tuple[List[np.ndarray], List[DetectedCard]]:
        """detect_and_rectify plus the intermediate images (see STEP_NAMES), for debugging.

        detect_width overrides the constructor's; the step images are at the search size.
        """
        detect_width = detect_width or self.detect_width
        scale = 1.0
        img = frame
        if detect_width and frame.shape[1] > detect_width:
            scale = detect_width / frame.shape[1]
            img = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        steps = self._edge_pipeline(img)
        found = self._find_cards(img, steps["edges"], steps["closed"])

        img_contours, img_bounds = img.copy(), img.copy()
        detections = []
        for box, area_ratio, rectangularity in found:
            cv2.drawContours(img_contours, [box], -1, (0, 0, 255), 6)
            x, y, w, h = cv2.boundingRect(box)
            cv2.rectangle(img_bounds, (x, y), (x + w, y + h), (255, 0, 0), 3)

            # Straighten the card, cut from the full-resolution frame
            crop, quad = self._warp_quad(frame, box / scale)
            detections.append(DetectedCard(
                rectified_crop=crop,
                quad_points=quad,
                metadata={
                    # Upright bounding box (x, y, w, h) in full-resolution frame pixels
                    "bbox": (int(x / scale), int(y / scale), int(w / scale), int(h / scale)),
                    "area_ratio": area_ratio,
                    "rectangularity": rectangularity,
                },
            ))

        step_images = [img, steps["normalized"], steps["blurred"], steps["gray"],
                       steps["edges"], steps["closed"], img_contours, img_bounds]
        return step_images, detections

    def detect_and_rectify(self, frame: np.ndarray) -> List[DetectedCard]:
        """Detect cards in `frame` and warp each to 360x503 BGR, largest first."""
        if frame is None or frame.size == 0:
            return []
        detections = self.edge_detection(frame)[1]
        if self.mask_overlaps:
            mask_overlapping_cards(frame, detections)
        return detections
```

### `src/detection/occlusion.py`

```python
"""Mask out the parts of a rectified card that other detected cards lie on top of.

The detectors label every card with its full outline, even when part of it is hidden under
another card. Warping that outline also pulls in the top card's art, so an identifier may
match the top card instead. The fix:

  1. Stacking order: for every pair of overlapping quads, check which card's edge shows inside
     the other one. Only the top card's border is visible across the overlap; the lower
     card's edge there is hidden under the top card's art, so it shows no consistent step
     in color.
  2. Masking: map the outline of each card above into the lower card's upright crop (same
     homography as its warp) and black that area out. The crop keeps its 360x503 (5:7) size and orientation.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.detection.base import DetectedCard

# The smallest overlap, as a fraction of the smaller card's area, that is worth checking
MIN_OVERLAP_FRACTION = 0.01
# Pixels per edge sample, and how far (as a fraction of the card's short side) to look either side of an edge
SAMPLE_SPACING = 3.0
PROBE_FRACTION = 0.02
# How far into the other card an edge sample has to be, so the other card's own border doesn't count
INSIDE_MARGIN_FRACTION = 0.03
# Keeps the edge score finite for a perfectly flat border (8-bit color units)
BORDER_SPREAD_EPS = 5.0
# Grow the mask by this fraction of the crop width, to cover the top card's border, shadow and quad error
MASK_DILATE_FRACTION = 0.015


def _quad_area(quad: np.ndarray) -> float:
    return float(abs(cv2.contourArea(quad.astype(np.float32))))


def _overlap_area(a: np.ndarray, b: np.ndarray) -> float:
    area, _ = cv2.intersectConvexConvex(a.astype(np.float32), b.astype(np.float32))
    return float(area)


def _sample_color(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinear colors (N, C) at float points (N, 2) of a float32 image."""
    map_xy = pts.astype(np.float32).reshape(-1, 1, 2)
    out = cv2.remap(img, map_xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return out.reshape(len(pts), -1)


def edge_visibility(img: np.ndarray, quad: np.ndarray, other: np.ndarray) -> Optional[float]:
    """How clearly `quad`'s outline shows where it runs inside `other`.

    Samples the outline every few pixels and keeps the points well inside `other`. Two cues:
      - step: the color change across the edge (outside vs inside, a few pixels away); the
        best of a few shifts along the normal absorbs small quad errors.
      - spread: how much the color just inside the edge varies along it. On the top card
        that strip is its own border (fairly uniform); on a hidden card it is the top
        card's art.
    Returns median step / (spread + BORDER_SPREAD_EPS), or None if no part of the outline
    lies inside `other`.
    """
    quad = quad.astype(np.float32)
    center = quad.mean(axis=0)
    sides = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
    short = float(sides.min())
    probe = max(2.0, PROBE_FRACTION * short)
    margin = max(3.0, INSIDE_MARGIN_FRACTION * short)
    contour = other.astype(np.float32).reshape(-1, 1, 2)
    h, w = img.shape[:2]

    points, normals = [], []
    for k in range(4):
        p0, p1 = quad[k], quad[(k + 1) % 4]
        length = float(np.linalg.norm(p1 - p0))
        if length < 1:
            continue
        direction = (p1 - p0) / length
        normal = np.array([-direction[1], direction[0]], np.float32)
        if np.dot(normal, (p0 + p1) / 2 - center) < 0:  # point it outward
            normal = -normal
        # Skip the rounded corners: only the straight run of each edge
        for t in np.arange(0.08 * length, 0.92 * length, SAMPLE_SPACING):
            p = p0 + direction * t
            if not (2 * probe <= p[0] < w - 2 * probe and 2 * probe <= p[1] < h - 2 * probe):
                continue
            if cv2.pointPolygonTest(contour, (float(p[0]), float(p[1])), True) < margin:
                continue
            points.append(p)
            normals.append(normal)

    if len(points) < 5:
        return None
    pts, nrm = np.array(points, np.float32), np.array(normals, np.float32)
    best = np.zeros(len(pts), np.float32)
    spread = np.inf
    for shift in (-1.0, -0.5, 0.0, 0.5, 1.0):
        edge = pts + nrm * shift * probe
        outside = _sample_color(img, edge + nrm * probe)
        inside = _sample_color(img, edge - nrm * probe)
        best = np.maximum(best, np.linalg.norm(outside - inside, axis=1))
        spread = min(spread, float(np.median(np.linalg.norm(inside - np.median(inside, axis=0), axis=1))))
    return float(np.median(best)) / (spread + BORDER_SPREAD_EPS)


def stacking_pairs(frame: np.ndarray, quads: List[np.ndarray],
                   confidences: Optional[List[float]] = None) -> List[Tuple[int, int]]:
    """(top, bottom) index pairs for every two overlapping quads, in frame coordinates."""
    if len(quads) < 2:
        return []
    confidences = confidences or [1.0] * len(quads)
    img: Optional[np.ndarray] = None
    areas = [_quad_area(q) for q in quads]

    pairs = []
    for i in range(len(quads)):
        for j in range(i + 1, len(quads)):
            if _overlap_area(quads[i], quads[j]) < MIN_OVERLAP_FRACTION * min(areas[i], areas[j]):
                continue
            if img is None:  # only blur the frame once two cards actually overlap
                img = cv2.GaussianBlur(frame, (5, 5), 0).astype(np.float32)
            vis_i = edge_visibility(img, quads[i], quads[j])
            vis_j = edge_visibility(img, quads[j], quads[i])
            if vis_i is None and vis_j is None:
                continue
            if vis_j is None:      # only i's outline crosses j, so i lies inside j: i is on top
                i_on_top = True
            elif vis_i is None:
                i_on_top = False
            elif vis_i != vis_j:
                i_on_top = vis_i > vis_j
            else:
                i_on_top = confidences[i] >= confidences[j]
            pairs.append((i, j) if i_on_top else (j, i))
    return pairs


def crop_homography(card: DetectedCard) -> np.ndarray:
    """The frame -> crop perspective transform the card was warped with."""
    h, w = card.rectified_crop.shape[:2]
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    return cv2.getPerspectiveTransform(card.quad_points.astype(np.float32), dst)


def mask_overlapping_cards(frame: np.ndarray, cards: List[DetectedCard]) -> List[DetectedCard]:
    """Black out the parts of each card's crop that lie under another detected card, in place.

    Sets card.visible_mask (uint8, 255 = the card's own visible pixels) on every card, and
    metadata["occluded_by"] (indices into `cards`) and metadata["visible_fraction"].
    Returns `cards` for chaining.
    """
    quads = [c.quad_points for c in cards]
    above: List[List[int]] = [[] for _ in cards]
    for top, bottom in stacking_pairs(frame, quads, [c.confidence for c in cards]):
        above[bottom].append(top)

    for idx, card in enumerate(cards):
        h, w = card.rectified_crop.shape[:2]
        hidden = np.zeros((h, w), np.uint8)
        if above[idx]:
            matrix = crop_homography(card)
            for top in above[idx]:
                poly = cv2.perspectiveTransform(quads[top].reshape(-1, 1, 2).astype(np.float32), matrix)
                cv2.fillPoly(hidden, [np.round(poly).astype(np.int32)], 255)
            k = max(3, int(round(MASK_DILATE_FRACTION * w)) * 2 + 1)
            hidden = cv2.dilate(hidden, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

        visible = cv2.bitwise_not(hidden)
        if hidden.any():
            crop = card.rectified_crop.copy()
            crop[hidden > 0] = 0  # black out every card lying on top
            card.rectified_crop = crop

        card.visible_mask = visible
        card.metadata["occluded_by"] = list(above[idx])
        card.metadata["visible_fraction"] = float(np.count_nonzero(visible)) / visible.size
    return cards
```

### `src/detection/yolo_obb.py`

```python
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from ultralytics import YOLO

from src.detection.base import BaseDetector, DetectedCard, warp_card
from src.detection.occlusion import mask_overlapping_cards
from src.utils.config import ROOT_DIR, get_config
from src.utils.device import get_device, supports_fp16


class YOLOOBBDetector(BaseDetector):
    """Learned card detector: a YOLO oriented-bounding-box model plus perspective rectification.

    Pipeline:
      1. YOLO-OBB inference with models/best.pt (paths.yaml's models.yolo_obb_weights, written
         by scripts/02c_train_yolo_obb.py) at benchmark.yaml's imgsz,
         confidence and NMS IoU thresholds, on benchmark.yaml's runtime device.
      2. Each box's 4 corners (full-resolution frame pixels) ordered [TL, TR, BR, BL], rotated
         for sideways cards, and warped to the same upright size as the classical detector
         (default 360x503), so identifiers see identical crops from either detector.
      3. Occlusion masking (benchmark.yaml detectors.mask_overlaps): where two cards overlap,
         the one underneath gets the top card's area filled in its crop (src/detection/occlusion.py).
    """

    def __init__(
        self,
        paths_cfg: Optional[Dict[str, Any]] = None,
        camera_cfg: Optional[Dict[str, Any]] = None,
        benchmark_cfg: Optional[Dict[str, Any]] = None,
        device: Optional[str] = None,
    ) -> None:
        paths_cfg = paths_cfg or get_config().paths
        camera_cfg = camera_cfg or get_config().camera
        benchmark_cfg = benchmark_cfg or get_config().benchmark

        rect_cfg = camera_cfg["rectification"]
        self.target_width: int = int(rect_cfg["target_width"])
        self.target_height: int = int(rect_cfg["target_height"])

        yolo_cfg = benchmark_cfg["detectors"]["yolo_obb"]
        self.conf_threshold: float = float(yolo_cfg["conf_threshold"])
        self.iou_threshold: float = float(yolo_cfg["iou_threshold"])
        self.imgsz: int = int(yolo_cfg["imgsz"])
        self.mask_overlaps: bool = bool(benchmark_cfg["detectors"].get("mask_overlaps", True))

        runtime = benchmark_cfg["runtime"]
        self.device = get_device(device or str(runtime["device"]))
        self.use_fp16 = bool(runtime["use_fp16"]) and supports_fp16(self.device)

        weights = ROOT_DIR / paths_cfg["models"]["yolo_obb_weights"]  # absolute paths pass through
        if not weights.exists():
            raise FileNotFoundError(f"YOLO-OBB weights not found: '{weights}'")
        self.model = YOLO(str(weights), task="obb")
        self.class_names: Dict[int, str] = dict(self.model.names)

    def detect_and_rectify(self, frame: np.ndarray) -> List[DetectedCard]:
        """Detect cards in `frame` and warp each to 360x503 BGR, most confident first."""
        if frame is None or frame.size == 0:
            return []

        # Ultralytics takes a numpy frame as BGR, like OpenCV, and letterboxes it to imgsz itself;
        # returned coordinates are already scaled back to the full-resolution frame
        result = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device.type,
            quantize=16 if self.use_fp16 else 32,
            verbose=False,
        )[0]

        obb = result.obb
        if obb is None or len(obb) == 0:
            return []

        corners = obb.xyxyxyxy.cpu().numpy()  # (N, 4, 2) frame pixels
        xywhr = obb.xywhr.cpu().numpy()        # (N, 5) center, size, rotation in radians
        confs = obb.conf.cpu().numpy()
        classes = obb.cls.cpu().numpy().astype(int)

        detections = []
        for i in np.argsort(-confs):
            # Straighten the card, cut from the full-resolution frame
            try:
                crop, quad = warp_card(frame, corners[i], self.target_width, self.target_height)
            except ValueError:
                continue  # a collapsed box has nothing to warp
            # Upright bounding box, clipped: a card at the frame's edge gets corners outside it
            h, w = frame.shape[:2]
            x0, y0 = np.clip(corners[i].min(axis=0), 0, (w, h))
            x1, y1 = np.clip(corners[i].max(axis=0), 0, (w, h))
            detections.append(DetectedCard(
                rectified_crop=crop,
                quad_points=quad,
                confidence=float(confs[i]),
                metadata={
                    # (x, y, w, h) in full-resolution frame pixels
                    "bbox": (int(x0), int(y0), int(x1 - x0), int(y1 - y0)),
                    "obb_xywhr": tuple(float(v) for v in xywhr[i]),
                    "angle_deg": float(np.degrees(xywhr[i][4])),
                    "class_id": int(classes[i]),
                    "class_name": self.class_names.get(int(classes[i]), str(classes[i])),
                },
            ))
        if self.mask_overlaps:
            mask_overlapping_cards(frame, detections)
        return detections
```

### `src/evaluation/__init__.py`

```python

```

### `src/evaluation/harness.py`

```python
"""Benchmark harness: feeds identical inputs to every pipeline and logs one row per card.

Two kinds of run, both returning a RunResult (raw rows plus run metadata):

  * Identifier only: `run_identifier` on CropSamples, rectified card crops with a known card.
    Sources: scripts/03c's corrupted crops (`load_corrupted_cards`), optionally pushed through
    one benchmark.yaml corruption sweep level (`sweep`).
  * Detector + identifier: `run_pipeline` on Scenes, whole frames with every card's corners and
    id. Source: scripts/02b's held-out test split (`load_scenes`). Each detection is matched to
    a labelled card (polygon IoU >= metrics.MATCH_IOU); matched crops are identified and scored
    against that card, unmatched labelled cards count as misses, and unmatched detections are
    logged as negatives (true_id empty) to check each identifier's `confident` flag.

Each run first spends `warmup` untimed passes (benchmark.yaml runtime.warmup_frames) so GPU
kernels, caches and lazy loads don't land in the first timings. Startup is measured too:
`load_ms` (building the model: weights, index, session) and `first_call_ms` (the cold first
inference, before any warm-up), both in meta["startup"]. Times come from StageTimer,
which syncs the models' GPUs around every stage. `run_identifiers` / `run_pipelines` build one
model at a time and free its GPU memory (clear_memory) before the next one loads.

RunResult.save() writes, under paths.yaml evaluation.raw_logs_dir:
    <name>.cards.csv    one row per card: true card, ranked predictions, rank, confident, ms
    <name>.frames.csv   detector runs only: one row per frame (cards found, detect / total ms)
    <name>.meta.json    pipeline, source, hardware (get_hardware_info), peak GPU memory,
                        latency summary, git commit and the benchmark.yaml it ran with
"""
from __future__ import annotations

if __name__ == "__main__":  # library module: import it, don't run it
    raise SystemExit("src/evaluation/harness.py is a library module and can't be run on its own. "
                     "Import it (from src.evaluation.harness import ...) or run a script in scripts/.")

import csv
import datetime as _dt
import functools
import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import cv2
import numpy as np
import pandas as pd

from src.detection.base import BaseDetector, DetectedCard
from src.evaluation.metrics import (
    MATCH_IOU,
    card_height_px,
    crop_rotation,
    match_detections,
    name_rank,
    peak_memory_mb,
    rank_of,
    reset_peak_memory,
)
from src.identification.base import BaseIdentifier, IdentificationResult
from src.utils.config import ProjectConfig, get_config
from src.utils.corruptions import Corruptor
from src.utils.db import CardDatabase
from src.utils.device import clear_memory, get_device, get_hardware_info, sync_device
from src.utils.timer import StageTimer

DETECTORS = ["classical", "yolo_obb"]
IDENTIFIERS = ["ocr", "phash", "sift", "orb", "sift_exhaustive", "orb_exhaustive",
               "dinov3", "radio", "dinov3_cpu", "radio_cpu"]
DETECT_WIDTH = 960  # classical detector searches a copy this wide; cards are still cut at full res


# ==============================================================================
# Building detectors and identifiers by name
# ==============================================================================

def build_detector(name: str, cfg: Optional[ProjectConfig] = None,
                   detect_width: int = DETECT_WIDTH) -> BaseDetector:
    """Lazy-load the requested Stage 1 detector."""
    cfg = cfg or get_config()
    if name == "classical":
        from src.detection.classical import ClassicalDetector
        return ClassicalDetector(cfg.camera, cfg.benchmark, detect_width=detect_width)
    if name == "yolo_obb":
        from src.detection.yolo_obb import YOLOOBBDetector
        return YOLOOBBDetector(cfg.paths, cfg.camera, cfg.benchmark)
    raise ValueError(f"Unknown detector: {name}")


def build_identifier(name: str, db: CardDatabase, cfg: Optional[ProjectConfig] = None,
                     threads: int = -1) -> BaseIdentifier:
    """Lazy-load the requested Stage 2 identifier (threads caps OCR's CPU cores; -1 = all)."""
    cfg = cfg or get_config()
    if name == "ocr":
        from src.identification.ocr import OCRIdentifier
        return OCRIdentifier(db, cfg.paths, cfg.camera, cfg.benchmark, threads=threads)
    if name == "phash":
        from src.identification.phash import PHashIdentifier
        return PHashIdentifier(db, cfg.paths, cfg.benchmark)
    if name in ("sift", "orb", "sift_exhaustive", "orb_exhaustive"):
        # <algorithm>_exhaustive matches every card instead of using the FAISS shortlist
        from src.identification.features import FeatureIdentifier
        algorithm, _, exhaustive = name.partition("_")
        return FeatureIdentifier(db, cfg.paths, cfg.benchmark, algorithm=algorithm,
                                 search="exhaustive" if exhaustive else "shortlist")
    if name in ("dinov3", "radio", "dinov3_cpu", "radio_cpu"):
        # <model> runs on benchmark.yaml's device (auto: CUDA / Apple GPU / CPU);
        # <model>_cpu forces the CPU, to compare against the GPU side by side
        from src.identification.foundation import FoundationIdentifier
        model, _, cpu = name.partition("_")
        return FoundationIdentifier(db, cfg.paths, cfg.benchmark, model_name=model,
                                    device="cpu" if cpu else None)
    raise ValueError(f"Unknown identifier: {name}")


def model_device(model: Any) -> Optional[Any]:
    """The PyTorch device a detector / identifier runs on, or None for CPU-only ones."""
    device = getattr(model, "device", None)
    return None if device is None or str(device).startswith("cpu") else device


def build_timed(build: Callable[[], Any]) -> Tuple[Any, float]:
    """Call build() and return (model, ms it took), waiting for any GPU copy to finish."""
    start = time.perf_counter_ns()
    model = build()
    device = model_device(model)
    if device is not None:
        sync_device(device)
    return model, (time.perf_counter_ns() - start) / 1e6


# ==============================================================================
# Inputs
# ==============================================================================

def _read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image '{path}'")
    return image


@dataclass
class CropSample:
    """A rectified card crop with the card it shows (true_id None: a card the catalog lacks).

    The pixels come from `image`, else `make()` (built on every load, e.g. a sweep level), else
    the file at `path`.
    """

    sample_id: str
    true_id: Optional[int]
    path: Optional[Path] = None
    image: Optional[np.ndarray] = field(default=None, repr=False)
    meta: Dict[str, Any] = field(default_factory=dict)
    make: Optional[Callable[[], np.ndarray]] = field(default=None, repr=False)

    def load(self) -> np.ndarray:
        if self.image is not None:
            return self.image
        if self.make is not None:
            return self.make()
        return _read_image(self.path)


@dataclass
class SceneCard:
    """One labelled card in a scene: its full outline (even where covered) and id."""

    quad: np.ndarray
    true_id: Optional[int]


@dataclass
class Scene:
    """A whole frame with every card in it labelled."""

    sample_id: str
    path: Path
    cards: List[SceneCard]
    meta: Dict[str, Any] = field(default_factory=dict)

    def load(self) -> np.ndarray:
        return _read_image(self.path)


def load_corrupted_cards(db: CardDatabase, directory: Optional[Path] = None,
                         limit: Optional[int] = None) -> List[CropSample]:
    """scripts/03c's crops (paths.yaml identification_testing.corrupted_cards_dir/labels.csv)."""
    cfg = get_config()
    directory = Path(directory) if directory else cfg.path("identification_testing",
                                                           "corrupted_cards_dir")
    labels = directory / "labels.csv"
    if not labels.is_file():
        raise FileNotFoundError(f"No {labels}: run `python scripts/03c_generate_corrupted_cards.py`")
    samples = []
    with labels.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            card_id = int(row["card_id"]) if row["card_id"] else None
            if card_id is not None and db.get_by_id(card_id) is None:
                card_id = None  # catalog was rebuilt without this card: treat it as unknown
            samples.append(CropSample(sample_id=row["file"], true_id=card_id,
                                      path=directory / row["file"],
                                      meta={"corruptions": row.get("corruptions", "")}))
            if limit and len(samples) >= limit:
                break
    return samples


def load_scenes(db: CardDatabase, split: str = "test", dataset_dir: Optional[Path] = None,
                limit: Optional[int] = None) -> List[Scene]:
    """scripts/02b's scenes of one split, from <dataset_dir>/<split>_scenes.jsonl.

    Card ids come from each card's reference scan, matched to the catalog by file name (the
    manifest stores the scan's absolute path at generation time).
    """
    cfg = get_config()
    dataset_dir = Path(dataset_dir) if dataset_dir else cfg.path("detector_training", "dataset_dir")
    manifest = dataset_dir / f"{split}_scenes.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(f"No {manifest}: run `python scripts/02b_generate_detector_scenes.py`")
    id_by_file = {Path(r.image_path).name: r.id for r in db.all_records()}
    images_dir = dataset_dir / split / "images"

    scenes = []
    with manifest.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            matches = list(images_dir.glob(f"{record['scene']}.*"))
            if not matches:
                raise FileNotFoundError(f"Scene image {record['scene']} missing from {images_dir}")
            cards = [SceneCard(quad=np.asarray(c["quad"], np.float32).reshape(4, 2),
                               true_id=id_by_file.get(Path(c["scan"]).name))
                     for c in record["cards"]]
            scenes.append(Scene(sample_id=record["scene"], path=matches[0], cards=cards,
                                meta={"layout": record.get("layout"),
                                      "tilted": record.get("tilted"),
                                      "occluders": len(record.get("occluders", []))}))
            if limit and len(scenes) >= limit:
                break
    return scenes


def sweep(samples: Iterable[CropSample], kind: str, level: float,
          seed: int = 0) -> Iterator[CropSample]:
    """The crops with one corruption at one strength (Corruptor.apply_sweep).

    Each crop's random draws (tilt axis, glare position, occluder shape) are seeded from
    (seed, kind, sample), not the level, so a sweep changes only the strength from level to level.
    The corruption is applied on load, so a long sweep list holds no images in memory, and every
    load of a sample gives the same pixels.
    """
    for sample in samples:
        yield CropSample(sample_id=sample.sample_id, true_id=sample.true_id,
                         make=functools.partial(_swept, sample, kind, level, seed),
                         meta={**sample.meta, "corruption": kind, "level": level})


def _swept(sample: CropSample, kind: str, level: float, seed: int) -> np.ndarray:
    return Corruptor(f"{seed}:{kind}:{sample.sample_id}").apply_sweep(sample.load(), kind, level)


# ==============================================================================
# Results
# ==============================================================================

def _git_commit() -> Optional[str]:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=get_config().root_dir,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


@dataclass
class RunResult:
    """Raw rows of one run, ready for metrics.identification_summary / detection_summary."""

    name: str
    cards: List[Dict[str, Any]]
    frames: List[Dict[str, Any]]
    meta: Dict[str, Any]

    def cards_df(self) -> pd.DataFrame:
        df = pd.DataFrame(self.cards)
        # Nullable ints: an empty id would otherwise turn the column to floats (2071.0)
        for col in ("true_id", "top1_id", "gt_index", "orientation"):
            if col in df:
                df[col] = df[col].astype("Int64")
        return df

    def frames_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.frames)

    def save(self, out_dir: Optional[Path] = None) -> Path:
        """Write <name>.cards.csv, <name>.frames.csv (if any) and <name>.meta.json; returns out_dir."""
        out_dir = Path(out_dir) if out_dir else get_config().path("evaluation", "raw_logs_dir")
        out_dir.mkdir(parents=True, exist_ok=True)
        self.cards_df().to_csv(out_dir / f"{self.name}.cards.csv", index=False)
        if self.frames:
            self.frames_df().to_csv(out_dir / f"{self.name}.frames.csv", index=False)
        (out_dir / f"{self.name}.meta.json").write_text(
            json.dumps(self.meta, indent=2, default=str), encoding="utf-8")
        return out_dir


# ==============================================================================
# Harness
# ==============================================================================

class Harness:
    """Runs pipelines over identical inputs and logs what each one predicted and how fast.

    Args:
        db: the card catalog (ids -> names, for name-level accuracy).
        cfg: project configs; benchmark.yaml supplies warmup_frames, top_k and the device.
        warmup: untimed passes before timing; default benchmark.yaml runtime.warmup_frames.
        progress: called as progress(done, total) after each timed sample (e.g. a tqdm update).
    """

    def __init__(self, db: CardDatabase, cfg: Optional[ProjectConfig] = None,
                 warmup: Optional[int] = None,
                 progress: Optional[Callable[[int, int], None]] = None) -> None:
        self.db = db
        self.cfg = cfg or get_config()
        runtime = self.cfg.benchmark["runtime"]
        self.warmup = int(runtime["warmup_frames"]) if warmup is None else int(warmup)
        self.top_k = max(int(k) for k in runtime["top_k"])
        self.progress = progress

    # ---- helpers ----------------------------------------------------------------

    def _name(self, card_id: Optional[int]) -> Optional[str]:
        record = self.db.get_by_id(card_id) if card_id is not None else None
        return record.simple_name if record else None

    def _identify_row(self, identifier: BaseIdentifier, crop: np.ndarray,
                      true_id: Optional[int], timer: StageTimer) -> Dict[str, Any]:
        """Identify one crop; the prediction and score columns of its row."""
        error = None
        with timer.stage("identify") as t:
            try:
                result = identifier.identify(crop, top_k=self.top_k)
            except Exception as exc:  # one bad crop must not end a long run
                result, error = IdentificationResult(), f"{type(exc).__name__}: {exc}"
        predicted = [int(p) for p in result.predicted_ids]
        true_name = self._name(true_id)
        shortlist = result.metadata.get("shortlist")  # sift / orb in shortlist mode only
        return {
            "true_id": true_id,
            "true_name": true_name,
            "pred_ids": " ".join(map(str, predicted)),
            "scores": " ".join(f"{float(s):.4f}" for s in result.scores),
            "top1_id": predicted[0] if predicted else None,
            "top1_name": self._name(predicted[0]) if predicted else None,
            "top1_score": result.top1_score,
            "confident": bool(result.metadata.get("confident", False)),
            "rank": rank_of(predicted, true_id),
            "name_rank": name_rank([self._name(p) for p in predicted], true_name),
            "shortlist_rank": rank_of(shortlist, true_id) if shortlist is not None else None,
            "identify_ms": t.ms,
            "error": error,
        }

    def _meta(self, name: str, kind: str, devices: Sequence[Any], timer: StageTimer,
              **extra: Any) -> Dict[str, Any]:
        device = next((d for d in devices if d is not None), None)
        hardware_device = device or get_device(str(self.cfg.benchmark["runtime"]["device"]))
        return {
            "name": name,
            "kind": kind,
            "created": _dt.datetime.now().isoformat(timespec="seconds"),
            "git_commit": _git_commit(),
            "warmup": self.warmup,
            "top_k": self.top_k,
            "devices": [str(d) for d in devices if d is not None] or ["cpu"],
            "peak_gpu_memory_mb": peak_memory_mb(device),
            "hardware": get_hardware_info(hardware_device),
            "latency": timer.summary(),
            "benchmark_config": self.cfg.benchmark,
            **extra,
        }

    def _tick(self, done: int, total: int) -> None:
        if self.progress:
            self.progress(done, total)

    # ---- identifier only --------------------------------------------------------

    def run_identifier(self, identifier_name: str, identifier: BaseIdentifier,
                       samples: Sequence[CropSample], source: str = "corrupted_cards",
                       run_name: Optional[str] = None,
                       startup: Optional[Dict[str, float]] = None) -> RunResult:
        """Identify every crop; one row per crop.

        startup: known startup times (load_ms; first_call_ms if the model already ran). A
        missing first_call_ms is measured here: the first warm-up call, before any other.
        """
        samples = list(samples)
        device = model_device(identifier)
        name = run_name or f"{source}__{identifier_name}"
        startup = dict(startup or {})

        # Warm-up, cycling the samples if there are fewer than `warmup`. Only the first call
        # is timed, as the cold-start latency.
        idle = StageTimer(enabled=False)
        for i in range(self.warmup if samples else 0):
            crop = samples[i % len(samples)].load()
            if i == 0 and "first_call_ms" not in startup:
                cold = StageTimer(devices=[device])
                self._identify_row(identifier, crop, None, cold)
                startup["first_call_ms"] = cold.last("identify")
            else:
                self._identify_row(identifier, crop, None, idle)

        reset_peak_memory(device)
        timer = StageTimer(devices=[device])
        rows = []
        for i, sample in enumerate(samples):
            row = {"pipeline": identifier_name, "detector": None, "identifier": identifier_name,
                   "source": source, "sample": sample.sample_id,
                   "corruption": sample.meta.get("corruption"), "level": sample.meta.get("level")}
            row.update(self._identify_row(identifier, sample.load(), sample.true_id, timer))
            rows.append(row)
            self._tick(i + 1, len(samples))
        if "first_call_ms" not in startup and rows:  # no warm-up: the first timed call was cold
            startup["first_call_ms"] = rows[0]["identify_ms"]
        meta = self._meta(name, "identifier", [device], timer, identifier=identifier_name,
                          detector=None, source=source, samples=len(samples), startup=startup)
        return RunResult(name=name, cards=rows, frames=[], meta=meta)

    # ---- detector + identifier --------------------------------------------------

    def run_pipeline(self, detector_name: str, detector: BaseDetector,
                     identifier_name: Optional[str], identifier: Optional[BaseIdentifier],
                     scenes: Sequence[Scene], source: str = "scenes_test",
                     min_iou: float = MATCH_IOU, run_name: Optional[str] = None,
                     startup: Optional[Dict[str, float]] = None) -> RunResult:
        """Detect every card in every scene, then identify each crop matched to a labelled card.

        With identifier None, only the detector is scored (frames rows plus matched / IoU per
        labelled card). Card rows: one per labelled card (found or missed) and one per detection
        that matched none (true_id empty).

        startup: known startup times (detector_load_ms, identifier_load_ms and, for a model that
        already ran, its *_first_call_ms). Missing first-call times are measured on the first
        warm-up frame.
        """
        scenes = list(scenes)
        devices = [model_device(detector), model_device(identifier) if identifier else None]
        pipeline = f"{detector_name}+{identifier_name}" if identifier_name else detector_name
        name = run_name or f"{source}__{pipeline}"
        startup = dict(startup or {})

        # Warm-up; the first detect and identify calls are timed as the cold-start latency
        idle = StageTimer(enabled=False)
        for i in range(self.warmup if scenes else 0):
            frame = scenes[i % len(scenes)].load()
            if "detector_first_call_ms" not in startup:
                cold = StageTimer(devices=devices[:1])
                with cold.stage("detect"):
                    cards = detector.detect_and_rectify(frame)
                startup["detector_first_call_ms"] = cold.last("detect")
            else:
                cards = detector.detect_and_rectify(frame)
            if identifier is not None:
                for card in cards[:3]:
                    if "identifier_first_call_ms" not in startup:
                        cold = StageTimer(devices=devices[1:])
                        self._identify_row(identifier, card.rectified_crop, None, cold)
                        startup["identifier_first_call_ms"] = cold.last("identify")
                    else:
                        self._identify_row(identifier, card.rectified_crop, None, idle)

        for d in devices:
            reset_peak_memory(d)
        timer = StageTimer(devices=devices)
        card_rows, frame_rows = [], []
        for n, scene in enumerate(scenes):
            frame = scene.load()
            with timer.stage("detect") as det_t:
                detections: List[DetectedCard] = detector.detect_and_rectify(frame)
            pairs = match_detections([d.quad_points for d in detections],
                                     [c.quad for c in scene.cards], min_iou)
            gt_of = {p: (g, iou) for p, g, iou in pairs}

            base = {"pipeline": pipeline, "detector": detector_name, "identifier": identifier_name,
                    "source": source, "sample": scene.sample_id, "corruption": None, "level": None}
            identify_total = 0.0
            found = {}
            for p, det in enumerate(detections):
                g, iou = gt_of.get(p, (None, float("nan")))
                true_id = scene.cards[g].true_id if g is not None else None
                row = {**base, "gt_index": g, "matched": g is not None, "iou": iou,
                       "det_confidence": det.confidence,
                       "visible_fraction": (float((det.visible_mask > 0).mean())
                                            if det.visible_mask is not None else 1.0),
                       # the labelled card's height in the frame, and how the crop is turned
                       # against the printed card (0 upright, 2 upside down; 02b's quads are
                       # stored as printed)
                       "card_height_px": (card_height_px(scene.cards[g].quad)
                                          if g is not None else None),
                       "orientation": (crop_rotation(det.quad_points, scene.cards[g].quad)
                                       if g is not None else None)}
                if identifier is not None:
                    row.update(self._identify_row(identifier, det.rectified_crop, true_id, timer))
                    identify_total += row["identify_ms"]
                else:
                    row.update({"true_id": true_id, "true_name": self._name(true_id)})
                if g is not None:
                    found[g] = row
                else:
                    card_rows.append(row)
            # Labelled cards in order; a missed one is a miss end to end (rank -1)
            for g, card in enumerate(scene.cards):
                if g in found:
                    card_rows.append(found[g])
                    continue
                card_rows.append({**base, "gt_index": g, "matched": False, "iou": float("nan"),
                                  "det_confidence": None, "visible_fraction": None,
                                  "card_height_px": card_height_px(card.quad), "orientation": None,
                                  "true_id": card.true_id, "true_name": self._name(card.true_id),
                                  "pred_ids": "", "scores": "", "top1_id": None,
                                  "top1_name": None, "top1_score": None, "confident": False,
                                  "rank": -1, "name_rank": -1, "identify_ms": None,
                                  "error": "not detected"})
            frame_rows.append({**base, "n_gt": len(scene.cards), "n_det": len(detections),
                               "n_matched": len(pairs), "detect_ms": det_t.ms,
                               "identify_ms": identify_total,
                               "total_ms": det_t.ms + identify_total, **scene.meta})
            self._tick(n + 1, len(scenes))

        # No warm-up (or no card found in it): the first timed calls were the cold ones
        if "detector_first_call_ms" not in startup and frame_rows:
            startup["detector_first_call_ms"] = frame_rows[0]["detect_ms"]
        if identifier is not None and "identifier_first_call_ms" not in startup:
            timed = [r["identify_ms"] for r in card_rows if r.get("identify_ms") is not None]
            if timed:
                startup["identifier_first_call_ms"] = timed[0]
        meta = self._meta(name, "pipeline", devices, timer, identifier=identifier_name,
                          detector=detector_name, source=source, samples=len(scenes),
                          match_iou=min_iou, startup=startup)
        return RunResult(name=name, cards=card_rows, frames=frame_rows, meta=meta)

    # ---- many models, one at a time ------------------------------------------

    def run_identifiers(self, names: Sequence[str],
                        samples: Union[Sequence[CropSample], Mapping[str, Sequence[CropSample]]],
                        source: str = "corrupted_cards",
                        on_result: Optional[Callable[[RunResult], None]] = None,
                        skip: Optional[Callable[[str, str], bool]] = None) -> List[RunResult]:
        """Build, run and free each identifier in turn, so only one model holds GPU memory.

        samples: one list of crops (named `source`), or {source: crops} to run each identifier
            over several sources (e.g. every sweep level) while it is loaded once.
        on_result: called with each RunResult as soon as it finishes (e.g. to save it).
        skip: skip(identifier, source) True leaves that run out (e.g. it is already saved). An
            identifier with every run skipped is never built.
        """
        sources = dict(samples) if isinstance(samples, Mapping) else {source: samples}
        results = []
        for name in names:
            todo = [src for src in sources if not (skip and skip(name, src))]
            if not todo:
                continue
            identifier, load_ms = build_timed(functools.partial(build_identifier, name, self.db, self.cfg))
            device = model_device(identifier)
            startup: Dict[str, float] = {"load_ms": load_ms}
            try:
                for src in todo:
                    result = self.run_identifier(name, identifier, sources[src], src,
                                                 startup=startup)
                    startup = dict(result.meta["startup"])  # later runs reuse the cold call
                    results.append(result)
                    if on_result:
                        on_result(result)
            finally:
                del identifier
                clear_memory(device)
        return results

    def run_pipelines(self, detector_names: Sequence[str],
                      identifier_names: Sequence[Optional[str]], scenes: Sequence[Scene],
                      source: str = "scenes_test",
                      on_result: Optional[Callable[[RunResult], None]] = None,
                      skip: Optional[Callable[[str, Optional[str]], bool]] = None
                      ) -> List[RunResult]:
        """Every detector with every identifier (None in identifier_names: detector alone).

        on_result: called with each RunResult as soon as it finishes.
        skip: skip(detector, identifier) True leaves that pair out; a detector with every pair
            skipped is never built.
        """
        results = []
        for det_name in detector_names:
            todo = [i for i in identifier_names if not (skip and skip(det_name, i))]
            if not todo:
                continue
            detector, det_load_ms = build_timed(functools.partial(build_detector, det_name, self.cfg))
            det_startup: Dict[str, float] = {"detector_load_ms": det_load_ms}
            for id_name in todo:
                identifier, id_load_ms = (build_timed(
                    functools.partial(build_identifier, id_name, self.db, self.cfg))
                    if id_name else (None, None))
                device = model_device(identifier) if identifier else None
                startup = dict(det_startup)
                if id_name:
                    startup["identifier_load_ms"] = id_load_ms
                try:
                    result = self.run_pipeline(det_name, detector, id_name, identifier,
                                               scenes, source, startup=startup)
                    # The detector is cold only on its first run
                    det_startup = {k: v for k, v in result.meta["startup"].items()
                                   if k.startswith("detector_")}
                    results.append(result)
                    if on_result:
                        on_result(result)
                finally:
                    del identifier
                    clear_memory(device)
            det_device = model_device(detector)
            del detector
            clear_memory(det_device)
        return results
```

### `src/evaluation/metrics.py`

```python
"""Scoring for the benchmark: Top-k accuracy, confidence calibration, confidence thresholds,
accuracy per corruption, detector matching, bootstrap error bars, latency and GPU memory.

The harness (src/evaluation/harness.py) logs raw rows; everything here turns them into numbers.
Accuracy is counted two ways, since reprints share a name (and often the art):

  * by id:   the exact printing (`rank`, the position of the true id in predicted_ids)
  * by name: any printing with the true simple_name (`name_rank`)

A rank of -1 means "not in the predictions" (or, end to end, the detector never found the card).
"""
from __future__ import annotations

if __name__ == "__main__":  # library module: import it, don't run it
    raise SystemExit("src/evaluation/metrics.py is a library module and can't be run on its own. "
                     "Import it (from src.evaluation.metrics import ...) or run a script in scripts/.")

import functools
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from src.utils.timer import latency_stats

MATCH_IOU = 0.5  # polygon IoU for a detection to count as finding a labelled card
BOOTSTRAP_SAMPLES = 1000  # resamples behind every *_lo / *_hi error bar
CI_LEVEL = 0.95           # error bars cover the middle 95% of resampled results


# ==============================================================================
# Error bars
# ==============================================================================

def bootstrap_ci(stat: Callable[[np.ndarray], object], n: int,
                 clusters: Optional[Sequence] = None, n_boot: int = BOOTSTRAP_SAMPLES,
                 level: float = CI_LEVEL, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Percentile bootstrap: (lo, hi) of stat over n_boot resamples of the n rows.

    stat gets an array of row indices (with repeats) and returns a number or a 1-D array.
    clusters: one label per row; whole clusters are resampled together, for rows that aren't
    independent (e.g. every card of one scene). The seed is fixed, so tables are reproducible.
    """
    if n == 0:
        return np.array(np.nan), np.array(np.nan)
    rng = np.random.default_rng(seed)
    if clusters is None:
        draws = (rng.integers(0, n, n) for _ in range(n_boot))
    else:
        labels = pd.Series(np.asarray(clusters))
        groups = [np.asarray(ix) for ix in labels.groupby(labels, sort=False).indices.values()]
        k = len(groups)
        draws = (np.concatenate([groups[g] for g in rng.integers(0, k, k)]) for _ in range(n_boot))
    values = np.array([np.asarray(stat(ix), dtype=np.float64) for ix in draws])
    tail = (1 - level) / 2 * 100
    with np.errstate(invalid="ignore"):
        lo, hi = np.nanpercentile(values, [tail, 100 - tail], axis=0)
    return lo, hi


def mean_ci(values: np.ndarray, clusters: Optional[Sequence] = None) -> Tuple[float, float]:
    """Error bar of the mean of `values` (e.g. 0/1 correct flags)."""
    values = np.asarray(values, dtype=np.float64)
    lo, hi = bootstrap_ci(lambda ix: values[ix].mean(), len(values), clusters)
    return float(lo), float(hi)


def ratio_ci(num: np.ndarray, den: np.ndarray) -> Tuple[float, float]:
    """Error bar of sum(num) / sum(den) over rows (e.g. matched / labelled cards per frame)."""
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)

    def stat(ix: np.ndarray) -> float:
        d = den[ix].sum()
        return num[ix].sum() / d if d else np.nan

    lo, hi = bootstrap_ci(stat, len(num))
    return float(lo), float(hi)


# ==============================================================================
# Identification
# ==============================================================================

def rank_of(predicted_ids: Sequence[int], true_id: Optional[int]) -> int:
    """Position of true_id in predicted_ids (0 = Top-1), or -1 if it isn't there."""
    if true_id is None:
        return -1
    for i, pid in enumerate(predicted_ids):
        if int(pid) == int(true_id):
            return i
    return -1


def name_rank(predicted_names: Sequence[Optional[str]], true_name: Optional[str]) -> int:
    """Position of the first prediction with the true card's simple_name, or -1."""
    if not true_name:
        return -1
    for i, name in enumerate(predicted_names):
        if name == true_name:
            return i
    return -1


def _rank_column(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(df[column], errors="coerce").fillna(-1).astype(int)


def topk_accuracy(ranks: pd.Series, k: int) -> float:
    """Share of rows whose rank is within the first k (rank -1 counts as a miss)."""
    if len(ranks) == 0:
        return float("nan")
    return float(((ranks >= 0) & (ranks < k)).mean())


def confidence_stats(confident: pd.Series, correct: pd.Series) -> Dict[str, float]:
    """How well an identifier's own `confident` flag predicts a correct Top-1.

    coverage:  share of rows flagged confident
    precision: share of confident rows whose Top-1 is right (what a user can trust)
    recall:    share of right Top-1s that were flagged confident (what the flag throws away)
    """
    confident = confident.fillna(False).astype(bool)
    correct = correct.fillna(False).astype(bool)
    n_conf, n_correct = int(confident.sum()), int(correct.sum())
    both = int((confident & correct).sum())
    return {
        "coverage": n_conf / len(confident) if len(confident) else float("nan"),
        "conf_precision": both / n_conf if n_conf else float("nan"),
        "conf_recall": both / n_correct if n_correct else float("nan"),
    }


def identification_summary(cards: pd.DataFrame, group_by: Sequence[str] = ("pipeline",),
                           top_k: Sequence[int] = (1, 5),
                           latency_column: str = "identify_ms",
                           ci: bool = False, cluster: Optional[str] = None) -> pd.DataFrame:
    """One row per group: Top-k accuracy by id and by name, confidence calibration and latency.

    Rows without a true card (detections that matched no labelled card) are left out of
    accuracy; they are negatives and only feed `fp_confident`, the share of them an identifier
    wrongly calls confident. With a `shortlist_rank` column (sift / orb in shortlist mode),
    `shortlist_recall` is the share of labelled rows whose true card made the shortlist.

    ci adds bootstrap error bars: top1_lo / top1_hi, top5_lo / top5_hi (with 5 in top_k) and
    name_top1_lo / name_top1_hi. cluster
    names a column whose rows are resampled together (e.g. "sample" = the scene, for pipelines).
    """
    rows = []
    for key, group in cards.groupby(list(group_by), dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        labelled = group[group["true_id"].notna()]
        negatives = group[group["true_id"].isna()]
        ranks = _rank_column(labelled, "rank")
        names = _rank_column(labelled, "name_rank")
        row: Dict[str, object] = dict(zip(group_by, key))
        row["n"] = len(labelled)
        for k in top_k:
            row[f"top{k}"] = topk_accuracy(ranks, k)
        for k in top_k:
            row[f"name_top{k}"] = topk_accuracy(names, k)
        row.update(confidence_stats(labelled["confident"], ranks == 0))
        if ci:
            groups = labelled[cluster].to_numpy() if cluster else None
            row["top1_lo"], row["top1_hi"] = mean_ci((ranks == 0).to_numpy(), groups)
            if 5 in top_k:
                row["top5_lo"], row["top5_hi"] = mean_ci(((ranks >= 0) & (ranks < 5)).to_numpy(), groups)
            row["name_top1_lo"], row["name_top1_hi"] = mean_ci((names == 0).to_numpy(), groups)
        if "shortlist_rank" in labelled and labelled["shortlist_rank"].notna().any():
            shortlisted = pd.to_numeric(labelled["shortlist_rank"], errors="coerce").fillna(-1) >= 0
            row["shortlist_recall"] = float(shortlisted.mean())
            # Wrong Top-1s, split by where the true card was lost
            row["miss_not_shortlisted"] = float(((ranks != 0) & ~shortlisted).mean())
            row["miss_after_shortlist"] = float(((ranks != 0) & shortlisted).mean())
        row["n_negatives"] = len(negatives)
        row["fp_confident"] = (float(negatives["confident"].fillna(False).astype(bool).mean())
                               if len(negatives) else float("nan"))
        if latency_column in group:
            stats = latency_stats(group[latency_column].dropna())
            row.update({"median_ms": stats["median_ms"], "p95_ms": stats["p95_ms"],
                        "fps": stats["fps"]})
        rows.append(row)
    return pd.DataFrame(rows)


# ==============================================================================
# Per corruption (03c crops each carry a random mix of corruptions)
# ==============================================================================

NO_CORRUPTION = "(none)"  # corruption-table row for crops that drew no corruption at all


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def logistic_fit(X: np.ndarray, y: np.ndarray, ridge: float = 1e-3,
                 max_iter: int = 100, tol: float = 1e-8) -> np.ndarray:
    """Logistic regression coefficients by Newton's method (column 0 of X is the intercept).

    A small L2 penalty on the non-intercept coefficients keeps the fit finite when a flag
    perfectly separates right from wrong (e.g. a rare corruption whose few crops all pass).
    """
    X, y = np.asarray(X, np.float64), np.asarray(y, np.float64)
    beta = np.zeros(X.shape[1])
    penalty = np.full(X.shape[1], ridge)
    penalty[0] = 0.0
    for _ in range(max_iter):
        p = _sigmoid(X @ beta)
        grad = X.T @ (y - p) - penalty * beta
        hess = (X * (p * (1 - p))[:, None]).T @ X + np.diag(penalty)
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    return beta


def _adjusted_effects(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Average change in P(right) when each flag (X columns 1..) is switched on vs. off."""
    out = np.empty(X.shape[1] - 1)
    for j in range(1, X.shape[1]):
        on, off = X.copy(), X.copy()
        on[:, j], off[:, j] = 1.0, 0.0
        out[j - 1] = (_sigmoid(on @ beta) - _sigmoid(off @ beta)).mean()
    return out


def _refit_effects(X: np.ndarray, y: np.ndarray, ix: np.ndarray) -> np.ndarray:
    """_adjusted_effects refitted on resampled rows ix (one bootstrap draw)."""
    return _adjusted_effects(X[ix], logistic_fit(X[ix], y[ix]))


def corruption_summary(cards: pd.DataFrame, group_by: Sequence[str] = ("identifier",),
                       corruption_column: str = "corruptions") -> pd.DataFrame:
    """Top-1 (by id) per corruption, raw and adjusted for the other corruptions on the crop.

    `cards` holds labelled identifier rows plus `corruption_column`: each crop's corruptions
    joined with "+" (03c's labels.csv), empty for a clean crop. Per group and corruption:

      * n_with / top1_with, n_without / top1_without: crops that have / lack the corruption.
        raw_diff = top1_with - top1_without; confounded, since crops carry several at once.
      * adjusted_effect: one logistic regression of Top-1 on every corruption flag, so each
        corruption is held apart from the others. The average change in Top-1 probability
        across all crops when that flag is switched on vs. off (e.g. -0.12 = 12 points worse).
      * odds_ratio: exp(coefficient); below 1 means the corruption hurts.

    A NO_CORRUPTION row gives Top-1 on clean crops (n_with = how many drew nothing).
    """
    labelled = cards[cards["true_id"].notna()]
    rows: List[Dict[str, object]] = []
    for key, group in labelled.groupby(list(group_by), dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        sets = [frozenset(c for c in str(v).split("+") if c) if isinstance(v, str) else frozenset()
                for v in group[corruption_column]]
        kinds = sorted(set().union(*sets)) if sets else []
        correct = (_rank_column(group, "rank") == 0).to_numpy()
        names = (_rank_column(group, "name_rank") == 0).to_numpy()
        flags = np.array([[k in s for k in kinds] for s in sets], dtype=np.float64).reshape(len(sets), len(kinds))
        X = np.column_stack([np.ones(len(sets)), flags])
        beta = logistic_fit(X, correct) if len(sets) else np.zeros(1)

        effect_lo, effect_hi = (bootstrap_ci(functools.partial(_refit_effects, X, correct), len(sets))
                                if kinds and len(sets)
                                else (np.full(len(kinds), np.nan), np.full(len(kinds), np.nan)))

        base = dict(zip(group_by, key))
        clean = np.array([not s for s in sets], dtype=bool)
        rows.append({**base, "corruption": NO_CORRUPTION, "n_with": int(clean.sum()),
                     "top1_with": float(correct[clean].mean()) if clean.any() else float("nan"),
                     "name_top1_with": float(names[clean].mean()) if clean.any() else float("nan")})
        for j, kind in enumerate(kinds):
            has = flags[:, j].astype(bool)
            on, off = X.copy(), X.copy()
            on[:, j + 1], off[:, j + 1] = 1.0, 0.0
            top1_with = float(correct[has].mean()) if has.any() else float("nan")
            top1_without = float(correct[~has].mean()) if (~has).any() else float("nan")
            rows.append({**base, "corruption": kind,
                         "n_with": int(has.sum()), "n_without": int((~has).sum()),
                         "top1_with": top1_with, "top1_without": top1_without,
                         "raw_diff": top1_with - top1_without,
                         "adjusted_effect": float((_sigmoid(on @ beta) - _sigmoid(off @ beta)).mean()),
                         "adjusted_effect_lo": float(effect_lo[j]),
                         "adjusted_effect_hi": float(effect_hi[j]),
                         "odds_ratio": float(np.exp(beta[j + 1])),
                         "name_top1_with": float(names[has].mean()) if has.any() else float("nan"),
                         "name_top1_without": float(names[~has].mean()) if (~has).any() else float("nan")})
    cols = list(group_by) + ["corruption", "n_with", "n_without", "top1_with", "top1_without",
                             "raw_diff", "adjusted_effect", "adjusted_effect_lo",
                             "adjusted_effect_hi", "odds_ratio", "name_top1_with",
                             "name_top1_without"]
    return pd.DataFrame(rows, columns=cols).astype({"n_with": "Int64", "n_without": "Int64"})


# ==============================================================================
# Detection
# ==============================================================================

def polygon_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two convex quads (4x2, any corner order that traces the outline)."""
    a, b = np.asarray(a, np.float32).reshape(-1, 2), np.asarray(b, np.float32).reshape(-1, 2)
    inter, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return float(inter / union) if union > 0 else 0.0


def match_detections(preds: Sequence[np.ndarray], gts: Sequence[np.ndarray],
                     min_iou: float = MATCH_IOU) -> List[Tuple[int, int, float]]:
    """Greedy one-to-one matching, highest IoU first: (pred index, gt index, IoU) per pair."""
    if len(preds) == 0 or len(gts) == 0:
        return []
    ious = np.array([[polygon_iou(p, g) for g in gts] for p in preds])
    used_p, used_g, pairs = set(), set(), []
    for flat in np.argsort(-ious, axis=None):
        i, j = (int(v) for v in np.unravel_index(flat, ious.shape))
        if ious[i, j] < min_iou:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            pairs.append((i, j, float(ious[i, j])))
    return pairs


def card_height_px(quad: np.ndarray) -> float:
    """A labelled card's height in the frame (px): the mean of its two long edges.

    quad is the card's outline; the long edges are taken whatever the corner order, so a card
    lying sideways still reports its printed height."""
    q = np.asarray(quad, np.float32).reshape(4, 2)
    edges = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)  # 0-1, 1-2, 2-3, 3-0
    pair_a, pair_b = (edges[0] + edges[2]) / 2, (edges[1] + edges[3]) / 2
    return float(max(pair_a, pair_b))


def crop_rotation(crop_quad: np.ndarray, printed_quad: np.ndarray) -> int:
    """How a detector's crop is turned relative to the printed card, in clockwise quarter turns.

    crop_quad: the frame corners that map to the crop's [TL, TR, BR, BL] (DetectedCard.quad_points).
    printed_quad: the labelled card's corners as printed, [TL, TR, BR, BL] (02b's scene manifest).
    0 = upright; 2 = upside down; 1 / 3 = a quarter turn. The crop's top-left corner is matched
    to the nearest printed corner.
    """
    crop_tl = np.asarray(crop_quad, np.float32).reshape(4, 2)[0]
    printed = np.asarray(printed_quad, np.float32).reshape(4, 2)
    return int(np.argmin(np.linalg.norm(printed - crop_tl, axis=1)))


def _band_label(lo: Optional[float], hi: Optional[float]) -> str:
    if lo is None:
        return f"lt{hi:g}"
    return f"ge{lo:g}" if hi is None else f"{lo:g}_{hi:g}"


def height_bands(edges: Sequence[float]) -> List[Tuple[str, Optional[float], Optional[float]]]:
    """(label, lo, hi) per card-height band from sorted edges: [150, 190, 300] gives
    lt150, 150_190, 190_300, ge300 (lo inclusive, hi exclusive)."""
    bounds = [None, *sorted(float(e) for e in edges), None]
    return [(_band_label(lo, hi), lo, hi) for lo, hi in zip(bounds[:-1], bounds[1:])]


def size_orientation_summary(cards: pd.DataFrame, edges: Sequence[float]) -> Dict[str, float]:
    """Pipeline accuracy split by card height in the frame and by crop orientation.

    cards: one pipeline's card rows, with card_height_px (every labelled card) and orientation
    (cards the detector found). Per height band: cards_<band> (labelled cards in it),
    found_<band> (of those, found and identified), e2e_top1_<band> (found and named right, over
    the band's labelled cards) and found_top1_<band> (named right, over the found ones).
    Orientation, over found cards: upright_share, and Top-1 on upright and on turned crops.
    """
    out: Dict[str, float] = {}
    labelled = cards[cards["true_id"].notna()]
    if "card_height_px" not in labelled or labelled["card_height_px"].isna().all():
        return out
    height = pd.to_numeric(labelled["card_height_px"], errors="coerce")
    right = _rank_column(labelled, "rank") == 0
    found = labelled["matched"].fillna(False).astype(bool)
    for label, lo, hi in height_bands(edges):
        band = height.notna()
        if lo is not None:
            band &= height >= lo
        if hi is not None:
            band &= height < hi
        n, n_found = int(band.sum()), int((band & found).sum())
        out[f"cards_{label}"] = n
        out[f"found_{label}"] = n_found
        out[f"e2e_top1_{label}"] = float((band & right).sum() / n) if n else float("nan")
        out[f"found_top1_{label}"] = float((band & found & right).sum() / n_found) if n_found else float("nan")
    if "orientation" in labelled and labelled["orientation"].notna().any():
        turns = pd.to_numeric(labelled["orientation"], errors="coerce")
        known = found & turns.notna()
        upright, turned = known & (turns == 0), known & (turns != 0)
        out["found_upright"] = int(upright.sum())
        out["found_turned"] = int(turned.sum())
        out["upright_share"] = float(upright.sum() / known.sum()) if known.any() else float("nan")
        out["found_top1_upright"] = float((upright & right).sum() / upright.sum()) if upright.any() else float("nan")
        out["found_top1_turned"] = float((turned & right).sum() / turned.sum()) if turned.any() else float("nan")
    return out


def detection_summary(frames: pd.DataFrame, cards: pd.DataFrame,
                      group_by: Sequence[str] = ("detector",), ci: bool = False) -> pd.DataFrame:
    """One row per group: precision, recall, mean IoU of found cards, false detections on
    card-free scenes, and detector latency per frame. ci adds bootstrap error bars on precision
    and recall, resampling whole frames."""
    rows = []
    for key, group in frames.groupby(list(group_by), dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        n_gt, n_det, tp = (int(group[c].sum()) for c in ("n_gt", "n_det", "n_matched"))
        mask = np.ones(len(cards), dtype=bool)
        for col, val in zip(group_by, key):
            mask &= (cards[col] == val).to_numpy() if not pd.isna(val) else cards[col].isna().to_numpy()
        ious = cards.loc[mask & cards["matched"].fillna(False).astype(bool).to_numpy(), "iou"]
        empty = group[group["n_gt"] == 0]
        stats = latency_stats(group["detect_ms"].dropna())
        row: Dict[str, object] = dict(zip(group_by, key))
        row.update({
            "frames": len(group),
            "n_gt": n_gt,
            "n_det": n_det,
            "precision": tp / n_det if n_det else float("nan"),
            "recall": tp / n_gt if n_gt else float("nan"),
            "mean_iou": float(ious.mean()) if len(ious) else float("nan"),
            "empty_frames": len(empty),
            "empty_with_detections": float((empty["n_det"] > 0).mean()) if len(empty) else float("nan"),
            "median_ms": stats["median_ms"],
            "p95_ms": stats["p95_ms"],
            "fps": stats["fps"],
        })
        if ci:
            row["precision_lo"], row["precision_hi"] = ratio_ci(group["n_matched"], group["n_det"])
            row["recall_lo"], row["recall_hi"] = ratio_ci(group["n_matched"], group["n_gt"])
        rows.append(row)
    return pd.DataFrame(rows)


# ==============================================================================
# GPU memory
# ==============================================================================

def reset_peak_memory(device=None) -> None:
    """Start a new peak-memory window on a CUDA device (no-op elsewhere)."""
    import torch

    if device is not None and str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_mb(device=None) -> Optional[float]:
    """Peak memory PyTorch allocated on the device since reset_peak_memory, in MB.

    CUDA reports a true peak. MPS has no peak counter, so this is the memory the Metal driver
    holds right now (a lower bound on the peak). None on the CPU.
    """
    import torch

    if device is None:
        return None
    kind = str(device)
    if kind.startswith("cuda") and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated(device) / 2**20
    if kind.startswith("mps") and hasattr(torch, "mps") and torch.backends.mps.is_available():
        return torch.mps.driver_allocated_memory() / 2**20
    return None
```

### `src/identification/__init__.py`

```python

```

### `src/identification/base.py`

```python
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class IdentificationResult:
    """Standardized output returned by every Stage 2 identification strategy.

    Attributes:
        predicted_ids: Ranked list of SQLite primary keys (`cards.id`), length <= top_k.
        scores: Corresponding similarity/confidence scores aligned with `predicted_ids`.
        metadata: Optional strategy-specific diagnostics (e.g., raw OCR strings,
            Hamming distances, RANSAC inlier counts, or cosine similarities).
    """

    predicted_ids: List[int] = field(default_factory=list)
    scores: List[float] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def top1_id(self) -> Optional[int]:
        """Return the highest-ranked database ID, or None if no candidate matched."""
        return self.predicted_ids[0] if self.predicted_ids else None

    @property
    def top1_score(self) -> Optional[float]:
        """Return the confidence/similarity score of the Top-1 prediction."""
        return self.scores[0] if self.scores else None


class BaseIdentifier(ABC):
    """Abstract base class for Stage 2 card identification engines."""

    @abstractmethod
    def identify(
        self, rectified_crop: np.ndarray, top_k: int = 5
    ) -> IdentificationResult:
        """Identify an upright, perspective-rectified BGR card crop.

        Args:
            rectified_crop: Upright BGR image standardized to target dimensions
                (e.g., 360x503 from configs/camera.yaml).
            top_k: Maximum number of ranked candidate IDs to return.

        Returns:
            IdentificationResult with ranked database primary keys and scores.
        """
        raise NotImplementedError
```

### `src/identification/features.py`

```python
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import faiss
import numpy as np

from src.identification.base import BaseIdentifier, IdentificationResult
from src.utils.config import get_config
from src.utils.db import CardDatabase

ALGORITHMS = ("sift", "orb")
# shortlist:  FAISS vote shortlist, then RANSAC on the top cards (needs .pkl + .faiss + .ids.npy)
# exhaustive: ratio test + RANSAC against every card, the original approach (needs only the .pkl)
SEARCH_MODES = ("shortlist", "exhaustive")


def create_detector(algorithm: str, max_keypoints: int) -> cv2.Feature2D:
    """The keypoint detector for `algorithm`. scripts/02a_build_indices.py builds the reference
    index with this same function, so queries and references always use identical settings."""
    if algorithm == "sift":
        return cv2.SIFT_create(nfeatures=max_keypoints)
    if algorithm == "orb":
        return cv2.ORB_create(nfeatures=max_keypoints)
    raise ValueError(f"Unsupported feature algorithm: {algorithm!r} (expected one of {ALGORITHMS})")


# Training sample for the IVF clustering; a fixed seed makes every build identical.
INDEX_TRAIN_SAMPLES = 160_000  # FAISS wants >= 39 samples per IVF cluster (39 x 4096)


def build_global_index(algorithm: str, descriptors: List[np.ndarray], nlist: int) -> Any:
    """IVF index over every reference descriptor, rows in the order given.

    Both are approximate (only the clusters nearest a query are searched), which is fine for
    a shortlist that RANSAC verifies afterwards; measured on ORB it found the same shortlist
    as exact search, 100x faster.
      sift: float vectors stored as 8-bit (SIFT values are 0-255, so ~lossless): 215 MB, not 860.
      orb:  binary vectors compared by Hamming distance.
    """
    stacked = np.vstack(descriptors)
    if algorithm == "sift":
        stacked = stacked.astype(np.float32)
        dim = stacked.shape[1]
        index = faiss.IndexIVFScalarQuantizer(faiss.IndexFlatL2(dim), dim, nlist,
                                              faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_L2)
    elif algorithm == "orb":
        stacked = stacked.astype(np.uint8)
        bits = stacked.shape[1] * 8
        index = faiss.IndexBinaryIVF(faiss.IndexBinaryFlat(bits), bits, nlist)
    else:
        raise ValueError(f"Unsupported feature algorithm: {algorithm!r} (expected one of {ALGORITHMS})")
    sample = np.random.default_rng(0).choice(len(stacked), min(INDEX_TRAIN_SAMPLES, len(stacked)),
                                             replace=False)
    index.train(stacked[sample])
    index.add(stacked)
    return index


def write_global_index(index: Any, algorithm: str, path: Path) -> None:
    (faiss.write_index if algorithm == "sift" else faiss.write_index_binary)(index, str(path))


def read_global_index(algorithm: str, path: Path) -> Any:
    return (faiss.read_index if algorithm == "sift" else faiss.read_index_binary)(str(path))


class FeatureIdentifier(BaseIdentifier):
    """Local keypoint identifier (SIFT or ORB) with RANSAC geometric verification.

    Workflow:
      1. Resizes the rectified crop to camera.yaml's size (as the index was built) and detects
         up to max_keypoints SIFT/ORB keypoints.
      2. Candidates, by search mode (benchmark.yaml's features.search, or the `search` argument):
           shortlist:  every query descriptor finds its nearest neighbour among ALL reference
                       descriptors (one global FAISS index, prebuilt by 02a_build_indices.py)
                       and votes for that neighbour's card; the shortlist_size most-voted
                       cards go on.
           exhaustive: every card goes on. Very slow (measured median ~8-10 s per query for
                       ORB, ~13-21 s for SIFT, on CPU), but it needs only the .pkl and is the
                       baseline the shortlist approximates.
      3. Verification, per candidate card: k=2 matching + Lowe's ratio test, then a RANSAC
         homography; cards are ranked by RANSAC inlier count.
    """

    # Ratio-test survivors needed before attempting a homography
    MIN_GOOD_MATCHES = 10
    # Inlier count that maps to a score of 1.0
    FULL_SCORE_INLIERS = 50.0

    def __init__(
        self,
        db: Optional[CardDatabase] = None,
        paths_cfg: Optional[Dict[str, Any]] = None,
        benchmark_cfg: Optional[Dict[str, Any]] = None,
        algorithm: str = "sift",
        camera_cfg: Optional[Dict[str, Any]] = None,
        search: Optional[str] = None,
    ) -> None:
        """search overrides benchmark.yaml's features.search ("shortlist" or "exhaustive")."""
        cfg = get_config()
        paths_cfg = paths_cfg or cfg.paths
        benchmark_cfg = benchmark_cfg or cfg.benchmark
        camera_cfg = camera_cfg or cfg.camera

        self.algorithm = algorithm.lower()
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"Unsupported feature algorithm: {algorithm!r} (expected one of {ALGORITHMS})")

        # In-memory catalog; pass one in to share it with other identifiers
        self.db = db or CardDatabase()

        # Shared by SIFT and ORB, as the foundation block is shared by DINOv3 and RADIO
        algo_cfg = benchmark_cfg["identifiers"]["features"]
        self.max_keypoints = int(algo_cfg["max_keypoints"])
        self.lowe_ratio = float(algo_cfg["lowe_ratio"])
        self.ransac_reproj_thresh = float(algo_cfg["ransac_reproj_thresh"])
        self.min_inliers = int(algo_cfg["min_inliers"])
        self.shortlist_size = int(algo_cfg["shortlist_size"])
        self.index_nprobe = int(algo_cfg["index_nprobe"])
        self.search = (search or algo_cfg["search"]).lower()
        if self.search not in SEARCH_MODES:
            raise ValueError(f"Unsupported search mode: {self.search!r} (expected one of {SEARCH_MODES})")

        rect = camera_cfg["rectification"]
        self.target_size = (int(rect["target_width"]), int(rect["target_height"]))

        # Initialize feature detector and matching configuration based on algorithm
        self.detector = create_detector(self.algorithm, self.max_keypoints)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2 if self.algorithm == "sift" else cv2.NORM_HAMMING)

        # Resolve the precomputed indices generated by 02a_build_indices.py
        indices_dir = cfg.resolve_path(paths_cfg["database"]["indices_dir"])
        self.index_path = indices_dir / paths_cfg["indices"][self.algorithm]
        self.global_index_path = indices_dir / paths_cfg["indices"][f"{self.algorithm}_faiss"]
        self.reference_ids, self.reference_pts, self.reference_desc = self._load_index()
        # Exhaustive search never touches the global index, so it isn't loaded (or required)
        self.global_index, self.descriptor_owner = (
            self._load_global_index() if self.search == "shortlist" else (None, None))

    # ── Setup ────────────────────────────────────────────────────────────────

    def _load_index(self) -> Tuple[List[int], List[np.ndarray], List[np.ndarray]]:
        """Loads the precomputed keypoints and descriptors, checking they match this config."""
        if not self.index_path.exists():
            raise FileNotFoundError(
                f"Feature index not found at {self.index_path}. "
                f"Run `python scripts/02a_build_indices.py --index {self.algorithm}` first."
            )
        with open(self.index_path, "rb") as f:
            data = pickle.load(f)

        built = (data["detector"], data["max_keypoints"], tuple(data["target_size"]))
        expected = (self.algorithm.upper(), self.max_keypoints, self.target_size)
        if built != expected:
            raise ValueError(
                f"{self.index_path.name} was built for (detector, max_keypoints, size) {built}, "
                f"but the config says {expected}. Rebuild it with "
                f"`python scripts/02a_build_indices.py --index {self.algorithm}`."
            )

        ids, pts, desc = [], [], []
        for card_id, ref in data["cards"].items():
            ids.append(int(card_id))
            pts.append(ref["pts"][:, :2])  # x, y
            # SIFT is stored as lossless uint8; L2 matching needs float32. ORB stays binary.
            desc.append(ref["desc"].astype(np.float32) if self.algorithm == "sift" else ref["desc"])
        return ids, pts, desc

    def _load_global_index(self) -> Tuple[Any, np.ndarray]:
        """The prebuilt global descriptor index, plus each row's card position in self.reference_*."""
        ids_path = self.global_index_path.with_suffix(".ids.npy")
        rebuild = f"Run `python scripts/02a_build_indices.py --index {self.algorithm}`."
        if not self.global_index_path.exists() or not ids_path.exists():
            raise FileNotFoundError(f"Global index {self.global_index_path} or {ids_path.name} not found. {rebuild}")

        row_ids = np.load(ids_path)
        # Both files come from one build; a stale one would silently attribute descriptors to
        # the wrong cards, so check the rows follow the .pkl's cards and descriptor counts
        expected = np.repeat(np.array(self.reference_ids, dtype=row_ids.dtype),
                             [len(d) for d in self.reference_desc])
        index = read_global_index(self.algorithm, self.global_index_path)
        if index.ntotal != len(expected) or not np.array_equal(row_ids, expected):
            raise ValueError(f"{self.global_index_path.name} doesn't match {self.index_path.name}. {rebuild}")
        index.nprobe = self.index_nprobe

        owner = np.repeat(np.arange(len(self.reference_ids)), [len(d) for d in self.reference_desc])
        return index, owner.astype(np.int64)

    # ── Identification ───────────────────────────────────────────────────────

    def extract_query_features(self, crop: np.ndarray) -> Tuple[list, Optional[np.ndarray]]:
        """Keypoints and descriptors of a crop, preprocessed like the index."""
        crop = cv2.resize(crop, self.target_size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        if descriptors is not None and self.algorithm == "sift":
            descriptors = descriptors.astype(np.float32)
        return keypoints, descriptors

    def identify(self, rectified_crop: np.ndarray, top_k: int = 5) -> IdentificationResult:
        """Pick candidate cards (shortlist or every card), then rank them by RANSAC inliers.

        Only cards with at least min_inliers inliers are returned. Scores are
        min(1, inliers / 50). metadata["confident"] is True when any card verified.
        """
        query_kp, query_desc = self.extract_query_features(rectified_crop)
        metadata: Dict[str, Any] = {"keypoints": len(query_kp), "search": self.search, "confident": False}
        if query_desc is None or len(query_kp) < 4:
            return IdentificationResult(metadata=metadata)

        # 1. Candidates
        if self.search == "shortlist":
            # Nearest reference descriptor per query descriptor votes for its card
            _, nearest = self.global_index.search(query_desc, 1)
            nearest = nearest[:, 0]
            votes = np.bincount(self.descriptor_owner[nearest[nearest >= 0]],
                                minlength=len(self.reference_ids))
            candidates = [int(i) for i in np.argsort(-votes, kind="stable")[:self.shortlist_size]
                          if votes[i] > 0]
        else:
            candidates = range(len(self.reference_ids))

        # 2. Verify each candidate geometrically
        query_pts = np.float32([kp.pt for kp in query_kp])
        verified = []  # (inliers, ratio-test matches, card position)
        for pos in candidates:
            inliers, good = self._ransac_inliers(query_pts, query_desc, pos)
            if inliers >= self.min_inliers:
                verified.append((inliers, good, pos))

        # Highest inlier count first; ratio-test matches break ties
        verified.sort(key=lambda v: (v[0], v[1]), reverse=True)
        verified = verified[:top_k]
        metadata.update({
            "inliers": [v[0] for v in verified],
            "good_matches": [v[1] for v in verified],
            "confident": bool(verified),
        })
        if self.search == "shortlist":
            metadata["votes"] = [int(votes[v[2]]) for v in verified]
            # Every card that reached verification, most votes first: lets the benchmark tell a
            # miss the shortlist caused from one RANSAC caused (shortlist_rank / shortlist_recall)
            metadata["shortlist"] = [int(self.reference_ids[pos]) for pos in candidates]
        return IdentificationResult(
            predicted_ids=[self.reference_ids[pos] for _, _, pos in verified],
            scores=[min(1.0, inliers / self.FULL_SCORE_INLIERS) for inliers, _, _ in verified],
            metadata=metadata,
        )

    def _ransac_inliers(self, query_pts: np.ndarray, query_desc: np.ndarray, pos: int) -> Tuple[int, int]:
        """k=2 matches + Lowe's ratio test against one reference card, then RANSAC.
        Returns (inliers, ratio-test survivors)."""
        ref_desc = self.reference_desc[pos]
        if len(ref_desc) < 2:
            return 0, 0
        good = [pair[0] for pair in self.matcher.knnMatch(query_desc, ref_desc, k=2)
                if len(pair) == 2 and pair[0].distance < self.lowe_ratio * pair[1].distance]
        if len(good) < self.MIN_GOOD_MATCHES:
            return 0, len(good)

        src_pts = query_pts[[m.queryIdx for m in good]].reshape(-1, 1, 2)
        dst_pts = self.reference_pts[pos][[m.trainIdx for m in good]].reshape(-1, 1, 2)
        # RANSAC homography geometric verification
        _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, self.ransac_reproj_thresh)
        return (int(mask.sum()) if mask is not None else 0), len(good)
```

### `src/identification/foundation.py`

```python
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import cv2
import faiss
import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from src.identification.base import BaseIdentifier, IdentificationResult
from src.utils.config import get_config
from src.utils.db import CardDatabase
from src.utils.device import autocast, get_device, supports_fp16

MODELS = ("dinov3", "radio")


def build_embedding_index(embeddings: np.ndarray) -> faiss.Index:
    """Exact inner-product index over L2-normalized rows (inner product = cosine similarity).
    3,365 cards is small enough that exact search takes well under a millisecond."""
    matrix = np.ascontiguousarray(embeddings, dtype=np.float32)
    faiss.normalize_L2(matrix)
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    return index


def meta_path(index_path: Path) -> Path:
    """Sidecar recording the settings an embedding index was built with."""
    return index_path.with_suffix(".meta.json")


class FoundationIdentifier(BaseIdentifier):
    """Global-embedding identifier (DINOv3 or RADIO) with nearest-neighbour cosine search.

    Workflow:
      1. Resizes the rectified crop to camera.yaml's size (as the index was built), then to
         the model's input size from benchmark.yaml.
      2. One forward pass gives one global embedding for the whole card:
           dinov3: the final-layer CLS token (models/dinov3 is a ViT-S/16 fine-tuned for
                   trading-card retrieval), 384-d.
           radio:  RADIOv2.5-B's summary token (its teachers' CLS tokens, concatenated).
      3. L2-normalizes it and searches the exact FAISS inner-product index of every reference
         card (prebuilt by 02a_build_indices.py), so scores are cosine similarities.

    Device (benchmark.yaml's runtime.device, or the `device` argument):
      auto:  CUDA (FP16), then the Apple Silicon GPU (MPS, FP32), then the CPU (FP32).
      cpu:   forces the CPU even when a GPU exists, the baseline the GPU speeds up. The same
             index works on every device: embeddings differ only by FP16/FP32 rounding.
    """

    def __init__(
        self,
        db: Optional[CardDatabase] = None,
        paths_cfg: Optional[Dict[str, Any]] = None,
        benchmark_cfg: Optional[Dict[str, Any]] = None,
        model_name: str = "dinov3",
        camera_cfg: Optional[Dict[str, Any]] = None,
        load_index: bool = True,
        device: Optional[str] = None,
    ) -> None:
        """load_index=False only loads the model, for 02a_build_indices.py to embed the catalog.
        device overrides benchmark.yaml's runtime.device ("auto", "cpu", "cuda", "cuda:N", "mps")."""
        cfg = get_config()
        paths_cfg = paths_cfg or cfg.paths
        benchmark_cfg = benchmark_cfg or cfg.benchmark
        camera_cfg = camera_cfg or cfg.camera

        self.model_name = model_name.lower()
        if self.model_name not in MODELS:
            raise ValueError(f"Unsupported foundation model: {model_name!r} (expected one of {MODELS})")

        # In-memory catalog; pass one in to share it with other identifiers
        self.db = db or CardDatabase()

        # Shared block, as the features block is shared by SIFT and ORB
        found_cfg = benchmark_cfg["identifiers"]["foundation"]
        model_cfg = found_cfg[self.model_name]
        self.batch_size = int(found_cfg["batch_size"])
        self.build_batch_size = int(found_cfg["build_batch_size"])
        self.input_size = (int(model_cfg["input_width"]), int(model_cfg["input_height"]))
        self.min_similarity = float(model_cfg["min_similarity"])

        rect = camera_cfg["rectification"]
        self.target_size = (int(rect["target_width"]), int(rect["target_height"]))

        runtime = benchmark_cfg["runtime"]
        # "auto" picks CUDA (Windows), then the Apple Silicon GPU (MPS, Mac), then the CPU. On
        # MPS, ops without a GPU kernel fall back to the CPU. An explicit "cuda"/"mps" that the
        # machine lacks raises instead of silently running on the CPU.
        self.device = get_device(device or str(runtime["device"]))
        # Half precision only where it is fast and well supported (CUDA); MPS/CPU run FP32
        self.use_fp16 = bool(runtime["use_fp16"]) and supports_fp16(self.device)

        self.model_dir = cfg.resolve_path(paths_cfg["models"][f"{self.model_name}_dir"])
        self.model = self._load_model()
        self.mean, self.std = self._normalization()

        # Resolve the precomputed index generated by 02a_build_indices.py
        indices_dir = cfg.resolve_path(paths_cfg["database"]["indices_dir"])
        self.index_path = indices_dir / paths_cfg["indices"][self.model_name]
        self.ids_path = self.index_path.with_suffix(".ids.npy")
        self.index: Optional[faiss.Index] = None
        self.reference_ids: Optional[np.ndarray] = None
        if load_index:
            self.index, self.reference_ids = self._load_index()

    # ── Setup ────────────────────────────────────────────────────────────────

    def _load_model(self) -> torch.nn.Module:
        """Loads the local weights (offline: nothing is downloaded)."""
        if not (self.model_dir / "config.json").exists():
            raise FileNotFoundError(f"No {self.model_name} weights in {self.model_dir}.")
        model_dir = str(self.model_dir)

        if self.model_name == "dinov3":
            model = AutoModel.from_pretrained(model_dir, local_files_only=True)
        else:
            # RADIO ships its own model code (hf_model.py etc.) next to its weights. That code
            # predates transformers 5 (it never calls post_init()), so from_pretrained fails on
            # it; build the module from its config and load the weights strictly instead.
            # Its eradio_model.py still imports timm.models.layers / timm.models.registry, which
            # timm flags with a FutureWarning on every load; that code isn't ours to update
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=FutureWarning,
                                        message=r"Importing from timm\.models\.(layers|registry) is deprecated")
                config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
                model_cls = get_class_from_dynamic_module("hf_model.RADIOModel", model_dir, local_files_only=True)
                model = model_cls(config)
            model.load_state_dict(load_file(self.model_dir / "model.safetensors"), strict=True)
        return model.to(self.device).eval()

    def _normalization(self) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Per-channel mean/std from the model's preprocessor_config.json. RADIO normalizes
        inside the model (do_normalize is false), so it gets plain [0, 1] RGB."""
        with open(self.model_dir / "preprocessor_config.json", encoding="utf-8") as f:
            pre = json.load(f)
        if not pre.get("do_normalize", False):
            return None, None
        return (np.array(pre["image_mean"], dtype=np.float32),
                np.array(pre["image_std"], dtype=np.float32))

    def index_settings(self, dim: int) -> Dict[str, Any]:
        """What an index must have been built with to be valid for this identifier."""
        return {"model": self.model_name, "input_size": list(self.input_size),
                "target_size": list(self.target_size), "dim": int(dim)}

    def _load_index(self) -> tuple[faiss.Index, np.ndarray]:
        """Loads the FAISS index and its row -> card id mapping, checking they match this config."""
        rebuild = f"Run `python scripts/02a_build_indices.py --index {self.model_name}`."
        meta = meta_path(self.index_path)
        for path in (self.index_path, self.ids_path, meta):
            if not path.exists():
                raise FileNotFoundError(f"{path.name} not found in {path.parent}. {rebuild}")

        index = faiss.read_index(str(self.index_path))
        ids = np.load(self.ids_path)
        with open(meta, encoding="utf-8") as f:
            built = json.load(f)

        expected = self.index_settings(index.d)
        if built != expected:
            raise ValueError(f"{self.index_path.name} was built with {built}, "
                             f"but the config says {expected}. {rebuild}")
        if index.ntotal != len(ids):
            raise ValueError(f"{self.index_path.name} has {index.ntotal} rows but "
                             f"{self.ids_path.name} has {len(ids)}. {rebuild}")
        return index, ids

    # ── Embedding ────────────────────────────────────────────────────────────

    def _preprocess(self, crop: np.ndarray) -> np.ndarray:
        """BGR (or grayscale) crop -> float32 CHW tensor data, preprocessed like the index."""
        crop = cv2.resize(crop, self.target_size, interpolation=cv2.INTER_AREA)
        crop = cv2.resize(crop, self.input_size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB if crop.ndim == 3 else cv2.COLOR_GRAY2RGB)
        x = rgb.astype(np.float32) / 255.0
        if self.mean is not None:
            x = (x - self.mean) / self.std
        return x.transpose(2, 0, 1)

    @torch.inference_mode()
    def extract_embeddings(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        """L2-normalized embeddings, one float32 row per crop, in one forward pass."""
        batch = torch.from_numpy(np.stack([self._preprocess(c) for c in crops])).to(self.device)
        with autocast(self.device, self.use_fp16):
            if self.model_name == "dinov3":
                # pooler_output is the final-layer CLS token after the layer norm
                vecs = self.model(pixel_values=batch).pooler_output
            else:
                # RADIO returns (summary, spatial features); summary is the global vector
                vecs = self.model(batch)[0]
        vecs = vecs.float().cpu().numpy()
        vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
        return vecs

    def extract_embedding(self, crop: np.ndarray) -> np.ndarray:
        """L2-normalized embedding of a single crop."""
        return self.extract_embeddings([crop])[0]

    # ── Identification ───────────────────────────────────────────────────────

    def identify(self, rectified_crop: np.ndarray, top_k: int = 5) -> IdentificationResult:
        """Embed the crop and rank reference cards by cosine similarity.

        Scores are cosine similarities (1 = same direction). metadata["confident"] is True when
        the Top-1 similarity is at least min_similarity.
        """
        if self.index is None:
            raise RuntimeError("Index not loaded (constructed with load_index=False).")

        query = self.extract_embedding(rectified_crop).reshape(1, -1)
        similarities, rows = self.index.search(query, top_k)
        hits = [(float(s), int(r)) for s, r in zip(similarities[0], rows[0]) if r >= 0]

        return IdentificationResult(
            predicted_ids=[int(self.reference_ids[r]) for _, r in hits],
            scores=[s for s, _ in hits],
            metadata={
                "similarities": [s for s, _ in hits],
                "confident": bool(hits) and hits[0][0] >= self.min_similarity,
            },
        )
```

### `src/identification/ocr.py`

```python
from __future__ import annotations

import heapq
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from rapidfuzz.distance import Levenshtein
from rapidocr import RapidOCR

from src.identification.base import BaseIdentifier, IdentificationResult
from src.utils.config import get_config
from src.utils.db import CardDatabase, CardRecord


class OCRIdentifier(BaseIdentifier):
    """Rule-based region-crop OCR identifier using RapidOCR + RapidFuzz.

    Workflow:
      1. Crops the name banner from an upright rectified card image (locations are
         landscape once upright and have their own region).
      2. Upscales and pads the crop, then runs local ONNX text detection, angle
         classification, and recognition via RapidOCR.
      3. Cleans the text into the catalog's simple_name format ("ariel on human legs") and
         ranks catalog names by Levenshtein distance to it.
    """

    # Small text OCRs much better when enlarged
    UPSCALE = 3
    # px border added after upscaling; text touching the crop edge often goes undetected
    PADDING = 15
    # RapidOCR's text detector resizes every image before searching it; its default ("min", 736)
    # enlarges the short side to 736 px, turning a 954x150 name banner into ~4700x736 and taking
    # ~1 s. Capping the long side reads names 5x faster and more accurately.
    DET_LIMIT = {"Det.limit_type": "max", "Det.limit_side_len": 960}
    # Extra edit charged when the read matches only the start of a name (see _distance)
    PREFIX_PENALTY = 1

    def __init__(
        self,
        db: Optional[CardDatabase] = None,
        paths_cfg: Optional[Dict[str, Any]] = None,
        camera_cfg: Optional[Dict[str, Any]] = None,
        benchmark_cfg: Optional[Dict[str, Any]] = None,
        threads: int = -1,
        upscale: int = UPSCALE,
        padding: int = PADDING,
    ) -> None:
        cfg = get_config()
        paths_cfg = paths_cfg or cfg.paths
        camera_cfg = camera_cfg or cfg.camera
        benchmark_cfg = benchmark_cfg or cfg.benchmark

        # threads caps the CPU cores each read uses (-1 = all), leaving room for other work
        self.upscale = upscale
        self.padding = padding

        # Region-of-interest boxes from camera.yaml, as (x0, y0, x1, y1) fractions of the image
        self.regions: Dict[str, List[float]] = camera_cfg["ocr_regions"]

        # Max edit distance for the Top-1 match to count as confident
        self.max_edit_distance = int(benchmark_cfg["identifiers"]["ocr"]["max_edit_distance"])

        # Load local RapidOCR ONNX models
        models = paths_cfg["models"]["rapidocr"]
        self.engine = RapidOCR(
            params={
                "Det.model_path": str(cfg.resolve_path(models["det_model_path"])),
                "Cls.model_path": str(cfg.resolve_path(models["cls_model_path"])),
                "Rec.model_path": str(cfg.resolve_path(models["rec_model_path"])),
                "EngineConfig.onnxruntime.intra_op_num_threads": threads,
                **self.DET_LIMIT,
            }
        )

        # In-memory catalog; pass one in to share it with other identifiers
        self.db = db or CardDatabase()
        # Reprints and enchanted versions share a name, so search against the first printing.
        # simple_name ("pongo ol' rascal") is the format _clean_name produces.
        self.name_index: Dict[str, CardRecord] = {
            name: self.db.get_by_name(name)[0] for name in self.db.names()}
        self._names: List[str] = list(self.name_index)

    # ── Cropping ─────────────────────────────────────────────────────────────

    def crop_name(self, card_img: np.ndarray, is_location: bool = False) -> np.ndarray:
        """Cut the name banner out of an upright card (the detector's rectified crop)."""
        x0, y0, x1, y1 = self.regions["location_title_box" if is_location else "title_box"]
        h, w = card_img.shape[:2]
        return card_img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]

    # ── Text extraction (RapidOCR) ───────────────────────────────────────────

    def extract_name(self, crop: np.ndarray) -> Tuple[str, str]:
        """Return (raw OCR text, text cleaned into the catalog's simple_name format)."""
        raw = self._read(crop)
        return raw, self._clean_name(raw)

    def _read(self, crop: np.ndarray) -> str:
        if crop.size == 0:
            return ""
        if self.upscale != 1:
            crop = cv2.resize(crop, None, fx=self.upscale, fy=self.upscale,
                              interpolation=cv2.INTER_CUBIC)
        if self.padding:
            p = self.padding
            crop = cv2.copyMakeBorder(crop, p, p, p, p, cv2.BORDER_REPLICATE)
        result = self.engine(crop)
        return " ".join(result.txts).strip() if result.txts else ""

    @staticmethod
    def _clean_name(raw: str) -> str:
        # Match the database's simple_name: "Mr. Smee 3" -> "mr smee", "Pongo OL' RASCAL" -> "pongo ol' rascal"
        if not raw:
            return ""

        # Drop the cost/strength/willpower digits that share the name banner
        words = [word for word in raw.split() if not word.isdigit()]
        text = " ".join(words).lower().replace("’", "'").replace("‘", "'")
        # Strip accents ("Félix" -> "felix"), then keep only what simple_name keeps
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
        cleaned = re.sub(r"[^a-z0-9 '&*\-]+", "", text)

        return " ".join(cleaned.split())

    # ── Catalog search (RapidFuzz) ───────────────────────────────────────────

    def identify(self, rectified_crop: np.ndarray, top_k: int = 5,
                 is_location: bool = False) -> IdentificationResult:
        """Read the name banner and rank catalog cards by how closely their names match.

        Candidates are ranked by Levenshtein edit distance (see _distance); scores are
        1 - distance / longer length, in [0, 1]. metadata["confident"] is True when the Top-1
        match is within max_edit_distance edits and no other card ties it.
        """
        raw, query = self.extract_name(self.crop_name(rectified_crop, is_location))
        metadata: Dict[str, Any] = {"raw_text": raw, "query": query, "confident": False}
        if not query:
            return IdentificationResult(metadata=metadata)

        # Rank by edit count; an exact read has distance 0 and comes first. One extra candidate
        # shows whether the Top-1 distance is tied.
        closest = heapq.nsmallest(max(top_k, 2), ((self._distance(query, name), i, name)
                                                  for i, name in enumerate(self._names)))
        distances = [dist for dist, _, _ in closest]
        result = IdentificationResult(
            predicted_ids=[self.name_index[name].id for _, _, name in closest[:top_k]],
            scores=[1 - dist / max(len(query), len(name)) for dist, _, name in closest[:top_k]],
            metadata=metadata,
        )
        metadata["distances"] = distances[:top_k]
        # A name-only read ("tanana") ties every version of that character, so it can't be
        # confident even though it matches them
        tied = len(distances) > 1 and distances[1] == distances[0]
        metadata["confident"] = distances[0] <= self.max_edit_distance and not tied
        return result

    @classmethod
    def _distance(cls, query: str, name: str) -> int:
        """Levenshtein edits from the OCR'd query to a catalog name.

        Small or blurry cards often lose the version subtitle, leaving just "tanana" for
        "tanana wise woman". Compared whole that's 11 edits, more than the 3 to "tangle", so the
        query is also compared with the same number of the name's leading words, charged
        PREFIX_PENALTY extra so a complete read still wins.
        """
        dist = Levenshtein.distance(query, name)
        query_words, name_words = query.count(" ") + 1, name.split()
        if query_words < len(name_words):
            prefix = " ".join(name_words[:query_words])
            dist = min(dist, Levenshtein.distance(query, prefix) + cls.PREFIX_PENALTY)
        return dist
```

### `src/identification/phash.py`

```python
from __future__ import annotations

from typing import Any, Dict, Optional

import cv2
import imagehash
import numpy as np
from PIL import Image

from src.identification.base import BaseIdentifier, IdentificationResult
from src.utils.config import get_config
from src.utils.db import CardDatabase


class PHashIdentifier(BaseIdentifier):
    """Perceptual-hash identifier: nearest reference cards by Hamming distance.

    Workflow:
      1. Resizes the rectified crop to camera.yaml's rectified size (as the index was built).
      2. Computes its DCT perceptual hash (hash_size x hash_size bits).
      3. Ranks every reference hash in the precomputed index (scripts/02a_build_indices.py)
         by Hamming distance, the number of differing bits (0 = identical).
    """

    def __init__(
        self,
        db: Optional[CardDatabase] = None,
        paths_cfg: Optional[Dict[str, Any]] = None,
        benchmark_cfg: Optional[Dict[str, Any]] = None,
        camera_cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        cfg = get_config()
        paths_cfg = paths_cfg or cfg.paths
        benchmark_cfg = benchmark_cfg or cfg.benchmark
        camera_cfg = camera_cfg or cfg.camera

        # In-memory catalog; pass one in to share it with other identifiers
        self.db = db or CardDatabase()

        phash_cfg = benchmark_cfg["identifiers"]["phash"]
        self.hash_size = int(phash_cfg["hash_size"])
        # Max differing bits for the Top-1 match to count as confident
        self.max_hamming_distance = int(phash_cfg["max_hamming_distance"])
        self.max_bits = self.hash_size ** 2

        rect = camera_cfg["rectification"]
        self.target_size = (int(rect["target_width"]), int(rect["target_height"]))

        # Resolve the precomputed pHash index path generated by 02a_build_indices.py
        indices_dir = cfg.resolve_path(paths_cfg["database"]["indices_dir"])
        self.index_path = indices_dir / paths_cfg["indices"]["phash"]
        self.reference_ids, self.reference_hashes = self._load_index()

    def _load_index(self) -> tuple[np.ndarray, np.ndarray]:
        """Loads the precomputed pHash .npz archive into memory."""
        if not self.index_path.exists():
            raise FileNotFoundError(
                f"pHash index not found at {self.index_path}. "
                "Run `python scripts/02a_build_indices.py --index phash` first."
            )

        with np.load(self.index_path) as data:
            index_hash_size = int(data["hash_size"])
            if index_hash_size != self.hash_size:
                raise ValueError(
                    f"pHash index was built with hash_size {index_hash_size} but benchmark.yaml "
                    f"says {self.hash_size}. Rebuild it with `python scripts/02a_build_indices.py --index phash`."
                )
            ids = data["ids"]  # Aligned 1-to-1 with SQLite primary keys
            hashes = data["hashes"].astype(bool)  # (cards, hash_size**2) flattened hash bits
        return ids, hashes

    def compute_hash(self, crop: np.ndarray) -> np.ndarray:
        """Flattened boolean pHash of a BGR (or grayscale) crop, preprocessed like the index."""
        crop = cv2.resize(crop, self.target_size, interpolation=cv2.INTER_AREA)
        if crop.ndim == 3:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        return imagehash.phash(Image.fromarray(crop), hash_size=self.hash_size).hash.flatten()

    def identify(self, rectified_crop: np.ndarray, top_k: int = 5) -> IdentificationResult:
        """Hash the crop and rank reference cards by Hamming distance.

        Scores are 1 - distance / hash bits, in [0, 1]. metadata["confident"] is True when the
        Top-1 match is within max_hamming_distance bits.
        """
        query = self.compute_hash(rectified_crop)

        # Differing bits between the query and every reference hash at once
        distances = np.count_nonzero(self.reference_hashes != query, axis=1)

        # Lowest distances first; a stable sort keeps tied reprints in catalog order
        best = np.argsort(distances, kind="stable")[:top_k]
        best_distances = distances[best]

        return IdentificationResult(
            predicted_ids=[int(i) for i in self.reference_ids[best]],
            scores=[1.0 - int(d) / self.max_bits for d in best_distances],
            metadata={
                "distances": [int(d) for d in best_distances],
                "confident": bool(best_distances[0] <= self.max_hamming_distance),
            },
        )
```

### `src/utils/__init__.py`

```python

```

### `src/utils/config.py`

```python
"""Single access point for configs/*.yaml and the project-relative paths they define."""
from __future__ import annotations

if __name__ == "__main__":  # library module: import it, don't run it
    raise SystemExit("src/utils/config.py is a library module and can't be run on its own. "
                     "Import it (from src.utils.config import ...) or run a script in scripts/.")

from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Dict

import yaml

# Fixed from this file's location, so configs resolve no matter which directory a script runs from
ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT_DIR / "configs"


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Safely load a YAML configuration file and validate it returns a mapping."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: '{file_path}'")

    with file_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level YAML mapping in '{file_path}'")

    return data


@dataclass(frozen=True)
class ProjectConfig:
    """Bundled configuration dictionaries for the Visionborn benchmark pipeline."""

    paths: Dict[str, Any]
    camera: Dict[str, Any]
    benchmark: Dict[str, Any]
    root_dir: Path

    def resolve_path(self, relative_path: str | Path) -> Path:
        """Resolve a config path relative to the project root."""
        p = Path(relative_path)
        return p if p.is_absolute() else (self.root_dir / p)

    def path(self, *keys: str) -> Path:
        """Absolute path for a paths.yaml entry, e.g. path("database", "sqlite_path")."""
        node: Any = self.paths
        for key in keys:
            node = node[key]
        return self.resolve_path(node)


def load_project_config(
    config_dir: str | Path = CONFIG_DIR,
    root_dir: str | Path | None = None,
) -> ProjectConfig:
    """Load paths.yaml, camera.yaml, and benchmark.yaml in one call."""
    resolved_root = Path(root_dir).resolve() if root_dir else ROOT_DIR
    cfg_dir = Path(config_dir)
    if not cfg_dir.is_absolute():
        cfg_dir = resolved_root / cfg_dir

    return ProjectConfig(
        paths=load_yaml(cfg_dir / "paths.yaml"),
        camera=load_yaml(cfg_dir / "camera.yaml"),
        benchmark=load_yaml(cfg_dir / "benchmark.yaml"),
        root_dir=resolved_root,
    )


@cache
def get_config() -> ProjectConfig:
    """The project's default configs, loaded once per process and shared by every module."""
    return load_project_config()
```

### `src/utils/corruptions.py`

```python
"""Image corruptions: the lighting, optics, sensor and occlusion damage a real camera adds.

One `Corruptor` serves both kinds of caller:

  * Random degradation for synthetic data. `random_degrade(image, profile)` draws a random mix
    of corruptions. Both synthetic datasets take their values from configs/corruption.yaml
    (`CorruptionSettings.load()`): scripts/02b_generate_detector_scenes.py for whole tabletop
    scenes and scripts/03c_generate_corrupted_cards.py for single card crops.
  * Controlled sweeps for the benchmark. `apply_sweep(image, kind, level)` applies one
    corruption at one strength, with the levels listed in benchmark.yaml corruption_sweeps
    (`sweep_levels()` reads them).

Every corruption is also a method of its own (`gaussian_blur`, `occlusion`, ...). A parameter
given as a number is used as is; given as a (low, high) tuple, it is drawn uniformly from that
range with the Corruptor's random generator. Seed the Corruptor (or hand it an existing
random.Random) and its output is reproducible.

Images are uint8 numpy arrays: grayscale, BGR or BGRA. Methods never change their input. Colour
corruptions leave a BGRA image's alpha channel as it is; geometric ones (tilt) move it with the
image.
"""
from __future__ import annotations

if __name__ == "__main__":  # library module: import it, don't run it
    raise SystemExit("src/utils/corruptions.py is a library module and can't be run on its own. "
                     "Import it (from src.utils.corruptions import ...) or run a script in scripts/.")

import math
import random
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from src.utils.config import CONFIG_DIR, load_yaml

Value = Union[float, Tuple[float, float]]
OcclusionKind = Literal["edge", "corner", "blob"]
OcclusionFill = Union[Literal["black", "solid"], np.ndarray]

OCCLUSION_KINDS: Tuple[OcclusionKind, ...] = ("edge", "corner", "blob")
# Occluder colours (BGR) for fill="solid": skin tones, plus common dice / token / sleeve colours
SOLID_FILLS = ((190, 210, 245), (150, 180, 225), (110, 150, 205), (80, 115, 165), (55, 80, 120),
               (235, 235, 235), (30, 30, 30), (40, 40, 160), (150, 60, 30), (40, 120, 40))
# Card sleeve colours (BGR), seen as a rim around a sleeved card
SLEEVE_COLORS = ((30, 30, 30), (40, 40, 160), (150, 60, 30), (40, 120, 40), (200, 200, 200),
                 (120, 40, 120), (20, 140, 200))

# apply_sweep kind -> benchmark.yaml corruption_sweeps key
SWEEP_CONFIG_KEYS = {
    "blur": "gaussian_blur_kernels",       # Gaussian kernel size; 0 = none
    "tilt": "perspective_tilt_degrees",    # camera tilt off the card's normal
    "glare": "glare_opacity_levels",       # opacity of a sleeve reflection streak
    "occlusion": "occlusion_ratios",       # fraction of the card covered
}


@dataclass(frozen=True)
class DegradeProfile:
    """How often, and how strongly, random_degrade applies each corruption.

    Ranges are (low, high), drawn uniformly. Corruptions with probability 0 are skipped without
    drawing any random numbers.
    """

    # Geometry and covering (applied first: they happen in the world, before the lens)
    tilt_probability: float = 0.0
    tilt_degrees: Tuple[float, float] = (5.0, 30.0)
    occluder_probability: float = 0.0
    max_covered_fraction: float = 0.55     # a cover hides a fraction drawn from [0, this]
    shadow_probability: float = 0.0
    shadow_strength: Tuple[float, float] = (0.2, 0.5)
    glare_probability: float = 0.0
    glare_opacity: Tuple[float, float] = (0.25, 0.65)
    # Lighting (always applied): overall gain, a linear left-right / top-bottom falloff, white balance
    lighting_gain: Tuple[float, float] = (0.65, 1.25)
    lighting_slope: float = 0.2            # max gain change from centre to each edge
    white_balance: float = 0.1             # max per-channel gain change
    # Camera
    low_resolution_probability: float = 0.35
    low_resolution_scale: Tuple[float, float] = (0.45, 0.80)
    blur_probability: float = 0.4
    blur_sigma: Tuple[float, float] = (0.3, 1.2)  # per 640 px of the image's long side
    motion_blur_probability: float = 0.15
    motion_blur_lengths: Tuple[int, ...] = (3, 5, 7)
    noise_sigma: Tuple[float, float] = (2.0, 9.0)  # always applied
    jpeg_probability: float = 0.6
    jpeg_quality: Tuple[int, int] = (65, 95)

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "DegradeProfile":
        """A profile from a config mapping (e.g. corruption.yaml's `profile`). Lists become
        tuples; fields left out keep their defaults; unknown fields are an error."""
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"Unknown DegradeProfile fields: {unknown}")
        profile = cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()})
        profile.validate()
        return profile

    def validate(self) -> None:
        for name in ("tilt_probability", "occluder_probability", "max_covered_fraction",
                     "shadow_probability", "glare_probability", "low_resolution_probability",
                     "blur_probability", "motion_blur_probability", "jpeg_probability"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")


@dataclass(frozen=True)
class CorruptionSettings:
    """configs/corruption.yaml: one set of corruption values for every synthetic dataset.

    `profile` holds the DegradeProfile fields; the rest are applied by the scripts themselves
    while they lay a card out (a sleeve rim, the detector's corner error).
    """

    profile: DegradeProfile
    card_contrast: Tuple[float, float] = (0.82, 1.18)   # each card's own brightness / contrast
    card_brightness: Tuple[float, float] = (-22.0, 22.0)
    sleeve_probability: float = 0.40                    # cards in a coloured sleeve
    sleeve_scale: Tuple[float, float] = (1.025, 1.05)   # sleeve outline / card outline
    sleeve_opacity: Tuple[float, float] = (0.6, 1.0)
    crop_jitter: float = 0.02          # crops only: corner error, as a fraction of card size

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "CorruptionSettings":
        """From a flat mapping of DegradeProfile fields plus this class's own fields."""
        own = {f.name for f in fields(cls)} - {"profile"}
        settings = cls(profile=DegradeProfile.from_dict({k: v for k, v in values.items() if k not in own}),
                       **{k: tuple(float(x) for x in v) if isinstance(v, list) else float(v)
                          for k, v in values.items() if k in own})
        if not 0.0 <= settings.sleeve_probability <= 1.0:
            raise ValueError("sleeve_probability must be between 0 and 1")
        if not 0.0 <= settings.crop_jitter < 0.5:
            raise ValueError("crop_jitter must be in [0, 0.5)")
        return settings

    @classmethod
    def load(cls, path: Union[str, Path, None] = None) -> "CorruptionSettings":
        """Read configs/corruption.yaml (or `path`)."""
        return cls.from_dict(load_yaml(path or CONFIG_DIR / "corruption.yaml"))

    def scene_profile(self) -> DegradeProfile:
        """The profile for a whole tabletop scene (02b), which draws its own occluders and glare
        per card and tilts its own camera (keeping the labels in step), so random_degrade must
        not add them again."""
        return replace(self.profile, tilt_probability=0.0, occluder_probability=0.0,
                       glare_probability=0.0)


def sweep_levels(benchmark_cfg: Dict[str, Any]) -> Dict[str, List[float]]:
    """apply_sweep kind -> its levels, from a loaded benchmark.yaml."""
    sweeps = benchmark_cfg["corruption_sweeps"]
    return {kind: list(sweeps[key]) for kind, key in SWEEP_CONFIG_KEYS.items() if key in sweeps}


# ==============================================================================
# Channel helpers
# ==============================================================================
def _check(image: np.ndarray) -> None:
    if image.dtype != np.uint8 or image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (1, 3, 4)):
        raise ValueError(f"Expected a uint8 grayscale, BGR or BGRA image, got {image.dtype} {image.shape}")


def _split_alpha(image: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """(colour channels, alpha or None)."""
    _check(image)
    if image.ndim == 3 and image.shape[2] == 4:
        return image[:, :, :3], image[:, :, 3]
    return image, None


def _merge_alpha(color: np.ndarray, alpha: Optional[np.ndarray]) -> np.ndarray:
    return color if alpha is None else np.dstack([color, alpha])


def _to_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(image, 0, 255).astype(np.uint8)


def _channels(image: np.ndarray) -> int:
    return 1 if image.ndim == 2 else image.shape[2]


# ==============================================================================
# Corruptor
# ==============================================================================
class Corruptor:
    """Applies corruptions to images, drawing random choices from one seeded generator.

    Args:
        seed: an int or str seed, an existing random.Random to share (its stream continues
            here), or None for an unseeded generator.
    """

    def __init__(self, seed: Union[int, str, random.Random, None] = None) -> None:
        self.rng = seed if isinstance(seed, random.Random) else random.Random(seed)

    # --- Sampling -----------------------------------------------------------------------------
    def sample(self, value: Value) -> float:
        """`value` itself, or a uniform draw from a (low, high) range."""
        if isinstance(value, (tuple, list)):
            return self.rng.uniform(float(value[0]), float(value[1]))
        return float(value)

    def sample_int(self, value: Union[int, Tuple[int, int]]) -> int:
        """`value` itself, or a uniform integer draw from an inclusive (low, high) range."""
        if isinstance(value, (tuple, list)):
            return self.rng.randint(int(value[0]), int(value[1]))
        return int(value)

    def _np_rng(self) -> np.random.Generator:
        return np.random.default_rng(self.rng.randrange(2**32))

    # --- Lighting -----------------------------------------------------------------------------
    def brightness_contrast(self, image: np.ndarray, contrast: Value = 1.0,
                            brightness: Value = 0.0) -> np.ndarray:
        """pixel * contrast + brightness."""
        color, alpha = _split_alpha(image)
        c, b = self.sample(contrast), self.sample(brightness)
        return _merge_alpha(_to_uint8(color.astype(np.float32) * c + b), alpha)

    def uneven_lighting(self, image: np.ndarray, gain: Value = 1.0, slope_x: Value = 0.0,
                        slope_y: Value = 0.0) -> np.ndarray:
        """Multiply by a lighting field: `gain` at the centre, changing linearly by `slope_x` /
        `slope_y` toward the right / bottom edge (and by minus that toward the left / top)."""
        color, alpha = _split_alpha(image)
        h, w = color.shape[:2]
        g, sx, sy = self.sample(gain), self.sample(slope_x), self.sample(slope_y)
        x = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
        y = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
        light = np.maximum(g + x * sx + y * sy, 0.0)
        if color.ndim == 3:
            light = light[..., None]
        return _merge_alpha(_to_uint8(color.astype(np.float32) * light), alpha)

    def white_balance(self, image: np.ndarray, gains: Sequence[Value] = (1.0, 1.0, 1.0)) -> np.ndarray:
        """Per-channel (B, G, R) gains: a colour cast from warm or cool light. No-op on grayscale."""
        color, alpha = _split_alpha(image)
        if _channels(color) != 3:
            return image.copy()
        balance = np.array([self.sample(g) for g in gains], np.float32)
        return _merge_alpha(_to_uint8(color.astype(np.float32) * balance), alpha)

    def shadow(self, image: np.ndarray, strength: Value = 0.4, coverage: Value = (0.2, 0.6),
               kind: Optional[OcclusionKind] = None) -> np.ndarray:
        """A soft cast shadow (a hand, a phone, the player's head) darkening part of the image.

        `strength` is how much light the shadow's core removes; `coverage` the fraction of the
        image it falls on, with a blurred edge.
        """
        color, alpha = _split_alpha(image)
        h, w = color.shape[:2]
        s = self.sample(strength)
        mask = self.occlusion_mask((h, w), coverage, kind).astype(np.float32) / 255.0
        mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, 0.08 * max(h, w)))
        shade = 1.0 - s * mask
        if color.ndim == 3:
            shade = shade[..., None]
        return _merge_alpha(_to_uint8(color.astype(np.float32) * shade), alpha)

    def glare(self, image: np.ndarray, opacity: Value = (0.25, 0.65)) -> np.ndarray:
        """A soft bright streak, like light reflecting off a sleeve or foil.

        `opacity` is how far the streak's core is pushed toward white (0 = none, 1 = white).
        """
        color, alpha = _split_alpha(image)
        h, w = color.shape[:2]
        streak = np.zeros((h, w), np.float32)
        p1 = (self.rng.randint(-w // 2, w), self.rng.randint(-h // 2, h))
        p2 = (self.rng.randint(0, int(w * 1.5)), self.rng.randint(0, int(h * 1.5)))
        cv2.line(streak, p1, p2, 1.0, thickness=self.rng.randint(max(3, w // 6), max(6, w // 2)))
        streak = cv2.GaussianBlur(streak, (0, 0), sigmaX=max(2, w // 10))
        streak *= self.sample(opacity)
        if color.ndim == 3:
            streak = streak[..., None]
        out = color.astype(np.float32)
        return _merge_alpha(_to_uint8(out + (255.0 - out) * streak), alpha)

    # --- Optics and resolution ----------------------------------------------------------------
    def low_resolution(self, image: np.ndarray, scale: Value = 0.5) -> np.ndarray:
        """Downscale by `scale` and back up to the original size: a lower-resolution camera, or
        a card far from it."""
        h, w = image.shape[:2]
        f = self.sample(scale)
        if f >= 1.0:
            return image.copy()
        small = cv2.resize(image, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    def gaussian_blur(self, image: np.ndarray, sigma: Optional[Value] = None,
                      kernel: Optional[int] = None) -> np.ndarray:
        """Defocus blur, by `sigma` (px) or by an odd `kernel` size (OpenCV derives sigma).
        0 for either leaves the image unchanged."""
        if (sigma is None) == (kernel is None):
            raise ValueError("Give exactly one of sigma or kernel")
        if kernel is not None:
            k = int(kernel)
            if k <= 1:
                return image.copy()
            if k % 2 == 0:
                raise ValueError(f"Blur kernel must be odd, got {k}")
            return cv2.GaussianBlur(image, (k, k), 0)
        s = self.sample(sigma)
        return image.copy() if s <= 0 else cv2.GaussianBlur(image, (0, 0), s)

    def motion_blur(self, image: np.ndarray, length: int = 5, angle: Value = 0.0) -> np.ndarray:
        """Linear blur `length` px long at `angle` degrees (0 = horizontal): a moving camera or card."""
        k = int(length)
        if k <= 1:
            return image.copy()
        a = math.radians(self.sample(angle))
        kernel = np.zeros((k, k), np.float32)
        c, r = (k - 1) / 2, (k - 1) / 2
        p1 = (round(c - r * math.cos(a)), round(c - r * math.sin(a)))
        p2 = (round(c + r * math.cos(a)), round(c + r * math.sin(a)))
        cv2.line(kernel, p1, p2, 1.0)
        return cv2.filter2D(image, -1, kernel / kernel.sum())

    # --- Sensor -------------------------------------------------------------------------------
    def noise(self, image: np.ndarray, sigma: Value = 5.0) -> np.ndarray:
        """Additive Gaussian sensor noise with standard deviation `sigma` (0-255 scale)."""
        color, alpha = _split_alpha(image)
        np_rng = self._np_rng()
        s = self.sample(sigma)
        if s <= 0:
            return image.copy()
        return _merge_alpha(_to_uint8(color.astype(np.float32) + np_rng.normal(0, s, color.shape)), alpha)

    def jpeg(self, image: np.ndarray, quality: Union[int, Tuple[int, int]] = 75) -> np.ndarray:
        """Round-trip through JPEG at `quality` (0-100): blocking and ringing artefacts."""
        color, alpha = _split_alpha(image)
        q = self.sample_int(quality)
        ok, encoded = cv2.imencode(".jpg", color, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            return image.copy()
        flag = cv2.IMREAD_GRAYSCALE if _channels(color) == 1 else cv2.IMREAD_COLOR
        decoded = cv2.imdecode(encoded, flag).reshape(color.shape)
        return _merge_alpha(decoded, alpha)

    # --- Geometry and covering ----------------------------------------------------------------
    def tilt_corners(self, size: Tuple[int, int], degrees: Value, axis: Value = (0.0, 180.0),
                     focal: float = 1.5) -> np.ndarray:
        """Where an image's corners [TL, TR, BR, BL] land when its plane is turned `degrees` away
        from the camera, about an in-plane axis at `axis` degrees (0 = horizontal: top and
        bottom edges change length).

        The camera sits `focal` x the long side away, on the image's centre line. The tilted
        image is centred in the original (width, height) and shrunk only if it would not fit.
        """
        w, h = size
        theta, phi = math.radians(self.sample(degrees)), math.radians(self.sample(axis))
        corners = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0],
                            [w / 2, h / 2, 0], [-w / 2, h / 2, 0]], np.float64)
        rotation = cv2.Rodrigues(np.array([math.cos(phi), math.sin(phi), 0.0]) * theta)[0]
        points = corners @ rotation.T
        f = focal * max(w, h)
        projected = points[:, :2] * (f / (f + points[:, 2]))[:, None]
        lo, hi = projected.min(axis=0), projected.max(axis=0)
        scale = min(1.0, w / (hi[0] - lo[0]), h / (hi[1] - lo[1]))
        return ((projected - (lo + hi) / 2) * scale + (w / 2, h / 2)).astype(np.float32)

    def perspective_tilt(self, image: np.ndarray, degrees: Value, axis: Value = (0.0, 180.0),
                         rectify: bool = True, focal: float = 1.5,
                         border: Union[int, Tuple[int, ...]] = 0) -> np.ndarray:
        """View the image from a camera tilted `degrees` off its normal (see tilt_corners).

        rectify=True warps the tilted view back to the original rectangle, as a detector's
        rectification would: the card's shape is restored, but the far side keeps the detail
        it lost to foreshortening. rectify=False returns the tilted view itself, on `border`.
        """
        h, w = image.shape[:2]
        src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
        dst = self.tilt_corners((w, h), degrees, axis, focal)
        matrix = cv2.getPerspectiveTransform(src, dst)
        tilted = cv2.warpPerspective(image, matrix, (w, h), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=border)
        if not rectify:
            return tilted
        return cv2.warpPerspective(tilted, matrix, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REPLICATE)

    def occlusion_mask(self, size_hw: Tuple[int, int], ratio: Value,
                       kind: Optional[OcclusionKind] = None) -> np.ndarray:
        """A uint8 mask (255 = covered) covering `ratio` of a (height, width) image.

        kind (random if None):
          edge   - a straight cut in from one side, slightly angled: a card lying on top
          corner - a diagonal cut across one corner: a card overlapping a corner
          blob   - an ellipse on or near the image: a finger, die or token
        """
        h, w = size_hw
        r = min(max(self.sample(ratio), 0.0), 1.0)
        kind = kind or self.rng.choice(OCCLUSION_KINDS)
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        xs, ys = xs / max(w - 1, 1), ys / max(h - 1, 1)  # normalised 0..1, so cuts suit any aspect

        if kind == "edge":
            # Score = distance in from the chosen side, along a direction tilted up to 20 degrees
            base = self.rng.choice((0.0, 90.0, 180.0, 270.0))
            a = math.radians(base + self.rng.uniform(-20.0, 20.0))
            score = (xs - 0.5) * math.cos(a) + (ys - 0.5) * math.sin(a)
        elif kind == "corner":
            cx, cy = self.rng.choice(((0, 0), (1, 0), (1, 1), (0, 1)))
            a = math.atan2(0.5 - cy, 0.5 - cx) + math.radians(self.rng.uniform(-15.0, 15.0))
            score = (xs - cx) * math.cos(a) + (ys - cy) * math.sin(a)
        elif kind == "blob":
            # Centred anywhere from the middle to just past an edge; elongated and rotated
            cx, cy = self.rng.uniform(-0.1, 1.1), self.rng.uniform(-0.1, 1.1)
            a = self.rng.uniform(0.0, math.pi)
            stretch = self.rng.uniform(1.0, 3.0)
            u = (xs - cx) * math.cos(a) + (ys - cy) * math.sin(a)
            v = -(xs - cx) * math.sin(a) + (ys - cy) * math.cos(a)
            score = u * u + (v * stretch) ** 2
        else:
            raise ValueError(f"Unknown occlusion kind {kind!r}; expected one of {OCCLUSION_KINDS}")

        mask = np.zeros((h, w), np.uint8)
        count = int(round(r * h * w))
        if count > 0:
            # The `count` lowest-scoring pixels: exactly `ratio` of the image is covered
            flat = score.ravel()
            covered = np.argpartition(flat, count - 1)[:count] if count < flat.size else slice(None)
            mask.ravel()[covered] = 255
        return mask

    def occlusion(self, image: np.ndarray, ratio: Value, kind: Optional[OcclusionKind] = None,
                  fill: OcclusionFill = "black") -> np.ndarray:
        """Cover `ratio` of the image (see occlusion_mask for the shapes).

        fill:
          "black"  - zeros, as detection.occlusion.mask_overlapping_cards blanks the parts of a
                     crop that another detected card lies on
          "solid"  - a shaded, slightly noisy object colour (skin, die, token, sleeve)
          an image - pasted under the mask, resized to fit: e.g. another card's scan
        """
        color, alpha = _split_alpha(image)
        mask = self.occlusion_mask(color.shape[:2], ratio, kind)
        out = color.copy()
        if isinstance(fill, str) and fill == "black":
            out[mask > 0] = 0
            return _merge_alpha(out, alpha)

        h, w = color.shape[:2]
        if isinstance(fill, np.ndarray):
            cover = cv2.resize(_split_alpha(fill)[0], (w, h), interpolation=cv2.INTER_AREA)
            if _channels(cover) != _channels(color):
                code = cv2.COLOR_GRAY2BGR if _channels(color) == 3 else cv2.COLOR_BGR2GRAY
                cover = cv2.cvtColor(cover, code)
            cover = cover.reshape(color.shape).astype(np.float32)
        elif fill == "solid":
            rgb = np.array(self.rng.choice(SOLID_FILLS), np.float32) * self.rng.uniform(0.85, 1.1)
            base = rgb if _channels(color) == 3 else np.float32(rgb.mean())
            # Lit brighter toward the object's middle, with a little surface texture
            depth = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
            shade = 0.75 + 0.35 * np.clip(depth / (depth.max() + 1e-6), 0, 1)
            if color.ndim == 3:
                shade = shade[..., None]
            cover = base * shade + self._np_rng().normal(0, 5.0, color.shape)
        else:
            raise ValueError(f"Unknown occlusion fill {fill!r}")

        # A one-pixel anti-aliased edge, as a real object's outline would have
        soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (3, 3), 0)
        if color.ndim == 3:
            soft = soft[..., None]
        blended = cover * soft + color.astype(np.float32) * (1.0 - soft)
        return _merge_alpha(_to_uint8(blended), alpha)

    def sleeve_rim(self, image: np.ndarray, quad: np.ndarray, scale: Value = (1.025, 1.05),
                   opacity: Value = (0.6, 1.0)) -> np.ndarray:
        """Draw a sleeve's coloured rim around the card at `quad` (4 x 2 corners): the card's
        outline grown by `scale` about its centre, in a random SLEEVE_COLORS colour. Paste the
        card over it afterwards; only the rim outside the card stays visible."""
        color, alpha = _split_alpha(image)
        quad = np.asarray(quad, np.float32)
        center = quad.mean(axis=0)
        rim = np.round((quad - center) * self.sample(scale) + center).astype(np.int32)
        mask = np.zeros(color.shape[:2], np.float32)
        cv2.fillConvexPoly(mask, rim, 1.0, cv2.LINE_AA)
        sleeve = np.array(self.rng.choice(SLEEVE_COLORS), np.float32)
        if _channels(color) == 1:
            sleeve = np.float32(sleeve.mean())
        mask *= self.sample(opacity)
        if color.ndim == 3:
            mask = mask[..., None]
        out = color.astype(np.float32) * (1 - mask) + sleeve * mask
        return _merge_alpha(_to_uint8(out), alpha)

    # --- Pipelines ----------------------------------------------------------------------------
    def random_degrade(self, image: np.ndarray, profile: Optional[DegradeProfile] = None,
                       applied: Optional[List[str]] = None) -> np.ndarray:
        """A random mix of corruptions, in the order they happen to a real photo: things in the
        scene (tilt, covering, shadow, glare), then lighting, then the camera's optics and sensor.

        Pass a list as `applied` to have the optional corruptions that were drawn appended to it
        (lighting, white balance and noise are always applied and not listed).
        """
        p, rng = profile or DegradeProfile(), self.rng
        h, w = image.shape[:2]
        out = image
        log = applied if applied is not None else []

        if p.tilt_probability > 0 and rng.random() < p.tilt_probability:
            out = self.perspective_tilt(out, p.tilt_degrees)
            log.append("tilt")
        if p.occluder_probability > 0 and rng.random() < p.occluder_probability:
            fill = rng.choice(("black", "solid"))
            out = self.occlusion(out, (0.0, p.max_covered_fraction), fill=fill)
            log.append(f"occlusion_{fill}")
        if p.shadow_probability > 0 and rng.random() < p.shadow_probability:
            out = self.shadow(out, p.shadow_strength)
            log.append("shadow")
        if p.glare_probability > 0 and rng.random() < p.glare_probability:
            out = self.glare(out, p.glare_opacity)
            log.append("glare")

        slope = (-p.lighting_slope, p.lighting_slope)
        out = self.uneven_lighting(out, p.lighting_gain, slope, slope)
        balance = (1.0 - p.white_balance, 1.0 + p.white_balance)
        out = self.white_balance(out, (balance, balance, balance))

        if rng.random() < p.low_resolution_probability:
            out = self.low_resolution(out, p.low_resolution_scale)
            log.append("low_resolution")
        if rng.random() < p.blur_probability:
            out = self.gaussian_blur(out, sigma=self.sample(p.blur_sigma) * max(w, h) / 640)
            log.append("blur")
        if rng.random() < p.motion_blur_probability:
            length = rng.choice(p.motion_blur_lengths)
            out = self.motion_blur(out, length, 0.0 if rng.random() < 0.5 else 90.0)
            log.append("motion_blur")

        out = self.noise(out, p.noise_sigma)
        if rng.random() < p.jpeg_probability:
            out = self.jpeg(out, p.jpeg_quality)
            log.append("jpeg")
        return out

    def apply_sweep(self, image: np.ndarray, kind: str, level: float, **kwargs: Any) -> np.ndarray:
        """One corruption at one benchmark sweep level (see sweep_levels / benchmark.yaml).

        kind: "blur" (kernel size), "tilt" (degrees), "glare" (opacity) or "occlusion"
        (covered fraction). Level 0 returns an unchanged copy. Extra keyword arguments go to
        the corruption's method (e.g. fill="solid" for occlusion).
        """
        if kind not in SWEEP_CONFIG_KEYS:
            raise ValueError(f"Unknown sweep {kind!r}; expected one of {tuple(SWEEP_CONFIG_KEYS)}")
        if level == 0:
            return image.copy()
        if kind == "blur":
            return self.gaussian_blur(image, kernel=int(level), **kwargs)
        if kind == "tilt":
            return self.perspective_tilt(image, float(level), **kwargs)
        if kind == "glare":
            return self.glare(image, float(level), **kwargs)
        return self.occlusion(image, float(level), **kwargs)
```

### `src/utils/db.py`

```python
"""Read-only, in-memory bridge between data/lorcana_cards.db and the rest of the pipeline."""
from __future__ import annotations

if __name__ == "__main__":  # library module: import it, don't run it
    raise SystemExit("src/utils/db.py is a library module and can't be run on its own. "
                     "Import it (from src.utils.db import ...) or run a script in scripts/.")

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from src.utils.config import ROOT_DIR, get_config

DB_PATH = get_config().path("database", "sqlite_path")


@dataclass(frozen=True)
class CardRecord:
    """Immutable record for a single card row in SQLite."""

    id: int  # LorcanaJSON's card id
    simple_name: str  # lowercase name + version, e.g. "ariel on human legs"
    image_path: str  # reference image relative to the project root, e.g. "data/images/set1/1_<hash>.jpg"


class CardDatabase:
    """Read-only, in-memory cached accessor for `data/lorcana_cards.db`.

    Loads the entire `cards` table into memory at initialization so high-FPS
    benchmark loops can resolve ids, names and image paths in O(1) time
    without disk I/O or SQLite thread-locking overhead.
    """

    def __init__(self, sqlite_path: str | Path = DB_PATH, project_root: Path = ROOT_DIR) -> None:
        self.sqlite_path = Path(sqlite_path)
        if not self.sqlite_path.exists():
            raise FileNotFoundError(
                f"SQLite catalog database not found at '{self.sqlite_path}'. "
                "Run `python scripts/01_ingest_catalog.py` first."
            )

        self.project_root = project_root
        self._records_by_id: Dict[int, CardRecord] = {}
        # Reprints and enchanted versions share a simple_name, so each name maps to every printing
        self._records_by_name: Dict[str, List[CardRecord]] = {}
        self._ordered_records: List[CardRecord] = []

        self._load_all()

    def _load_all(self) -> None:
        """Read all rows from the `cards` table in deterministic primary-key order."""
        # mode=ro opens the file read-only, so nothing in the pipeline can modify the catalog
        uri = f"file:{self.sqlite_path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        try:
            rows = conn.execute("SELECT id, simple_name, image_path FROM cards ORDER BY id ASC")
            for card_id, simple_name, image_path in rows:
                record = CardRecord(id=int(card_id), simple_name=simple_name.strip(),
                                    image_path=image_path.strip())
                self._records_by_id[record.id] = record
                self._records_by_name.setdefault(record.simple_name, []).append(record)
                self._ordered_records.append(record)
        finally:
            # sqlite3's context manager only commits; it never closes the connection
            conn.close()

    def __len__(self) -> int:
        return len(self._ordered_records)

    def get_by_id(self, card_id: int) -> Optional[CardRecord]:
        """Resolve a single SQLite primary key (or Faiss/FLANN row ID) to its CardRecord."""
        return self._records_by_id.get(int(card_id))

    def get_many_by_ids(self, card_ids: Iterable[int]) -> List[CardRecord]:
        """Resolve an ordered sequence of predicted IDs (e.g., Top-5 candidates), skipping unknown ones."""
        return [rec for cid in card_ids if (rec := self._records_by_id.get(int(cid))) is not None]

    def get_by_name(self, simple_name: str) -> List[CardRecord]:
        """Every printing with this exact simple_name, lowest id (first printing) first."""
        return list(self._records_by_name.get(simple_name.strip().lower(), []))

    def names(self) -> List[str]:
        """Every distinct simple_name, in order of first printing."""
        return list(self._records_by_name)

    def all_records(self) -> List[CardRecord]:
        """Return all cards sorted by ascending primary key `id`."""
        return list(self._ordered_records)

    def resolve_image_path(self, record: CardRecord) -> Path:
        """Return an absolute Path to the local reference card image."""
        img_path = Path(record.image_path)
        return img_path if img_path.is_absolute() else self.project_root / img_path
```

### `src/utils/device.py`

```python
"""PyTorch compute device selection, synchronization, memory cleanup & hardware logging.

Every module that runs PyTorch asks get_device() where to run, so the same code uses CUDA on
Windows, the Apple Silicon GPU (MPS) on a Mac, and the CPU anywhere else.
"""
from __future__ import annotations

if __name__ == "__main__":  # library module: import it, don't run it
    raise SystemExit("src/utils/device.py is a library module and can't be run on its own. "
                     "Import it (from src.utils.device import ...) or run a script in scripts/.")

import contextlib
import gc
import os
import platform
import warnings
from typing import Any, ContextManager

import psutil

# Also set in src/__init__.py, which normally runs first; repeated here in case this module is
# loaded on its own. It only takes effect if torch has not been imported yet.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch  # noqa: E402  (must follow the environment variable above)


def get_device(preferred: str | None = None) -> torch.device:
    """
    Resolves the active PyTorch compute device.

    Priority when preferred is None or 'auto': CUDA -> MPS -> CPU.
    """
    if preferred and preferred.lower() != "auto":
        req = preferred.lower()
        if req.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"Requested device '{preferred}', but CUDA is not available.")
        if req == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("Requested device 'mps', but Apple MPS is not available.")
        device = torch.device(req)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    if device.type == "mps" and not mps_fallback_enabled():
        warnings.warn(
            "Using Apple MPS without PYTORCH_ENABLE_MPS_FALLBACK=1: an op with no MPS kernel will "
            "raise instead of running on the CPU. It must be set before torch is first imported.",
            RuntimeWarning,
            stacklevel=2,
        )
    return device


def mps_fallback_enabled() -> bool:
    """True if ops missing an MPS kernel fall back to the CPU (PYTORCH_ENABLE_MPS_FALLBACK=1)."""
    return os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") not in ("", "0")


def supports_fp16(device: torch.device | str) -> bool:
    """Whether half-precision inference is used on this device. Only CUDA: MPS and CPU run FP32
    (benchmark.yaml's runtime.use_fp16 falls back to FP32 there)."""
    dev = torch.device(device) if isinstance(device, str) else device
    return dev.type == "cuda"


def autocast(device: torch.device | str, use_fp16: bool) -> ContextManager:
    """FP16 autocast on devices that support it, otherwise a no-op (full FP32)."""
    dev = torch.device(device) if isinstance(device, str) else device
    if use_fp16 and supports_fp16(dev):
        return torch.autocast(device_type=dev.type, dtype=torch.float16)
    return contextlib.nullcontext()


def sync_device(device: torch.device | str | None = None) -> None:
    """
    Blocks until all queued GPU operations finish.
    Call immediately before starting and stopping benchmark timers.
    """
    if device is None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.synchronize()
        return

    dev = torch.device(device) if isinstance(device, str) else device
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def clear_memory(device: torch.device | str | None = None) -> None:
    """Runs Python GC and clears GPU allocator cache between model benchmarks."""
    gc.collect()
    if device is not None:
        dev_type = torch.device(device).type
    elif torch.cuda.is_available():
        dev_type = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        # Same CUDA -> MPS -> CPU order as get_device/sync_device, so a Mac frees its GPU cache too
        dev_type = "mps"
    else:
        dev_type = "cpu"
    if dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    elif dev_type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def get_hardware_info(device: torch.device | None = None) -> dict[str, Any]:
    """Returns a serializable dictionary of host and GPU specs for benchmark logs."""
    active_device = device or get_device()
    info: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "active_device": str(active_device),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        "mps_fallback": mps_fallback_enabled(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 1),
    }

    if active_device.type == "cuda" and torch.cuda.is_available():
        idx = active_device.index if active_device.index is not None else 0
        props = torch.cuda.get_device_properties(idx)
        info.update(
            {
                "cuda_version": torch.version.cuda,
                "gpu_name": props.name,
                "vram_total_gb": round(props.total_memory / (1024**3), 2),
            }
        )
    elif active_device.type == "mps":
        # Apple Silicon shares system memory with the GPU, so there is no separate VRAM figure
        info.update({"gpu_name": "Apple Silicon GPU (MPS)", "macos_version": platform.mac_ver()[0]})

    return info
```

### `src/utils/timer.py`

```python
"""Stage-wise latency profiler (milliseconds) for the benchmark harness.

    timer = StageTimer(devices=[identifier.device])
    with timer.stage("detect"):
        cards = detector.detect_and_rectify(frame)
    with timer.stage("identify") as t:
        result = identifier.identify(cards[0].rectified_crop)
    print(t.ms, timer.summary())

GPU work is queued, not finished, when a PyTorch call returns. Each stage therefore calls
sync_device() for every device it was given just before starting and just before stopping its
clock, so the time covers the GPU work too. Give no devices for CPU-only stages: they need no
sync, and syncing an idle GPU would only add noise.
"""
from __future__ import annotations

if __name__ == "__main__":  # library module: import it, don't run it
    raise SystemExit("src/utils/timer.py is a library module and can't be run on its own. "
                     "Import it (from src.utils.timer import ...) or run a script in scripts/.")

import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional

import numpy as np

from src.utils.device import sync_device


@dataclass
class StageTime:
    """One timed span. `ms` is filled in when its `with` block exits."""

    name: str
    ms: float = float("nan")


def latency_stats(samples_ms: Iterable[float]) -> Dict[str, float]:
    """count, mean, median, p95, min, max and fps (1000 / median) of a list of times in ms."""
    values = np.asarray([v for v in samples_ms if v == v], dtype=np.float64)  # drop NaN
    if values.size == 0:
        return {"count": 0, "mean_ms": float("nan"), "median_ms": float("nan"),
                "p95_ms": float("nan"), "min_ms": float("nan"), "max_ms": float("nan"),
                "fps": float("nan")}
    median = float(np.median(values))
    return {
        "count": int(values.size),
        "mean_ms": float(values.mean()),
        "median_ms": median,
        "p95_ms": float(np.percentile(values, 95)),
        "min_ms": float(values.min()),
        "max_ms": float(values.max()),
        "fps": 1000.0 / median if median > 0 else float("inf"),
    }


class StageTimer:
    """Times named stages and keeps every sample, so medians and p95s can be reported.

    Args:
        devices: PyTorch devices (or "cuda" / "mps" strings) whose queued work belongs to the
            timed stages. Duplicates and CPU devices are dropped. None or empty: no sync.
        enabled: False turns stage() into a no-op that records nothing (for warm-up passes).
    """

    def __init__(self, devices: Optional[Iterable] = None, enabled: bool = True) -> None:
        self.devices = self._gpu_devices(devices or [])
        self.enabled = enabled
        self.samples: Dict[str, List[float]] = {}

    @staticmethod
    def _gpu_devices(devices: Iterable) -> list:
        seen, out = set(), []
        for dev in devices:
            if dev is None:
                continue
            key = str(dev)
            if key.startswith("cpu") or key in seen:
                continue
            seen.add(key)
            out.append(dev)
        return out

    def sync(self) -> None:
        """Wait for every GPU this timer covers to finish its queued work."""
        for dev in self.devices:
            sync_device(dev)

    @contextmanager
    def stage(self, name: str) -> Iterator[StageTime]:
        """Time the `with` block as one sample of `name`. Yields a StageTime whose `ms` is set on exit."""
        span = StageTime(name)
        if not self.enabled:
            yield span
            return
        self.sync()
        start = time.perf_counter_ns()
        try:
            yield span
        finally:
            self.sync()
            span.ms = (time.perf_counter_ns() - start) / 1e6
            self.samples.setdefault(name, []).append(span.ms)

    def last(self, name: str) -> float:
        """The most recent sample of `name` in ms (NaN if it was never timed)."""
        values = self.samples.get(name)
        return values[-1] if values else float("nan")

    def summary(self) -> Dict[str, Dict[str, float]]:
        """latency_stats() for every stage timed so far."""
        return {name: latency_stats(values) for name, values in self.samples.items()}

    def reset(self) -> None:
        self.samples.clear()
```

### `tests/conftest.py`

```python
"""Shared pytest fixtures: an isolated paths.yaml, synthetic card crops and a temporary catalog."""
from __future__ import annotations

# Import the package before anything imports torch or faiss: src/__init__.py sets
# PYTORCH_ENABLE_MPS_FALLBACK, which PyTorch only reads when it is first imported, and on macOS
# links faiss's OpenMP runtime to torch's, which must happen before faiss loads.
import src  # noqa: F401  (keep above every other project / third-party import)

# isort: split

import json  # noqa: E402
import sqlite3  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Callable, List, Tuple  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from src.identification.base import IdentificationResult  # noqa: E402
from src.utils.config import load_project_config  # noqa: E402
from src.utils.db import CardDatabase, CardRecord  # noqa: E402

CFG = load_project_config()
RECT = CFG.camera["rectification"]
# Synthetic cards are drawn at the rectified size, exactly what detectors hand identifiers
CARD_W, CARD_H = int(RECT["target_width"]), int(RECT["target_height"])  # 360 x 503

# (id, simple_name, filename): simple_name is lowercase name + version, as LorcanaJSON's simpleName
SAMPLE_CARDS = [
    (101, "mickey mouse brave little tailor", "101.png"),
    (102, "elsa spirit of winter", "102.png"),
    (103, "maleficent monstrous dragon", "103.png"),
]


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--model", default=None,
        help="YOLO-OBB weights for tests/test_yolo_detector.py: a path (models/best_continue.pt) "
             "or a name in models/ (best_continue.pt, best_continue). Default: paths.yaml's "
             "models.yolo_obb_weights (models/best.pt)")


def _box_px(box: list[float]) -> tuple[int, int, int, int]:
    """camera.yaml's normalized [x_min, y_min, x_max, y_max] -> pixel corners on the card."""
    x0, y0, x1, y1 = box
    return int(x0 * CARD_W), int(y0 * CARD_H), int(x1 * CARD_W), int(y1 * CARD_H)


def _make_synthetic_card(seed: int, label: str) -> np.ndarray:
    """A deterministic upright BGR card at the rectified size, with distinct art and text.

    The name banner and collector number sit inside camera.yaml's title_box and
    collector_id_box, so OCR crop tests read them from the regions real cards use.
    """
    rng = np.random.default_rng(seed)
    img = np.full((CARD_H, CARD_W, 3), 240, dtype=np.uint8)

    # Art frame filled with random blocks: distinct keypoints, hashes and embeddings per seed
    art = (20, 20, CARD_W - 20, int(CARD_H * 0.50))
    cv2.rectangle(img, art[:2], art[2:], (40, 40, 40), 2)
    for _ in range(15):
        x1 = int(rng.integers(art[0] + 5, art[2] - 40))
        y1 = int(rng.integers(art[1] + 5, art[3] - 30))
        x2, y2 = x1 + int(rng.integers(15, 35)), y1 + int(rng.integers(15, 25))
        color = tuple(int(c) for c in rng.integers(20, 200, size=3))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)

    # Name banner inside title_box
    x0, y0, x1, y1 = _box_px(CFG.camera["ocr_regions"]["title_box"])
    cv2.rectangle(img, (x0, y0), (x1, y1), (220, 220, 220), -1)
    cv2.putText(img, label, (x0 + 10, (y0 + y1) // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                (15, 15, 15), 2)

    # Collector number inside collector_id_box (bottom-left)
    x0, y0, _, y1 = _box_px(CFG.camera["ocr_regions"]["collector_id_box"])
    cv2.putText(img, f"{seed:03d}/204 EN 1", (x0 + 5, (y0 + y1) // 2 + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (20, 20, 20), 1)
    return img


@pytest.fixture
def mock_paths(tmp_path: Path) -> dict:
    """paths.yaml with every data location redirected into pytest's tmp_path.

    Same keys as configs/paths.yaml, so it drops into any identifier's paths_cfg. Index
    entries stay bare filenames, resolved inside database.indices_dir as in production.
    """
    images_dir = tmp_path / "images"
    indices_dir = tmp_path / "indices"
    dinov3_dir = tmp_path / "models" / "dinov3"
    radio_dir = tmp_path / "models" / "radio"
    for d in (images_dir, indices_dir, dinov3_dir, radio_dir):
        d.mkdir(parents=True, exist_ok=True)

    return {
        "database": {
            "raw_catalog_json": str(tmp_path / "allCards.json"),
            "sqlite_path": str(tmp_path / "lorcana_cards.db"),
            "reference_images_dir": str(images_dir),
            "indices_dir": str(indices_dir),
        },
        "indices": dict(CFG.paths["indices"]),  # phash, sift(+_faiss), orb(+_faiss), dinov3, radio
        "models": {
            **CFG.paths["models"],  # RapidOCR .onnx models stay real; OCR needs them
            "yolo_obb_weights": str(tmp_path / "models" / "yolo_obb_best.pt"),
            "dinov3_dir": str(dinov3_dir),
            "radio_dir": str(radio_dir),
        },
        "evaluation": {key: str(tmp_path / "results" / Path(value).name)
                       for key, value in CFG.paths["evaluation"].items()},
    }


@pytest.fixture
def sample_card_crop() -> np.ndarray:
    """A single upright BGR synthetic card crop at the rectified size (360x503)."""
    return _make_synthetic_card(seed=1, label="MICKEY MOUSE")


@pytest.fixture
def sample_gray_crop(sample_card_crop: np.ndarray) -> np.ndarray:
    """Grayscale version of sample_card_crop."""
    return cv2.cvtColor(sample_card_crop, cv2.COLOR_BGR2GRAY)


@pytest.fixture
def temp_db(mock_paths: dict, tmp_path: Path) -> CardDatabase:
    """A temporary lorcana_cards.db seeded with SAMPLE_CARDS and their reference images.

    Uses the same `cards` schema as scripts/01_ingest_catalog.py. image_path is relative to
    the project root (here tmp_path), as in the real catalog.
    """
    db_path = Path(mock_paths["database"]["sqlite_path"])
    images_dir = Path(mock_paths["database"]["reference_images_dir"])

    conn = sqlite3.connect(db_path)
    try:
        # Keep in sync with init_schema() in scripts/01_ingest_catalog.py
        conn.execute(
            """
            CREATE TABLE cards (
                id INTEGER PRIMARY KEY,
                simple_name TEXT NOT NULL,
                image_path TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX idx_cards_simple_name ON cards(simple_name)")
        for card_id, simple_name, filename in SAMPLE_CARDS:
            img = _make_synthetic_card(seed=card_id, label=simple_name.upper())
            image_file = images_dir / filename
            assert cv2.imwrite(str(image_file), img), f"could not write {image_file}"
            conn.execute(
                "INSERT INTO cards (id, simple_name, image_path) VALUES (?, ?, ?)",
                (card_id, simple_name, image_file.relative_to(tmp_path).as_posix()),
            )
        conn.commit()
    finally:
        conn.close()

    # CardDatabase reads everything into memory and closes its connection, so no teardown
    return CardDatabase(db_path, project_root=tmp_path)


# ==============================================================================
# The real catalog and reference scans (identifier tests; skipped where not built)
# ==============================================================================

N_REFERENCE_SAMPLES = 12  # reference scans the identifier tests query, spread over the catalog


@pytest.fixture(scope="session")
def real_db() -> CardDatabase:
    """The real catalog (data/lorcana_cards.db); skips if scripts/01 hasn't built it."""
    path = CFG.path("database", "sqlite_path")
    if not path.is_file():
        pytest.skip(f"{path.name} not built (run scripts/01_ingest_catalog.py)")
    return CardDatabase(path, project_root=CFG.root_dir)


@pytest.fixture(scope="session")
def reference_samples(real_db: CardDatabase) -> List[Tuple[CardRecord, np.ndarray]]:
    """N_REFERENCE_SAMPLES non-location reference scans, evenly spaced through the catalog, each
    resized to the rectified size exactly as scripts/02a_build_indices.py does before indexing.

    Locations are left out: they are scanned sideways, unlike every other card.
    """
    catalog = CFG.path("database", "raw_catalog_json")
    locations = set()
    if catalog.is_file():
        with catalog.open(encoding="utf-8") as f:
            locations = {c["id"] for c in json.load(f)["cards"] if c.get("type") == "Location"}
    records = [r for r in real_db.all_records() if r.id not in locations]
    step = max(1, len(records) // N_REFERENCE_SAMPLES)
    samples = []
    for record in records[::step][:N_REFERENCE_SAMPLES]:
        image = cv2.imread(str(real_db.resolve_image_path(record)), cv2.IMREAD_COLOR)
        if image is None:
            pytest.skip(f"Reference image missing: {record.image_path} (run scripts/01_ingest_catalog.py)")
        samples.append((record, cv2.resize(image, (CARD_W, CARD_H), interpolation=cv2.INTER_AREA)))
    return samples


def _check_result(result: IdentificationResult, db: CardDatabase, top_k: int) -> None:
    """The contract every identifier's output must meet (src/identification/base.py)."""
    assert isinstance(result, IdentificationResult)
    ids, scores = result.predicted_ids, result.scores
    assert len(ids) <= top_k
    assert all(type(i) is int for i in ids), f"ids must be plain ints: {ids}"
    assert len(set(ids)) == len(ids), f"duplicate ids: {ids}"
    assert all(db.get_by_id(i) is not None for i in ids), f"ids not in the catalog: {ids}"
    assert len(scores) == len(ids)
    assert all(type(s) is float and np.isfinite(s) for s in scores), f"scores must be finite floats: {scores}"
    assert all(a >= b for a, b in zip(scores, scores[1:])), f"scores not ranked best first: {scores}"
    confident = result.metadata.get("confident")
    assert type(confident) is bool, f"metadata['confident'] must be a bool, got {confident!r}"
    if not ids:
        assert confident is False, "an empty result can't be confident"


@pytest.fixture(scope="session")
def check_result() -> Callable[[IdentificationResult, CardDatabase, int], None]:
    """check_result(result, db, top_k): asserts the IdentificationResult contract."""
    return _check_result
```

### `tests/test_classical.py`

```python
"""Verify the classical (contour) detector on synthetic frames: light cards on a dark table.

Needs no data or models.

    uv run pytest tests/test_classical.py
"""
from __future__ import annotations

import src  # noqa: F401  (keep above every other project / third-party import)

# isort: split

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from src.detection.classical import ClassicalDetector  # noqa: E402
from src.evaluation.metrics import polygon_iou  # noqa: E402
from src.utils.config import load_project_config  # noqa: E402

CFG = load_project_config()
RECT = CFG.camera["rectification"]
CROP_W, CROP_H = int(RECT["target_width"]), int(RECT["target_height"])
ASPECT = float(RECT["card_aspect_ratio"])

FRAME_W, FRAME_H = 1280, 720


def card_quad(cx: float, cy: float, height: float = 300, angle: float = 0.0,
              aspect: float = ASPECT) -> np.ndarray:
    """Corners of a card-shaped rectangle centred at (cx, cy), rotated by `angle` degrees."""
    return cv2.boxPoints(((cx, cy), (height * aspect, height), angle)).astype(np.float32)


def scene(*quads: np.ndarray, size=(FRAME_W, FRAME_H)) -> np.ndarray:
    frame = np.full((size[1], size[0], 3), 40, np.uint8)
    for q in quads:
        cv2.fillConvexPoly(frame, np.round(q).astype(np.int32), (215, 215, 215))
    return frame


@pytest.fixture(scope="module")
def detector() -> ClassicalDetector:
    return ClassicalDetector(CFG.camera, CFG.benchmark)


@pytest.mark.parametrize("angle", [0.0, 20.0, -35.0])
def test_finds_one_card_and_warps_it_upright(detector, angle) -> None:
    quad = card_quad(640, 360, angle=angle)
    cards = detector.detect_and_rectify(scene(quad))

    assert len(cards) == 1
    card = cards[0]
    assert card.rectified_crop.shape == (CROP_H, CROP_W, 3)
    assert card.quad_points.shape == (4, 2)
    assert polygon_iou(card.quad_points, quad) > 0.9
    # The card's own pixels fill the crop (no table showing)
    assert card.rectified_crop[20:-20, 20:-20].mean() > 180
    assert 0 < card.metadata["area_ratio"] < 1
    assert card.metadata["rectangularity"] >= detector.min_rectangularity


def test_finds_several_cards_largest_first(detector) -> None:
    small, large = card_quad(300, 360, height=220), card_quad(900, 360, height=320)
    cards = detector.detect_and_rectify(scene(small, large))

    assert len(cards) == 2
    assert polygon_iou(cards[0].quad_points, large) > 0.9
    assert polygon_iou(cards[1].quad_points, small) > 0.9


def test_sideways_card_is_turned_upright(detector) -> None:
    # A card lying on its long side (exerted / location) still comes out portrait
    quad = card_quad(640, 360, angle=90.0)
    cards = detector.detect_and_rectify(scene(quad))
    assert len(cards) == 1
    assert cards[0].rectified_crop.shape == (CROP_H, CROP_W, 3)


@pytest.mark.parametrize("frame", [None, np.zeros((0, 0, 3), np.uint8)])
def test_empty_frame_returns_nothing(detector, frame) -> None:
    assert detector.detect_and_rectify(frame) == []


def test_blank_table_returns_nothing(detector) -> None:
    assert detector.detect_and_rectify(scene()) == []


def test_square_is_not_a_card(detector) -> None:
    assert detector.detect_and_rectify(scene(card_quad(640, 360, aspect=1.0))) == []


def test_speck_below_min_area_is_ignored(detector) -> None:
    # ~0.2% of the frame, under min_contour_area_ratio (1%)
    assert detector.detect_and_rectify(scene(card_quad(640, 360, height=50))) == []


def test_near_full_frame_box_is_ignored(detector) -> None:
    # A card-shaped box filling most of the image (the photo's own frame) is skipped
    w, h = 520, 726
    quad = card_quad(w / 2, h / 2, height=h - 4)
    assert detector.detect_and_rectify(scene(quad, size=(w, h))) == []


def test_detect_width_returns_full_resolution_quads(detector) -> None:
    quad = card_quad(1300, 700, height=600, angle=15.0)
    frame = scene(quad, size=(2560, 1440))
    small = ClassicalDetector(CFG.camera, CFG.benchmark, detect_width=640)

    full_cards = detector.detect_and_rectify(frame)
    small_cards = small.detect_and_rectify(frame)

    assert len(full_cards) == len(small_cards) == 1
    assert polygon_iou(small_cards[0].quad_points, quad) > 0.9
    assert small_cards[0].rectified_crop.shape == (CROP_H, CROP_W, 3)
    x, y, w, h = small_cards[0].metadata["bbox"]
    assert x + w > 1280 and y + h > 720  # bbox is in full-resolution pixels


def test_edge_detection_returns_every_step_image(detector) -> None:
    steps, cards = detector.edge_detection(scene(card_quad(640, 360)))
    assert len(steps) == len(ClassicalDetector.STEP_NAMES)
    assert all(s.shape[:2] == (FRAME_H, FRAME_W) for s in steps)
    assert len(cards) == 1


def test_overlapping_cards_get_masked(detector) -> None:
    under, over = card_quad(560, 360), card_quad(700, 420)
    frame = scene(under)
    cv2.fillConvexPoly(frame, np.round(over).astype(np.int32), (90, 160, 230))
    cards = detector.detect_and_rectify(frame)
    # Whatever the detector finds, every card has gone through occlusion masking
    assert cards
    for card in cards:
        assert card.visible_mask is not None
        assert "visible_fraction" in card.metadata
```

### `tests/test_corruptions.py`

```python
"""Verify synthetic degradation transforms (src/utils/corruptions.py)."""
from __future__ import annotations

import random

import numpy as np
import pytest

from src.utils.config import load_project_config
from src.utils.corruptions import (
    OCCLUSION_KINDS,
    CorruptionSettings,
    Corruptor,
    DegradeProfile,
    sweep_levels,
)

# The shared corruption.yaml values; tilt, covering and glare on, as for card crops (03c)
SETTINGS = CorruptionSettings.load()
CROP_PROFILE = SETTINGS.profile


@pytest.fixture
def card() -> np.ndarray:
    """A 360x503 BGR card with detail everywhere (gradients plus a checkerboard)."""
    h, w = 503, 360
    ys, xs = np.mgrid[0:h, 0:w]
    checker = (((xs // 20) + (ys // 20)) % 2) * 120
    return np.dstack([xs * 255 // w, ys * 255 // h, checker + 60]).astype(np.uint8)


@pytest.mark.parametrize("method, kwargs", [
    ("brightness_contrast", {"contrast": 1.2, "brightness": 10}),
    ("uneven_lighting", {"gain": 0.8, "slope_x": 0.2, "slope_y": -0.2}),
    ("white_balance", {"gains": (0.9, 1.0, 1.1)}),
    ("shadow", {"strength": 0.5}),
    ("glare", {"opacity": 0.5}),
    ("low_resolution", {"scale": 0.5}),
    ("gaussian_blur", {"sigma": 2.0}),
    ("motion_blur", {"length": 7, "angle": 30}),
    ("noise", {"sigma": 8.0}),
    ("jpeg", {"quality": 40}),
    ("perspective_tilt", {"degrees": 30}),
    ("occlusion", {"ratio": 0.2}),
])
def test_each_corruption_keeps_shape_and_changes_image(card, method, kwargs):
    original = card.copy()
    out = getattr(Corruptor(0), method)(card, **kwargs)
    assert out.shape == card.shape and out.dtype == np.uint8
    assert not np.array_equal(out, card)
    assert np.array_equal(card, original), "input must not be modified"


def test_same_seed_reproduces_output(card):
    a = Corruptor("seed").random_degrade(card, CROP_PROFILE)
    b = Corruptor("seed").random_degrade(card, CROP_PROFILE)
    c = Corruptor("other").random_degrade(card, CROP_PROFILE)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_shared_rng_stream_continues(card):
    rng = random.Random(5)
    Corruptor(rng).random_degrade(card)
    after = rng.random()
    replay = random.Random(5)
    Corruptor(replay).random_degrade(card)
    assert replay.random() == after


@pytest.mark.parametrize("kind", OCCLUSION_KINDS)
@pytest.mark.parametrize("ratio", [0.1, 0.3])
def test_occlusion_mask_covers_exact_ratio(kind, ratio):
    mask = Corruptor(1).occlusion_mask((503, 360), ratio, kind)
    assert (mask > 0).mean() == pytest.approx(ratio, abs=1e-3)


def test_black_occlusion_matches_mask(card):
    out = Corruptor(3).occlusion(card, 0.25, "edge", fill="black")
    mask = Corruptor(3).occlusion_mask(card.shape[:2], 0.25, "edge")
    assert np.all(out[mask > 0] == 0)
    assert np.array_equal(out[mask == 0], card[mask == 0])


def test_image_fill_pastes_other_card(card):
    other = np.full((1000, 700, 3), 200, np.uint8)
    out = Corruptor(4).occlusion(card, 0.3, "corner", fill=other)
    mask = Corruptor(4).occlusion_mask(card.shape[:2], 0.3, "corner")
    inner = mask > 0
    assert np.abs(out[inner].astype(int) - 200).mean() < 5


def test_bgra_alpha_preserved_by_colour_corruptions(card):
    alpha = np.full(card.shape[:2], 255, np.uint8)
    alpha[:10] = 0
    bgra = np.dstack([card, alpha])
    c = Corruptor(2)
    for out in (c.glare(bgra, 0.6), c.noise(bgra, 5), c.jpeg(bgra, 50), c.brightness_contrast(bgra, 1.3)):
        assert out.shape == bgra.shape
        assert np.array_equal(out[:, :, 3], alpha)


def test_grayscale_supported(card):
    gray = card[:, :, 0].copy()
    out = Corruptor(0).random_degrade(gray, CROP_PROFILE)
    assert out.shape == gray.shape and out.dtype == np.uint8


def test_tilt_foreshortens_far_edge():
    # axis 0 = horizontal: tilting moves the top or bottom edge away and shortens it
    corners = Corruptor(0).tilt_corners((360, 503), 35, axis=0)
    top, bottom = np.linalg.norm(corners[1] - corners[0]), np.linalg.norm(corners[2] - corners[3])
    assert abs(top - bottom) > 20
    assert np.all(corners >= -1e-3) and np.all(corners <= (360 + 1e-3, 503 + 1e-3))


def test_stronger_blur_loses_more_detail(card):
    detail = [np.abs(np.diff(Corruptor(0).apply_sweep(card, "blur", k).astype(float), axis=1)).mean()
              for k in (0, 3, 7, 15)]
    assert detail == sorted(detail, reverse=True)


def test_sweep_levels_from_config(card):
    levels = sweep_levels(load_project_config().benchmark)
    assert set(levels) == {"blur", "tilt", "glare", "occlusion"}
    for kind, values in levels.items():
        for level in values:
            out = Corruptor(0).apply_sweep(card, kind, level)
            assert out.shape == card.shape
            if level == 0:
                assert np.array_equal(out, card)


def test_invalid_arguments(card):
    c = Corruptor(0)
    with pytest.raises(ValueError):
        c.gaussian_blur(card, kernel=4)
    with pytest.raises(ValueError):
        c.gaussian_blur(card)
    with pytest.raises(ValueError):
        c.occlusion(card, 0.2, kind="triangle")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        c.apply_sweep(card, "fog", 1)
    with pytest.raises(ValueError):
        c.noise(card.astype(np.float32), 5)


def test_profiles_valid():
    DegradeProfile().validate()
    CROP_PROFILE.validate()


def test_corruption_yaml_loads():
    assert isinstance(CROP_PROFILE.tilt_degrees, tuple)
    assert 0 <= SETTINGS.sleeve_probability <= 1 and 0 <= SETTINGS.crop_jitter < 0.5
    with pytest.raises(ValueError):
        CorruptionSettings.from_dict({"fog_probability": 0.5})
    with pytest.raises(ValueError):
        CorruptionSettings.from_dict({"glare_probability": 1.5})
    with pytest.raises(ValueError):
        CorruptionSettings.from_dict({"sleeve_probability": 2})


def test_scene_profile_leaves_tilt_covering_and_glare_to_the_scene():
    scene = SETTINGS.scene_profile()
    assert scene.tilt_probability == scene.occluder_probability == scene.glare_probability == 0
    assert scene.shadow_probability == CROP_PROFILE.shadow_probability
    assert scene.noise_sigma == CROP_PROFILE.noise_sigma


def test_occluder_cover_stays_within_max_covered_fraction(card):
    profile = DegradeProfile(occluder_probability=1.0, max_covered_fraction=0.2, noise_sigma=(0, 0),
                             lighting_gain=(1, 1), lighting_slope=0, white_balance=0,
                             low_resolution_probability=0, blur_probability=0,
                             motion_blur_probability=0, jpeg_probability=0)
    for seed in range(10):
        applied = []
        out = Corruptor(seed).random_degrade(card, profile, applied)
        if "occlusion_black" in applied:
            assert (out.max(axis=2) == 0).mean() <= 0.2 + 1e-3


def test_sleeve_rim_only_outside_card(card):
    canvas = np.zeros((600, 460, 3), np.uint8)
    quad = np.array([[50, 50], [410, 50], [410, 553], [50, 553]], np.float32)
    out = Corruptor(0).sleeve_rim(canvas, quad, opacity=1.0)
    assert out[45:48, 100:300].any()            # rim just outside the top edge
    assert not out[:20].any()                   # nothing far from the card
```

### `tests/test_db.py`

```python
from __future__ import annotations

import dataclasses
import sqlite3
import sys
from pathlib import Path

import pytest

# Make `src` importable however pytest is launched (pytest, python -m pytest, from any directory)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_project_config
from src.utils.db import CardDatabase


@pytest.fixture(scope="module")
def db() -> CardDatabase:
    """Load the read-only SQLite catalog once for all tests in this module."""
    cfg = load_project_config()
    return CardDatabase(cfg.path("database", "sqlite_path"), project_root=cfg.root_dir)


def test_database_loads_in_deterministic_order(db: CardDatabase) -> None:
    """Verify the catalog is non-empty and sorted by ascending primary key."""
    records = db.all_records()

    assert len(records) > 0
    assert len(db) == len(records)

    ids = [r.id for r in records]
    assert ids == sorted(ids)
    assert len(set(ids)) == len(ids)  # No duplicate primary keys


def test_records_are_complete(db: CardDatabase) -> None:
    """Every row has a lowercase simple_name and a relative image path."""
    for rec in db.all_records():
        assert rec.simple_name and rec.simple_name == rec.simple_name.lower()
        assert rec.image_path and not Path(rec.image_path).is_absolute()


def test_lookup_by_id_and_many(db: CardDatabase) -> None:
    """Verify O(1) single and batch primary-key lookups preserve order."""
    records = db.all_records()
    sample = records[:5]
    sample_ids = [r.id for r in sample]

    assert db.get_by_id(sample[0].id) == sample[0]
    assert db.get_by_id(-1) is None

    # Reverse order to confirm get_many_by_ids preserves input ranking (e.g., Top-5)
    reversed_ids = list(reversed(sample_ids))
    resolved = db.get_many_by_ids(reversed_ids)
    assert [r.id for r in resolved] == reversed_ids

    # Invalid IDs should be safely skipped without raising
    assert len(db.get_many_by_ids([-1, sample[0].id, 999999])) == 1


def test_lookup_by_name(db: CardDatabase) -> None:
    """Verify case- and whitespace-insensitive lookup by simple_name."""
    first = db.all_records()[0]

    assert first in db.get_by_name(first.simple_name)
    assert first in db.get_by_name(f"  {first.simple_name.upper()} ")
    assert db.get_by_name("nonexistent card name fake version") == []


def test_reprints_share_a_name(db: CardDatabase) -> None:
    """Every printing of a name is returned, first printing (lowest id) first."""
    names = db.names()
    assert len(names) == len(set(names))  # Each name listed once
    assert len(names) < len(db)  # Reprints and enchanted versions share names

    for name in names:
        printings = db.get_by_name(name)
        assert printings, name
        assert all(rec.simple_name == name for rec in printings)
        assert [rec.id for rec in printings] == sorted(rec.id for rec in printings)

    # Every record is reachable through exactly one name
    assert sum(len(db.get_by_name(name)) for name in names) == len(db)


def test_returned_lists_are_copies(db: CardDatabase) -> None:
    """Mutating a returned list must not change the cached catalog."""
    db.all_records().clear()
    first = db.all_records()[0]
    db.get_by_name(first.simple_name).clear()
    db.names().clear()

    assert len(db.all_records()) == len(db)
    assert db.get_by_name(first.simple_name)
    assert db.names()


def test_records_are_immutable(db: CardDatabase) -> None:
    rec = db.all_records()[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        rec.simple_name = "changed"  # type: ignore[misc]


def test_database_is_opened_read_only(db: CardDatabase) -> None:
    """The same read-only URI CardDatabase uses must refuse writes."""
    uri = f"file:{db.sqlite_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM cards WHERE id = -1")
    finally:
        conn.close()


def test_missing_database_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="01_ingest_catalog.py"):
        CardDatabase(tmp_path / "missing.db")


def test_all_reference_images_exist(db: CardDatabase) -> None:
    """Confirm every SQLite image_path resolves to a real file on disk."""
    missing = [
        rec.image_path
        for rec in db.all_records()
        if not db.resolve_image_path(rec).exists()
    ]
    assert not missing, f"Missing {len(missing)} reference images (first 5): {missing[:5]}"
```

### `tests/test_device.py`

```python
from __future__ import annotations

import contextlib
import json
from types import SimpleNamespace

import pytest
import torch

from src.utils import device as device_mod
from src.utils.device import (
    autocast,
    clear_memory,
    get_device,
    get_hardware_info,
    mps_fallback_enabled,
    supports_fp16,
    sync_device,
)

HAS_MPS_BACKEND = hasattr(torch.backends, "mps")
CUDA_REAL = torch.cuda.is_available()
MPS_REAL = HAS_MPS_BACKEND and torch.backends.mps.is_available()


def set_backends(monkeypatch, cuda: bool, mps: bool) -> None:
    """Pretend this machine has (or lacks) CUDA and Apple MPS."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    if HAS_MPS_BACKEND:
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)


class Recorder:
    """Stand-in for a torch backend function that records each call's arguments."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def __call__(self, *args) -> None:
        self.calls.append(args)


# ── get_device ───────────────────────────────────────────────────────────────


def test_get_device_explicit_cpu():
    dev = get_device("cpu")
    assert dev == torch.device("cpu")


def test_get_device_auto_priority_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert get_device("auto") == torch.device("cuda")
    assert get_device(None) == torch.device("cuda")


def test_get_device_auto_fallback_mps(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if hasattr(torch.backends, "mps"):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        assert get_device("auto") == torch.device("mps")


def test_get_device_auto_fallback_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if hasattr(torch.backends, "mps"):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert get_device("auto") == torch.device("cpu")


def test_get_device_raises_when_cuda_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        get_device("cuda")


def test_get_device_raises_when_mps_unavailable(monkeypatch):
    if hasattr(torch.backends, "mps"):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        with pytest.raises(RuntimeError, match="MPS is not available"):
            get_device("mps")


def test_get_device_cuda_preferred_over_mps(monkeypatch):
    """A machine with both picks CUDA first."""
    set_backends(monkeypatch, cuda=True, mps=True)
    assert get_device("auto") == torch.device("cuda")


def test_get_device_explicit_request_is_case_insensitive(monkeypatch):
    set_backends(monkeypatch, cuda=True, mps=False)
    assert get_device("CPU") == torch.device("cpu")
    assert get_device("AUTO") == torch.device("cuda")


def test_get_device_explicit_cuda_index(monkeypatch):
    set_backends(monkeypatch, cuda=True, mps=False)
    assert get_device("cuda:0") == torch.device("cuda", 0)


def test_get_device_explicit_cuda_index_raises_when_unavailable(monkeypatch):
    set_backends(monkeypatch, cuda=False, mps=False)
    with pytest.raises(RuntimeError, match="cuda:1"):
        get_device("cuda:1")


def test_get_device_explicit_cpu_ignores_available_gpus(monkeypatch):
    """Forcing the CPU must work even on a machine with a GPU."""
    set_backends(monkeypatch, cuda=True, mps=True)
    assert get_device("cpu") == torch.device("cpu")


def test_get_device_matches_this_machine():
    """No mocks: auto resolves to the best backend this machine actually has."""
    expected = "cuda" if CUDA_REAL else "mps" if MPS_REAL else "cpu"
    assert get_device().type == expected


# ── MPS fallback ─────────────────────────────────────────────────────────────


def test_mps_fallback_set_by_package_import():
    """src/__init__.py enables the CPU fallback before torch loads (via tests/conftest.py)."""
    assert mps_fallback_enabled()


@pytest.mark.parametrize("value, expected", [("1", True), ("0", False), ("", False)])
def test_mps_fallback_reads_environment(monkeypatch, value, expected):
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", value)
    assert mps_fallback_enabled() is expected


def test_mps_fallback_off_when_unset(monkeypatch):
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    assert not mps_fallback_enabled()


@pytest.mark.skipif(not HAS_MPS_BACKEND, reason="torch build has no MPS backend")
def test_get_device_warns_on_mps_without_fallback(monkeypatch):
    set_backends(monkeypatch, cuda=False, mps=True)
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    with pytest.warns(RuntimeWarning, match="PYTORCH_ENABLE_MPS_FALLBACK"):
        assert get_device("auto") == torch.device("mps")


@pytest.mark.skipif(not HAS_MPS_BACKEND, reason="torch build has no MPS backend")
def test_get_device_silent_on_mps_with_fallback(monkeypatch, recwarn):
    set_backends(monkeypatch, cuda=False, mps=True)
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    assert get_device("auto") == torch.device("mps")
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


# ── FP16 / autocast ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("dev, expected", [("cuda", True), ("cuda:0", True), ("mps", False), ("cpu", False)])
def test_supports_fp16_only_on_cuda(dev, expected):
    assert supports_fp16(dev) is expected
    assert supports_fp16(torch.device(dev)) is expected


@pytest.mark.parametrize("dev", ["mps", "cpu"])
def test_autocast_is_noop_off_cuda(dev):
    assert isinstance(autocast(dev, use_fp16=True), contextlib.nullcontext)


def test_autocast_disabled_by_config():
    assert isinstance(autocast("cuda", use_fp16=False), contextlib.nullcontext)


def test_autocast_enabled_on_cuda():
    ctx = autocast("cuda", use_fp16=True)
    assert isinstance(ctx, torch.autocast)
    assert ctx.device == "cuda" and ctx.fast_dtype == torch.float16


def test_autocast_cpu_keeps_fp32():
    with autocast("cpu", use_fp16=True):
        out = torch.ones(2, 2) @ torch.ones(2, 2)
    assert out.dtype == torch.float32


# ── sync_device ──────────────────────────────────────────────────────────────


@pytest.fixture
def backend_calls(monkeypatch):
    """Replaces the CUDA/MPS synchronize & cache functions with recorders."""
    calls = SimpleNamespace(
        cuda_sync=Recorder(), mps_sync=Recorder(),
        cuda_empty=Recorder(), cuda_ipc=Recorder(), mps_empty=Recorder(), gc=Recorder(),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", calls.cuda_sync)
    monkeypatch.setattr(torch.cuda, "empty_cache", calls.cuda_empty)
    monkeypatch.setattr(torch.cuda, "ipc_collect", calls.cuda_ipc)
    monkeypatch.setattr(torch.mps, "synchronize", calls.mps_sync)
    monkeypatch.setattr(torch.mps, "empty_cache", calls.mps_empty)
    monkeypatch.setattr(device_mod.gc, "collect", calls.gc)
    return calls


def test_sync_device_cpu_is_noop(backend_calls):
    sync_device("cpu")
    sync_device(torch.device("cpu"))
    assert not backend_calls.cuda_sync.calls and not backend_calls.mps_sync.calls


def test_sync_device_cuda(backend_calls):
    sync_device("cuda")
    assert backend_calls.cuda_sync.calls == [(torch.device("cuda"),)]
    assert not backend_calls.mps_sync.calls


def test_sync_device_cuda_index(backend_calls):
    sync_device(torch.device("cuda", 0))
    assert backend_calls.cuda_sync.calls == [(torch.device("cuda", 0),)]


def test_sync_device_mps(backend_calls):
    sync_device("mps")
    assert backend_calls.mps_sync.calls == [()]
    assert not backend_calls.cuda_sync.calls


def test_sync_device_none_uses_cuda(monkeypatch, backend_calls):
    set_backends(monkeypatch, cuda=True, mps=True)
    sync_device()
    assert len(backend_calls.cuda_sync.calls) == 1 and not backend_calls.mps_sync.calls


@pytest.mark.skipif(not HAS_MPS_BACKEND, reason="torch build has no MPS backend")
def test_sync_device_none_uses_mps(monkeypatch, backend_calls):
    set_backends(monkeypatch, cuda=False, mps=True)
    sync_device()
    assert len(backend_calls.mps_sync.calls) == 1 and not backend_calls.cuda_sync.calls


def test_sync_device_none_on_cpu_only(monkeypatch, backend_calls):
    set_backends(monkeypatch, cuda=False, mps=False)
    sync_device()
    assert not backend_calls.cuda_sync.calls and not backend_calls.mps_sync.calls


# ── clear_memory ─────────────────────────────────────────────────────────────


def test_clear_memory_cpu_only_collects_garbage(monkeypatch, backend_calls):
    set_backends(monkeypatch, cuda=False, mps=False)
    clear_memory("cpu")
    assert len(backend_calls.gc.calls) == 1
    assert not (backend_calls.cuda_empty.calls or backend_calls.cuda_ipc.calls or backend_calls.mps_empty.calls)


def test_clear_memory_cuda(monkeypatch, backend_calls):
    set_backends(monkeypatch, cuda=True, mps=False)
    clear_memory("cuda")
    assert len(backend_calls.gc.calls) == 1
    assert len(backend_calls.cuda_empty.calls) == 1 and len(backend_calls.cuda_ipc.calls) == 1
    assert not backend_calls.mps_empty.calls


def test_clear_memory_cuda_skipped_when_unavailable(monkeypatch, backend_calls):
    """A stale "cuda" device on a machine without CUDA must not touch the CUDA allocator."""
    set_backends(monkeypatch, cuda=False, mps=False)
    clear_memory("cuda")
    assert not backend_calls.cuda_empty.calls


def test_clear_memory_mps(backend_calls):
    clear_memory(torch.device("mps"))
    assert len(backend_calls.mps_empty.calls) == 1
    assert not backend_calls.cuda_empty.calls


def test_clear_memory_none_uses_cuda(monkeypatch, backend_calls):
    set_backends(monkeypatch, cuda=True, mps=True)
    clear_memory()
    assert len(backend_calls.cuda_empty.calls) == 1 and not backend_calls.mps_empty.calls


@pytest.mark.skipif(not HAS_MPS_BACKEND, reason="torch build has no MPS backend")
def test_clear_memory_none_uses_mps(monkeypatch, backend_calls):
    """On a Mac (no CUDA), clear_memory() with no device must still free the MPS cache."""
    set_backends(monkeypatch, cuda=False, mps=True)
    clear_memory()
    assert len(backend_calls.mps_empty.calls) == 1 and not backend_calls.cuda_empty.calls


# ── get_hardware_info ────────────────────────────────────────────────────────

BASE_KEYS = {"os", "python_version", "torch_version", "active_device", "cuda_available",
             "mps_available", "mps_fallback", "cpu", "cpu_cores_physical", "cpu_cores_logical",
             "ram_total_gb"}


def test_hardware_info_cpu(monkeypatch):
    set_backends(monkeypatch, cuda=False, mps=False)
    info = get_hardware_info(torch.device("cpu"))
    assert set(info) == BASE_KEYS
    assert info["active_device"] == "cpu"
    assert info["cuda_available"] is False and info["mps_available"] is False
    assert info["torch_version"] == torch.__version__


def test_hardware_info_host_specs():
    """CPU cores and total RAM come from psutil, for every device."""
    info = get_hardware_info(torch.device("cpu"))
    assert info["cpu"]
    assert info["cpu_cores_logical"] >= (info["cpu_cores_physical"] or 1) >= 1
    assert info["ram_total_gb"] > 0


def test_hardware_info_defaults_to_get_device(monkeypatch):
    set_backends(monkeypatch, cuda=False, mps=False)
    assert get_hardware_info()["active_device"] == "cpu"


def test_hardware_info_cuda(monkeypatch):
    set_backends(monkeypatch, cuda=True, mps=False)
    requested = []

    def fake_props(idx):
        requested.append(idx)
        return SimpleNamespace(name="Fake GPU", total_memory=8 * 1024**3)

    monkeypatch.setattr(torch.cuda, "get_device_properties", fake_props)
    info = get_hardware_info(torch.device("cuda", 1))
    assert requested == [1]
    assert info["active_device"] == "cuda:1"
    assert info["gpu_name"] == "Fake GPU"
    assert info["vram_total_gb"] == 8.0
    assert info["cuda_version"] == torch.version.cuda


def test_hardware_info_cuda_without_index_uses_device_0(monkeypatch):
    set_backends(monkeypatch, cuda=True, mps=False)
    requested = []
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda idx: requested.append(idx) or SimpleNamespace(name="g", total_memory=0))
    get_hardware_info(torch.device("cuda"))
    assert requested == [0]


@pytest.mark.skipif(not HAS_MPS_BACKEND, reason="torch build has no MPS backend")
def test_hardware_info_mps(monkeypatch):
    set_backends(monkeypatch, cuda=False, mps=True)
    info = get_hardware_info(torch.device("mps"))
    assert info["active_device"] == "mps"
    assert info["mps_available"] is True and info["mps_fallback"] is True
    assert "MPS" in info["gpu_name"]
    assert "vram_total_gb" not in info  # unified memory: no separate VRAM figure
    assert "macos_version" in info


def test_hardware_info_is_json_serializable():
    """It goes straight into benchmark logs."""
    json.dumps(get_hardware_info())


# ── Real hardware (skipped where the backend is absent) ──────────────────────


@pytest.mark.skipif(not CUDA_REAL, reason="no CUDA GPU on this machine")
def test_real_cuda_round_trip():
    dev = get_device("auto")
    assert dev.type == "cuda"
    with autocast(dev, use_fp16=True):
        out = torch.randn(64, 64, device=dev) @ torch.randn(64, 64, device=dev)
    assert out.device.type == "cuda" and out.dtype == torch.float16
    sync_device(dev)
    del out
    clear_memory(dev)
    info = get_hardware_info(dev)
    assert info["gpu_name"] == torch.cuda.get_device_name(0)
    assert info["vram_total_gb"] > 0


@pytest.mark.skipif(not MPS_REAL, reason="no Apple Silicon GPU on this machine")
def test_real_mps_round_trip():
    dev = get_device("auto")
    assert dev.type == "mps"
    with autocast(dev, use_fp16=True):  # no-op on MPS: stays FP32
        out = torch.randn(64, 64, device=dev) @ torch.randn(64, 64, device=dev)
    assert out.device.type == "mps" and out.dtype == torch.float32
    sync_device(dev)
    del out
    clear_memory(dev)
    assert get_hardware_info(dev)["active_device"] == "mps"


def test_real_cpu_round_trip():
    dev = get_device("cpu")
    out = torch.randn(8, 8, device=dev) @ torch.randn(8, 8, device=dev)
    sync_device(dev)
    clear_memory(dev)
    assert out.device.type == "cpu"
```

### `tests/test_evaluation.py`

```python
"""Verify the benchmark plumbing: StageTimer, the metrics and the harness's row logging.

Uses stand-in detectors / identifiers and a fake catalog, so it needs no data, models or GPU.

    uv run pytest tests/test_evaluation.py
"""
from __future__ import annotations

import src  # noqa: F401  (keep above every other project / third-party import)

# isort: split

import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from src.detection.base import BaseDetector, DetectedCard  # noqa: E402
from src.evaluation import harness as H  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    NO_CORRUPTION,
    bootstrap_ci,
    card_height_px,
    confidence_stats,
    corruption_summary,
    crop_rotation,
    detection_summary,
    identification_summary,
    match_detections,
    name_rank,
    polygon_iou,
    rank_of,
    size_orientation_summary,
    topk_accuracy,
)
from src.identification.base import BaseIdentifier, IdentificationResult  # noqa: E402
from src.utils.db import CardRecord  # noqa: E402
from src.utils.timer import StageTimer, latency_stats  # noqa: E402


def square(x: float, y: float = 0, s: float = 10) -> np.ndarray:
    return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], np.float32)


# ---- timer ----------------------------------------------------------------------

def test_stage_timer_records_each_sample():
    timer = StageTimer()
    for _ in range(3):
        with timer.stage("work") as t:
            time.sleep(0.002)
    assert len(timer.samples["work"]) == 3
    assert t.ms == timer.last("work") >= 1.5
    assert timer.summary()["work"]["count"] == 3


def test_disabled_timer_records_nothing():
    timer = StageTimer(enabled=False)
    with timer.stage("work"):
        pass
    assert timer.samples == {}


def test_timer_drops_cpu_devices_and_syncs_gpus(monkeypatch):
    synced = []
    monkeypatch.setattr("src.utils.timer.sync_device", synced.append)
    timer = StageTimer(devices=["cpu", None, "cuda", "cuda"])
    assert timer.devices == ["cuda"]
    with timer.stage("x"):
        pass
    assert synced == ["cuda", "cuda"]  # once before, once after


def test_latency_stats():
    stats = latency_stats([10.0, 20.0, 30.0, float("nan")])
    assert stats["count"] == 3 and stats["median_ms"] == 20.0 and stats["fps"] == 50.0
    assert latency_stats([])["count"] == 0


# ---- metrics --------------------------------------------------------------------

def test_ranks():
    assert rank_of([5, 7, 9], 7) == 1
    assert rank_of([5, 7], 3) == -1 and rank_of([5], None) == -1
    assert name_rank(["a", "b", "b"], "b") == 1 and name_rank(["a"], None) == -1


def test_topk_and_confidence():
    ranks = pd.Series([0, 1, 4, -1])
    assert topk_accuracy(ranks, 1) == 0.25 and topk_accuracy(ranks, 5) == 0.75
    stats = confidence_stats(pd.Series([True, True, False, False]),
                             pd.Series([True, False, True, False]))
    assert stats == {"coverage": 0.5, "conf_precision": 0.5, "conf_recall": 0.5}


def test_corruption_summary_separates_co_occurring_corruptions():
    # Only occlusion hurts (90% -> 50% Top-1), but blur mostly appears alongside it, so blur's
    # raw difference looks bad (-20 points) while its adjusted effect is ~0.
    cells = [("occlusion+blur", 150, 75), ("occlusion", 50, 25), ("blur", 50, 45), ("", 150, 135)]
    rows = []
    for corruptions, n, n_right in cells:
        rows += [{"identifier": "x", "true_id": 1, "rank": 0 if i < n_right else -1,
                  "name_rank": 0, "corruptions": corruptions} for i in range(n)]
    rows.append({"identifier": "x", "true_id": None, "rank": -1, "name_rank": -1,
                 "corruptions": "occlusion"})  # a negative: left out like everywhere else
    table = corruption_summary(pd.DataFrame(rows)).set_index("corruption")

    assert table.loc[NO_CORRUPTION, "n_with"] == 150
    assert table.loc[NO_CORRUPTION, "top1_with"] == pytest.approx(0.9)
    blur, occ = table.loc["blur"], table.loc["occlusion"]
    assert (blur["n_with"], blur["n_without"]) == (200, 200)
    assert blur["top1_with"] == pytest.approx(0.6) and blur["top1_without"] == pytest.approx(0.8)
    assert blur["raw_diff"] == pytest.approx(-0.2)
    assert blur["adjusted_effect"] == pytest.approx(0.0, abs=1e-3)
    assert blur["odds_ratio"] == pytest.approx(1.0, abs=1e-2)
    assert occ["adjusted_effect"] == pytest.approx(-0.4, abs=1e-3)
    assert occ["odds_ratio"] < 1


def test_polygon_matching():
    assert polygon_iou(square(0), square(0)) == pytest.approx(1.0)
    assert polygon_iou(square(0), square(5)) == pytest.approx(50 / 150)
    pairs = match_detections([square(1), square(0), square(50)], [square(0)], 0.5)
    assert pairs == [(1, 0, pytest.approx(1.0))]  # best match only; each label used once


def test_card_height_and_crop_rotation():
    printed = np.array([[0, 0], [72, 0], [72, 100], [0, 100]], np.float32)  # TL, TR, BR, BL
    assert card_height_px(printed) == pytest.approx(100)
    assert card_height_px(np.roll(printed, 1, axis=0)) == pytest.approx(100)  # sideways order
    assert crop_rotation(printed, printed) == 0
    assert crop_rotation(np.roll(printed, -2, axis=0), printed) == 2  # crop TL = printed BR
    assert crop_rotation(np.roll(printed, -1, axis=0), printed) == 1


def test_size_orientation_summary_bands_and_turns():
    cards = pd.DataFrame({
        "true_id": [1, 1, 1, 1, 1, None],
        "matched": [True, True, True, False, True, True],
        "rank": [0, -1, 0, -1, 0, -1],
        "card_height_px": [100, 140, 200, 210, 320, None],
        "orientation": [0, 2, 0, None, 2, None],
    })
    out = size_orientation_summary(cards, [150, 190, 300])
    assert out["cards_lt150"] == 2 and out["e2e_top1_lt150"] == pytest.approx(0.5)
    assert out["cards_150_190"] == 0 and np.isnan(out["e2e_top1_150_190"])
    assert out["cards_190_300"] == 2 and out["found_190_300"] == 1  # one card was never found
    assert out["e2e_top1_190_300"] == pytest.approx(0.5) and out["found_top1_190_300"] == 1.0
    assert out["cards_ge300"] == 1 and out["e2e_top1_ge300"] == 1.0
    assert out["found_upright"] == 2 and out["found_turned"] == 2  # the false detection is left out
    assert out["upright_share"] == pytest.approx(0.5)
    assert out["found_top1_upright"] == 1.0 and out["found_top1_turned"] == pytest.approx(0.5)
    assert size_orientation_summary(cards.drop(columns=["card_height_px", "orientation"]), [150]) == {}


# ---- harness --------------------------------------------------------------------

class FakeDB:
    """Cards 1-3; 2 and 3 are printings of the same name."""

    def __init__(self):
        self.records = {1: CardRecord(1, "alpha", "data/images/s/1_a.jpg"),
                        2: CardRecord(2, "beta", "data/images/s/2_b.jpg"),
                        3: CardRecord(3, "beta", "data/images/s/3_c.jpg")}

    def get_by_id(self, card_id):
        return self.records.get(int(card_id))

    def all_records(self):
        return list(self.records.values())


class ColorIdentifier(BaseIdentifier):
    """Reads the card id from the crop's blue channel; confident unless it is 3."""

    def identify(self, rectified_crop, top_k=5):
        cid = int(rectified_crop[0, 0, 0])
        if cid == 99:
            raise RuntimeError("bad crop")
        return IdentificationResult([cid, 1], [0.9, 0.1], {"confident": cid != 3})


class FixedDetector(BaseDetector):
    """Returns the given quads, each crop colored with the id in `ids`."""

    def __init__(self, quads, ids):
        self.quads, self.ids = quads, ids

    def detect_and_rectify(self, frame):
        return [DetectedCard(np.full((4, 4, 3), cid, np.uint8), q, 0.9)
                for q, cid in zip(self.quads, self.ids)]


@pytest.fixture
def harness(monkeypatch):
    monkeypatch.setattr(H, "get_hardware_info", lambda device=None: {"fake": True})
    return H.Harness(FakeDB(), warmup=2)


def test_run_identifier_rows(harness):
    samples = [H.CropSample(str(cid), true, image=np.full((4, 4, 3), cid, np.uint8))
               for cid, true in [(1, 1), (3, 2), (99, 1), (2, None)]]
    result = harness.run_identifier("color", ColorIdentifier(), samples)
    df = result.cards_df()
    assert list(df["rank"]) == [0, -1, -1, -1]
    assert list(df["name_rank"]) == [0, 0, -1, -1]  # 3 is a reprint of 2's name
    assert df["error"].iloc[2].startswith("RuntimeError")
    assert result.meta["samples"] == 4 and result.meta["devices"] == ["cpu"]
    summary = identification_summary(df)
    assert summary.loc[0, "n"] == 3 and summary.loc[0, "n_negatives"] == 1
    assert summary.loc[0, "top1"] == pytest.approx(1 / 3)
    assert summary.loc[0, "name_top1"] == pytest.approx(2 / 3)


def test_run_pipeline_rows(harness, tmp_path):
    frame = tmp_path / "scene.png"
    import cv2
    cv2.imwrite(str(frame), np.zeros((100, 100, 3), np.uint8))
    scene = H.Scene("s0", frame, [H.SceneCard(square(0, s=20), 1), H.SceneCard(square(50, s=20), 2)])
    # Finds card 1 (and calls it 1), a false card far away, misses card 2
    detector = FixedDetector([square(0, s=20), square(0, 70, 20)], [1, 3])
    result = harness.run_pipeline("fixed", detector, "color", ColorIdentifier(), [scene])
    cards, frames = result.cards_df(), result.frames_df()
    assert len(cards) == 3
    labelled = cards[cards["true_id"].notna()].sort_values("gt_index")
    assert list(labelled["rank"]) == [0, -1] and list(labelled["matched"]) == [True, False]
    assert cards["true_id"].isna().sum() == 1
    assert frames.loc[0, "n_gt"] == 2 and frames.loc[0, "n_det"] == 2 and frames.loc[0, "n_matched"] == 1
    assert list(labelled["card_height_px"]) == [pytest.approx(20), pytest.approx(20)]  # missed cards too
    assert labelled["orientation"].iloc[0] == 0 and pd.isna(labelled["orientation"].iloc[1])
    det = detection_summary(frames, cards)
    assert det.loc[0, "precision"] == 0.5 and det.loc[0, "recall"] == 0.5

    out = result.save(tmp_path / "logs")
    assert (out / f"{result.name}.frames.csv").is_file()
    assert json.loads((out / f"{result.name}.meta.json").read_text())["detector"] == "fixed"
    assert pd.read_csv(out / f"{result.name}.cards.csv")["true_id"].dropna().tolist() == [1, 2]


def test_sweep_keeps_labels_and_marks_level():
    card = np.random.default_rng(0).integers(0, 255, (503, 360, 3), dtype=np.uint8)
    samples = [H.CropSample("a", 1, image=card)]
    (clean,) = H.sweep(samples, "blur", 0)
    (blurred,) = H.sweep(samples, "blur", 15)
    assert np.array_equal(clean.load(), card) and not np.array_equal(blurred.load(), card)
    assert blurred.true_id == 1 and blurred.meta["corruption"] == "blur" and blurred.meta["level"] == 15


def test_load_scenes_maps_scans_to_ids(tmp_path):
    (tmp_path / "test" / "images").mkdir(parents=True)
    (tmp_path / "test" / "images" / "test_00000.jpg").write_bytes(b"")
    record = {"scene": "test_00000", "cards": [
        {"scan": "C:/elsewhere/data/images/s/2_b.jpg", "quad": square(0).tolist()},
        {"scan": "/x/unknown.jpg", "quad": square(5).tolist()}]}
    (tmp_path / "test_scenes.jsonl").write_text(json.dumps(record) + "\n")
    (scene,) = H.load_scenes(FakeDB(), "test", tmp_path)
    assert [c.true_id for c in scene.cards] == [2, None]


def test_startup_times_are_logged(harness):
    samples = [H.CropSample(str(c), c, image=np.full((4, 4, 3), c, np.uint8)) for c in (1, 2)]
    result = harness.run_identifier("color", ColorIdentifier(), samples, startup={"load_ms": 5.0})
    startup = result.meta["startup"]
    assert startup["load_ms"] == 5.0 and startup["first_call_ms"] >= 0
    # Without warm-up, the first timed call is the cold one
    cold = H.Harness(FakeDB(), warmup=0).run_identifier("color", ColorIdentifier(), samples)
    assert cold.meta["startup"]["first_call_ms"] == cold.cards[0]["identify_ms"]


def test_run_identifiers_loads_once_over_sources_and_skips(harness, monkeypatch):
    builds = []

    def fake_build(name, db, cfg=None, threads=-1):
        builds.append(name)
        return ColorIdentifier()

    monkeypatch.setattr(H, "build_identifier", fake_build)
    samples = [H.CropSample("a", 1, image=np.full((4, 4, 3), 1, np.uint8))]
    sources = {"plain": samples, "blur": samples, "done": samples}
    saved = []
    results = harness.run_identifiers(["color", "skipped"], sources, on_result=saved.append,
                                      skip=lambda name, source: name == "skipped" or source == "done")
    assert builds == ["color"] and [r.meta["source"] for r in saved] == ["plain", "blur"]
    assert results == saved
    first, second = (r.meta["startup"] for r in results)
    assert first["load_ms"] >= 0 and second == first  # the cold call is only measured once


def test_run_pipelines_logs_detector_and_identifier_startup(harness, monkeypatch, tmp_path):
    import cv2
    frame = tmp_path / "scene.png"
    cv2.imwrite(str(frame), np.zeros((100, 100, 3), np.uint8))
    scene = H.Scene("s0", frame, [H.SceneCard(square(0, s=20), 1)])
    monkeypatch.setattr(H, "build_detector", lambda name, cfg=None: FixedDetector([square(0, s=20)], [1]))
    monkeypatch.setattr(H, "build_identifier", lambda name, db, cfg=None: ColorIdentifier())
    results = harness.run_pipelines(["fixed"], [None, "color"], [scene],
                                    skip=lambda d, i: False)
    alone, paired = (r.meta["startup"] for r in results)
    assert {"detector_load_ms", "detector_first_call_ms"} <= set(alone)
    assert "identifier_load_ms" not in alone
    assert paired["identifier_load_ms"] >= 0 and paired["identifier_first_call_ms"] >= 0
    assert paired["detector_first_call_ms"] == alone["detector_first_call_ms"]


def test_startup_script_model_lists_match_harness():
    """04b keeps its own copy of the model names (importing the harness would load torch before
    it starts timing); this keeps the copy in step."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "scripts" / "04b_measure_startup.py"
    spec = importlib.util.spec_from_file_location("measure_startup", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.IDENTIFIERS == H.IDENTIFIERS
    assert script.DETECTORS == H.DETECTORS
    assert set(script.CPU_TWINS.values()) <= set(H.IDENTIFIERS)


def test_exhaustive_table_compares_on_the_same_crops():
    """The baseline only sees the first crops: the shortlist is cut down to those before comparing."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "scripts" / "04a_run_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_benchmark", path)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    def cards(identifier, ranks):
        return pd.DataFrame({"identifier": identifier, "sample": [f"{i:05d}.jpg" for i in range(len(ranks))],
                             "true_id": 1, "rank": ranks, "name_rank": [0] * len(ranks),
                             "top1_id": [1 if r == 0 else 2 for r in ranks], "confident": True,
                             "identify_ms": 10.0 if identifier == "orb" else 1000.0})

    def run(identifier, ranks):
        return {"meta": {"kind": "identifier", "identifier": identifier,
                         "source": bench.PLAIN_SOURCE}, "cards": cards(identifier, ranks)}

    # Shortlist: wrong on crop 1 (inside the baseline's 3) and crop 4 (outside them)
    runs = [run("orb", [0, -1, 0, 0, -1]), run("orb_exhaustive", [0, 0, -1])]
    row = bench.exhaustive_table(runs).iloc[0]
    assert row["n"] == 3
    assert row["shortlist_top1"] == pytest.approx(2 / 3)  # crop 4 left out
    assert row["exhaustive_top1"] == pytest.approx(2 / 3)
    assert (row["only_exhaustive_right"], row["only_shortlist_right"]) == (1, 1)
    assert row["same_top1"] == pytest.approx(1 / 3)
    assert row["speedup"] == pytest.approx(100)
    assert bench.exhaustive_table([run("orb", [0])]).empty  # no baseline: no table


def test_bootstrap_ci_covers_the_mean_and_respects_clusters():
    values = np.array([1.0] * 80 + [0.0] * 20)
    lo, hi = bootstrap_ci(lambda ix: values[ix].mean(), len(values))
    assert lo < 0.8 < hi and 0.65 < lo and hi < 0.95
    # Ten identical rows per cluster: resampling clusters must widen the bar
    clusters = np.repeat(np.arange(10), 10)
    clo, chi = bootstrap_ci(lambda ix: values[ix].mean(), len(values), clusters)
    assert chi - clo > hi - lo
    assert bootstrap_ci(lambda ix: values[ix].mean(), len(values)) == (lo, hi)  # fixed seed


def test_identification_summary_error_bars_and_shortlist():
    df = pd.DataFrame({"identifier": "x", "true_id": [1] * 10 + [None],
                       "rank": [0] * 8 + [-1, -1, -1], "name_rank": [0] * 8 + [-1, -1, -1],
                       "confident": [True] * 11,
                       "shortlist_rank": [0] * 8 + [3, -1, -1]})
    row = identification_summary(df, ("identifier",), ci=True).iloc[0]
    assert row["top1_lo"] <= row["top1"] == 0.8 <= row["top1_hi"]
    assert row["shortlist_recall"] == pytest.approx(0.9)       # 9 of 10 labelled shortlisted
    assert row["miss_not_shortlisted"] == pytest.approx(0.1)   # wrong, never shortlisted
    assert row["miss_after_shortlist"] == pytest.approx(0.1)   # wrong, but RANSAC had it
    assert row["fp_confident"] == 1.0 and row["n_negatives"] == 1
    plain = identification_summary(df.drop(columns="shortlist_rank"), ("identifier",)).iloc[0]
    assert "shortlist_recall" not in plain and "top1_lo" not in plain


def test_shortlist_rank_is_logged(harness):
    class Shortlisting(BaseIdentifier):
        def identify(self, rectified_crop, top_k=5):
            return IdentificationResult([2], [1.0], {"confident": True, "shortlist": [2, 1]})

    samples = [H.CropSample("a", 1, image=np.zeros((4, 4, 3), np.uint8)),
               H.CropSample("b", 3, image=np.zeros((4, 4, 3), np.uint8))]
    df = harness.run_identifier("s", Shortlisting(), samples).cards_df()
    assert list(df["shortlist_rank"]) == [1, -1]
    plain = harness.run_identifier("color", ColorIdentifier(), samples[:1]).cards_df()
    assert plain["shortlist_rank"].isna().all()  # identifiers without a shortlist


def test_util_modules_refuse_to_run_standalone():
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    for mod in ("src.utils.config", "src.utils.corruptions", "src.utils.db", "src.utils.device",
                "src.utils.timer", "src.evaluation.harness", "src.evaluation.metrics"):
        out = subprocess.run([sys.executable, "-m", mod], cwd=root, capture_output=True, text=True)
        assert out.returncode == 1 and "library module" in out.stderr, mod


# ==============================================================================
# Logistic fit, mean / ratio error bars, peak memory
# ==============================================================================

def test_logistic_fit_recovers_known_coefficients():
    from src.evaluation.metrics import logistic_fit
    rng = np.random.default_rng(0)
    n = 20000
    flags = rng.integers(0, 2, (n, 2)).astype(float)
    X = np.column_stack([np.ones(n), flags])
    true_beta = np.array([1.0, -2.0, 0.5])
    y = (rng.random(n) < 1 / (1 + np.exp(-X @ true_beta))).astype(float)
    np.testing.assert_allclose(logistic_fit(X, y), true_beta, atol=0.1)


def test_logistic_fit_stays_finite_under_perfect_separation():
    from src.evaluation.metrics import logistic_fit
    # A flag present only on crops that all pass: unpenalized, its coefficient runs to infinity
    X = np.column_stack([np.ones(40), np.r_[np.ones(5), np.zeros(35)]])
    y = np.r_[np.ones(5), (np.arange(35) % 2).astype(float)]
    beta = logistic_fit(X, y)
    assert np.isfinite(beta).all()
    assert beta[1] > 0  # the flag still reads as helping


def test_logistic_fit_intercept_only_is_log_odds():
    from src.evaluation.metrics import logistic_fit
    y = np.r_[np.ones(30), np.zeros(10)]
    beta = logistic_fit(np.ones((40, 1)), y)
    assert beta[0] == pytest.approx(np.log(30 / 10), abs=1e-6)


def test_mean_ci_brackets_mean_and_is_reproducible():
    from src.evaluation.metrics import mean_ci
    values = np.r_[np.ones(70), np.zeros(30)]
    lo, hi = mean_ci(values)
    assert lo <= 0.7 <= hi
    assert 0.55 < lo < 0.7 < hi < 0.85
    assert mean_ci(values) == (lo, hi)  # fixed seed


def test_mean_ci_constant_values_have_zero_width():
    from src.evaluation.metrics import mean_ci
    assert mean_ci(np.ones(25)) == (1.0, 1.0)


def test_mean_ci_clusters_widen_the_interval():
    from src.evaluation.metrics import mean_ci
    # 10 scenes of 10 cards; each scene is all right or all wrong, so the rows aren't independent
    values = np.repeat(np.r_[np.ones(6), np.zeros(4)], 10)
    scenes = np.repeat(np.arange(10), 10)
    lo_rows, hi_rows = mean_ci(values)
    lo_scenes, hi_scenes = mean_ci(values, clusters=scenes)
    assert hi_scenes - lo_scenes > hi_rows - lo_rows


def test_mean_ci_empty_is_nan():
    from src.evaluation.metrics import mean_ci
    lo, hi = mean_ci(np.array([]))
    assert np.isnan(lo) and np.isnan(hi)


def test_ratio_ci_brackets_pooled_ratio():
    from src.evaluation.metrics import ratio_ci
    num = np.array([3, 4, 2, 5, 4, 3, 5, 1])
    den = np.array([4, 5, 3, 5, 5, 4, 6, 2])
    lo, hi = ratio_ci(num, den)
    assert lo <= num.sum() / den.sum() <= hi
    assert ratio_ci(num, den) == (lo, hi)


@pytest.mark.filterwarnings("ignore:All-NaN slice encountered:RuntimeWarning")
def test_ratio_ci_zero_denominator_is_nan():
    from src.evaluation.metrics import ratio_ci
    lo, hi = ratio_ci(np.zeros(5), np.zeros(5))
    assert np.isnan(lo) and np.isnan(hi)


@pytest.mark.parametrize("device", [None, "cpu"])
def test_peak_memory_is_none_off_gpu(device):
    from src.evaluation.metrics import peak_memory_mb, reset_peak_memory
    reset_peak_memory(device)  # no-op, must not raise
    assert peak_memory_mb(device) is None


def test_peak_memory_on_cuda_when_available():
    import torch
    from src.evaluation.metrics import peak_memory_mb, reset_peak_memory
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    reset_peak_memory("cuda")
    x = torch.zeros(1024, 1024, device="cuda")  # 4 MB
    peak = peak_memory_mb("cuda")
    del x
    assert peak is not None and peak >= 4.0
```

### `tests/test_features.py`

```python
"""FeatureIdentifier (SIFT and ORB) on the real indices (data/indices/<algo>.pkl, .faiss, .ids.npy).

A reference scan must verify against its own keypoints and come back as Top-1 (by name: reprints
share art). Also checks the result contract, that inliers / scores / votes line up with the
predictions, that a featureless crop returns nothing, and that exhaustive search agrees with the
shortlist. Skips when the catalog or an index isn't built.
Loader failures (missing / stale / misaligned index) are in test_indices.py.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.identification.features import FeatureIdentifier


def _build(db, algorithm: str, search: str = "shortlist") -> FeatureIdentifier:
    try:
        return FeatureIdentifier(db, algorithm=algorithm, search=search)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


@pytest.fixture(scope="module", params=["sift", "orb"])
def features(request, real_db) -> FeatureIdentifier:
    return _build(real_db, request.param)


def test_reference_scan_finds_itself(features, real_db, reference_samples, check_result):
    for record, crop in reference_samples:
        result = features.identify(crop, top_k=5)
        check_result(result, real_db, 5)
        assert result.predicted_ids, f"{features.algorithm}: nothing verified for {record.simple_name}"
        assert real_db.get_by_id(result.top1_id).simple_name == record.simple_name, (
            f"{features.algorithm}: {record.simple_name} -> "
            f"{real_db.get_by_id(result.top1_id).simple_name}")
        assert result.metadata["confident"] is True


def test_metadata_lines_up_with_predictions(features, reference_samples):
    _, crop = reference_samples[0]
    result = features.identify(crop, top_k=5)
    meta, n = result.metadata, len(result.predicted_ids)
    assert meta["search"] == "shortlist"
    assert meta["keypoints"] > 0
    assert len(meta["inliers"]) == len(meta["good_matches"]) == len(meta["votes"]) == n
    assert all(i >= features.min_inliers for i in meta["inliers"])
    assert meta["inliers"] == sorted(meta["inliers"], reverse=True)
    # RANSAC inliers are a subset of the ratio-test matches
    assert all(g >= i for g, i in zip(meta["good_matches"], meta["inliers"]))
    assert result.scores == pytest.approx(
        [min(1.0, i / features.FULL_SCORE_INLIERS) for i in meta["inliers"]])
    assert meta["confident"] is (n > 0)


def test_top_k_caps_the_predictions(features, real_db, reference_samples, check_result):
    result = features.identify(reference_samples[1][1], top_k=1)
    check_result(result, real_db, 1)
    assert len(result.predicted_ids) == 1


def test_smaller_crop_gives_the_same_card(features, real_db, reference_samples):
    # A card 300 px tall in the frame (180 px is below what ORB / SIFT reliably handle, §7.2)
    for record, crop in reference_samples:
        small = cv2.resize(crop, (215, 300), interpolation=cv2.INTER_AREA)
        result = features.identify(small)
        assert result.predicted_ids, f"{features.algorithm}: nothing verified for {record.simple_name}"
        assert real_db.get_by_id(result.top1_id).simple_name == record.simple_name


def test_featureless_crop_returns_nothing(features, real_db, check_result):
    blank = np.full((503, 360, 3), 128, np.uint8)
    result = features.identify(blank)
    check_result(result, real_db, 5)
    assert result.predicted_ids == [] and result.scores == []
    assert result.metadata["keypoints"] == 0
    assert result.metadata["confident"] is False


def test_exhaustive_search_agrees_with_the_shortlist(real_db, reference_samples):
    # The shortlist approximates exhaustive search. ORB only, one card: exhaustive takes ~8 s
    shortlist = _build(real_db, "orb", "shortlist")
    exhaustive = _build(real_db, "orb", "exhaustive")
    assert exhaustive.global_index is None  # exhaustive never loads the FAISS index
    record, crop = reference_samples[0]
    a, b = shortlist.identify(crop), exhaustive.identify(crop)
    assert b.metadata["search"] == "exhaustive" and "votes" not in b.metadata
    assert real_db.get_by_id(b.top1_id).simple_name == record.simple_name
    assert a.top1_id == b.top1_id
```

### `tests/test_foundation.py`

```python
"""FoundationIdentifier (DINOv3 and RADIO) on the real weights (models/) and indices (data/indices/).

A reference scan's embedding is in the index, so it must come back as Top-1 (by name: reprints
share art) at a cosine similarity of ~1. Also checks the result contract, that scores are the
cosine similarities and `confident` follows min_similarity, that a smaller crop gives the same
card, that batching doesn't change embeddings, and that the GPU and the CPU agree. Runs on
benchmark.yaml's device (CUDA / MPS / CPU). Skips when the catalog, weights or an index is missing.
Loader failures (missing / stale index, devices) are in test_indices.py.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.identification.foundation import FoundationIdentifier
from src.utils.device import clear_memory

SELF_SIMILARITY = 0.98  # FP16 on the GPU vs the index's batched build: ~1 minus rounding


def _build(db, model_name: str, device=None) -> FoundationIdentifier:
    try:
        return FoundationIdentifier(db, model_name=model_name, device=device)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


@pytest.fixture(scope="module", params=["dinov3", "radio"])
def foundation(request, real_db):
    identifier = _build(real_db, request.param)
    yield identifier
    device = identifier.device
    del identifier
    clear_memory(device)  # free GPU memory before the next model loads


def test_reference_scan_finds_itself(foundation, real_db, reference_samples, check_result):
    for record, crop in reference_samples:
        result = foundation.identify(crop, top_k=5)
        check_result(result, real_db, 5)
        name = foundation.model_name
        assert real_db.get_by_id(result.top1_id).simple_name == record.simple_name, (
            f"{name}: {record.simple_name} -> {real_db.get_by_id(result.top1_id).simple_name}")
        assert record.id in result.predicted_ids, f"{name}: {record.simple_name} not in Top-5"
        own = result.scores[result.predicted_ids.index(record.id)]
        assert own >= SELF_SIMILARITY, f"{name}: {record.simple_name} matched itself at {own:.4f}"
        assert result.metadata["confident"] is True


def test_scores_are_cosine_similarities(foundation, reference_samples):
    _, crop = reference_samples[0]
    result = foundation.identify(crop, top_k=10)
    assert len(result.predicted_ids) == 10
    assert result.metadata["similarities"] == result.scores
    assert all(-1.001 <= s <= 1.001 for s in result.scores)
    assert result.metadata["confident"] is (result.scores[0] >= foundation.min_similarity)


@pytest.mark.parametrize("top_k", [1, 3])
def test_returns_exactly_top_k(foundation, real_db, reference_samples, check_result, top_k):
    result = foundation.identify(reference_samples[1][1], top_k=top_k)
    check_result(result, real_db, top_k)
    assert len(result.predicted_ids) == top_k


def test_smaller_crop_gives_the_same_card(foundation, real_db, reference_samples):
    for record, crop in reference_samples:
        small = cv2.resize(crop, (129, 180), interpolation=cv2.INTER_AREA)  # a card 180 px tall
        top1 = real_db.get_by_id(foundation.identify(small).top1_id)
        assert top1.simple_name == record.simple_name


def test_embeddings_are_unit_length_and_fit_the_index(foundation, reference_samples):
    crops = [crop for _, crop in reference_samples[:3]]
    vecs = foundation.extract_embeddings(crops)
    assert vecs.shape == (3, foundation.index.d) and vecs.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)


def test_batching_does_not_change_embeddings(foundation, reference_samples):
    # Batching every card in a frame into one forward pass relies on this
    crops = [crop for _, crop in reference_samples[:4]]
    batched = foundation.extract_embeddings(crops)
    single = np.stack([foundation.extract_embedding(c) for c in crops])
    cosines = np.sum(batched * single, axis=1)
    assert np.all(cosines >= 0.999), f"batched vs single cosine: {cosines}"


def test_gpu_and_cpu_agree(foundation, real_db, reference_samples):
    if str(foundation.device).startswith("cpu"):
        pytest.skip("Running on the CPU already: no GPU to compare against")
    cpu = _build(real_db, foundation.model_name, device="cpu")
    assert str(cpu.device) == "cpu" and cpu.use_fp16 is False
    try:
        for record, crop in reference_samples[:3]:
            cosine = float(foundation.extract_embedding(crop) @ cpu.extract_embedding(crop))
            assert cosine >= 0.99, f"{record.simple_name}: GPU vs CPU cosine {cosine:.4f}"
            assert foundation.identify(crop).top1_id == cpu.identify(crop).top1_id
    finally:
        del cpu
```

### `tests/test_homography.py`

```python
"""Corner ordering and perspective rectification (src/detection/base.py).

Both detectors hand identifiers crops from warp_card, so these pin down its contract: corners
in any order come out [TL, TR, BR, BL], every card is warped to camera.yaml's upright
rectification size (360x503), skew from an angled camera is undone, and a card lying sideways
is turned portrait.

    uv run pytest tests/test_homography.py
"""
from __future__ import annotations

import src  # noqa: F401  (keep above every other project / third-party import)

# isort: split

import itertools  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from src.detection.base import order_corners, warp_card  # noqa: E402
from src.utils.config import load_project_config  # noqa: E402

RECT = load_project_config().camera["rectification"]
CARD_W, CARD_H = int(RECT["target_width"]), int(RECT["target_height"])  # 360 x 503

# BGR marker colors, one per corner of the card as printed
RED, GREEN, BLUE, YELLOW = (0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)


def _make_marker_card(width: int = CARD_W, height: int = CARD_H) -> np.ndarray:
    """A synthetic portrait card with a distinct color block in each corner."""
    card = np.full((height, width, 3), 240, dtype=np.uint8)
    bh, bw = height // 4, width // 4
    # Distinct blocks in each corner catch flips and 90-degree rotations
    card[:bh, :bw] = RED        # Top-left
    card[:bh, -bw:] = GREEN     # Top-right
    card[-bh:, -bw:] = BLUE     # Bottom-right
    card[-bh:, :bw] = YELLOW    # Bottom-left
    return card


def _image_corners(img: np.ndarray) -> np.ndarray:
    """The pixel-center corners of a whole image, [TL, TR, BR, BL].

    warp_card maps the quad onto (0, 0) .. (width - 1, height - 1), so an image's own corner
    pixels are what make the warp an exact identity.
    """
    h, w = img.shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)


def _corner_colors(crop: np.ndarray, inset: int = 20) -> list[tuple[int, ...]]:
    """The crop's color near each corner, [TL, TR, BR, BL]."""
    h, w = crop.shape[:2]
    points = [(inset, inset), (inset, w - inset), (h - inset, w - inset), (h - inset, inset)]
    return [tuple(int(v) for v in crop[y, x]) for y, x in points]


# ── order_corners ─────────────────────────────────────────────────────────────


def test_order_corners_all_permutations() -> None:
    """Any permutation of 4 corners normalizes to [TL, TR, BR, BL]."""
    tl, tr, br, bl = [np.array(p, dtype=np.float32)
                      for p in ([100, 120], [400, 130], [390, 540], [90, 530])]
    expected = np.stack([tl, tr, br, bl])

    for perm in itertools.permutations([tl, tr, br, bl]):
        np.testing.assert_allclose(order_corners(np.stack(perm)), expected, atol=1e-4)


def test_order_corners_near_45_degrees() -> None:
    """A card near 45 degrees, where x + y / y - x sorting picks the same corner twice."""
    center, half_w, half_h = np.array([500.0, 400.0]), 90.0, 126.0
    angle = np.radians(44.0)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    quad = (np.array([[-half_w, -half_h], [half_w, -half_h], [half_w, half_h], [-half_w, half_h]])
            @ rot.T + center).astype(np.float32)

    for perm in itertools.permutations(range(4)):
        ordered = order_corners(quad[list(perm)])
        # Four distinct corners, clockwise on screen, starting at the smallest x + y
        assert len({tuple(p) for p in ordered.round(3)}) == 4
        assert np.argmin(ordered.sum(axis=1)) == 0
        edges = np.roll(ordered, -1, axis=0) - ordered
        nxt = np.roll(edges, -1, axis=0)
        turns = edges[:, 0] * nxt[:, 1] - edges[:, 1] * nxt[:, 0]
        assert np.all(turns > 0)  # image y points down, so a positive turn is clockwise on screen


# ── warp_card ─────────────────────────────────────────────────────────────────


def test_warp_card_identity() -> None:
    """Warping an unrotated card by its own corners preserves content and size."""
    card = _make_marker_card()

    warped, src_pts = warp_card(card, _image_corners(card), CARD_W, CARD_H)

    assert warped.shape == (CARD_H, CARD_W, 3)
    np.testing.assert_allclose(src_pts, _image_corners(card))
    assert _corner_colors(warped) == [RED, GREEN, BLUE, YELLOW]
    assert float(np.mean(np.abs(warped.astype(np.float32) - card.astype(np.float32)))) < 1.0


def test_warp_card_recovers_perspective_skew() -> None:
    """A card projected onto a 1080p table by an angled camera warps back to the original."""
    card = _make_marker_card()
    canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # Where an angled webcam sees the card's corners, [TL, TR, BR, BL]
    table_quad = np.array([[620, 210], [935, 255], [890, 695], [560, 640]], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(_image_corners(card), table_quad)
    projected = cv2.warpPerspective(card, matrix, (1920, 1080))
    mask = cv2.warpPerspective(np.full(card.shape[:2], 255, np.uint8), matrix, (1920, 1080))
    canvas[mask > 0] = projected[mask > 0]

    # Corner order must not matter: the detector hands over corners as the model returns them
    recovered, _ = warp_card(canvas, table_quad[[2, 0, 3, 1]], CARD_W, CARD_H)

    assert recovered.shape == (CARD_H, CARD_W, 3)
    assert _corner_colors(recovered) == [RED, GREEN, BLUE, YELLOW]
    mae = float(np.mean(np.abs(recovered.astype(np.float32) - card.astype(np.float32))))
    assert mae < 12.0


def test_warp_card_turns_sideways_card_portrait() -> None:
    """A card lying sideways (exerted, or a location) warps to the same portrait crop size.

    Four corners can't tell which short side is the card's top, so warp_card always makes a
    quarter turn clockwise: a card turned counter-clockwise comes back upright, and one turned
    clockwise comes back upside down.
    """
    card = _make_marker_card()

    ccw = cv2.rotate(card, cv2.ROTATE_90_COUNTERCLOCKWISE)
    assert ccw.shape[1] > ccw.shape[0]  # landscape on the table
    recovered, _ = warp_card(ccw, _image_corners(ccw), CARD_W, CARD_H)
    assert recovered.shape == (CARD_H, CARD_W, 3)
    assert _corner_colors(recovered) == [RED, GREEN, BLUE, YELLOW]

    cw = cv2.rotate(card, cv2.ROTATE_90_CLOCKWISE)
    recovered, _ = warp_card(cw, _image_corners(cw), CARD_W, CARD_H)
    assert recovered.shape == (CARD_H, CARD_W, 3)
    assert _corner_colors(recovered) == [BLUE, YELLOW, RED, GREEN]  # rotated 180 degrees


def test_warp_card_rejects_degenerate_quad() -> None:
    """Collinear or zero-area corners raise ValueError instead of warping garbage."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    collinear = np.array([[10, 10], [20, 20], [30, 30], [40, 40]], dtype=np.float32)

    with pytest.raises(ValueError):
        warp_card(frame, collinear, CARD_W, CARD_H)
```

### `tests/test_indices.py`

```python
"""Precomputed Stage 2 artifacts (scripts/02a_build_indices.py) must stay aligned 1-to-1 with the
SQLite catalog's card ids, and every identifier must fail cleanly when one is missing or stale.

Part 1 checks the real files in data/indices/ (each test skips if its file isn't built yet).
Part 2 builds tiny indices in a temp folder and checks how the loaders react to them.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import faiss
import numpy as np
import pytest
import torch

from src.identification.features import FeatureIdentifier, build_global_index, write_global_index
from src.identification.foundation import FoundationIdentifier, build_embedding_index, meta_path
from src.identification.phash import PHashIdentifier
from src.utils.config import load_project_config
from src.utils.db import CardDatabase

cfg = load_project_config()
INDICES_DIR = cfg.path("database", "indices_dir")
RECT = cfg.camera["rectification"]
TARGET_SIZE = (int(RECT["target_width"]), int(RECT["target_height"]))
HASH_SIZE = int(cfg.benchmark["identifiers"]["phash"]["hash_size"])
MAX_KEYPOINTS = int(cfg.benchmark["identifiers"]["features"]["max_keypoints"])
DESC_WIDTH = {"sift": 128, "orb": 32}  # SIFT: 128 uint8 values; ORB: 256 bits packed in 32 bytes


def real_index(key: str) -> Path:
    """Path of a real built artifact, skipping the test if it hasn't been built."""
    path = INDICES_DIR / cfg.paths["indices"][key]
    if not path.exists():
        pytest.skip(f"{path.name} not built (run scripts/02a_build_indices.py)")
    return path


@pytest.fixture(scope="module")
def db() -> CardDatabase:
    return CardDatabase(cfg.path("database", "sqlite_path"), project_root=cfg.root_dir)


@pytest.fixture(scope="module")
def db_ids(db: CardDatabase) -> np.ndarray:
    """Every SQLite primary key, ascending (the order 02a_build_indices.py walks the catalog)."""
    return np.array([r.id for r in db.all_records()], dtype=np.int64)


# ═════════════════════════════════════════════════════════════════════════════
# Part 1: real artifacts vs. the SQLite catalog
# ═════════════════════════════════════════════════════════════════════════════


def test_phash_index_aligned_with_sqlite(db_ids: np.ndarray):
    with np.load(real_index("phash")) as data:
        ids, hashes, hash_size = data["ids"], data["hashes"], int(data["hash_size"])

    assert hash_size == HASH_SIZE, "rebuild: benchmark.yaml hash_size changed"
    np.testing.assert_array_equal(ids, db_ids)  # every card, once, in primary-key order
    assert hashes.shape == (len(db_ids), HASH_SIZE ** 2)
    assert set(np.unique(hashes)) <= {0, 1}


@pytest.fixture(scope="module", params=["sift", "orb"])
def feature_pkl(request) -> tuple[str, dict]:
    algorithm = request.param
    with open(real_index(algorithm), "rb") as f:
        return algorithm, pickle.load(f)


def test_feature_index_aligned_with_sqlite(feature_pkl, db_ids: np.ndarray):
    algorithm, data = feature_pkl
    assert data["detector"] == algorithm.upper()
    assert data["max_keypoints"] == MAX_KEYPOINTS
    assert tuple(data["target_size"]) == TARGET_SIZE

    ids = np.array(list(data["cards"]), dtype=np.int64)
    # 02a_build_indices.py only drops a card that yields no keypoints at all, which no Lorcana
    # scan does, so every catalog card must be present exactly once, in primary-key order
    np.testing.assert_array_equal(ids, db_ids)


def test_feature_index_entries_well_formed(feature_pkl):
    algorithm, data = feature_pkl
    for card_id, ref in data["cards"].items():
        pts, desc = ref["pts"], ref["desc"]
        # OpenCV's SIFT keeps every keypoint tied with the last one at the nfeatures cutoff, so
        # it can return a few more than max_keypoints (up to 503 of 500 in the real index)
        limit = MAX_KEYPOINTS + (5 if algorithm == "sift" else 0)
        assert 0 < len(desc) <= limit, f"card {card_id}: {len(desc)} descriptors"
        assert pts.shape == (len(desc), 7), f"card {card_id}: keypoints and descriptors out of step"
        assert desc.shape[1] == DESC_WIDTH[algorithm] and desc.dtype == np.uint8
        # Keypoints lie inside the rectified crop they were detected on
        assert (pts[:, 0] >= 0).all() and (pts[:, 0] <= TARGET_SIZE[0]).all()
        assert (pts[:, 1] >= 0).all() and (pts[:, 1] <= TARGET_SIZE[1]).all()


def test_feature_global_index_aligned_with_pkl(feature_pkl):
    """Row i of {algo}.faiss is a descriptor of card ids[i], following the .pkl's card order."""
    algorithm, data = feature_pkl
    faiss_path = real_index(f"{algorithm}_faiss")
    ids_path = faiss_path.with_suffix(".ids.npy")
    assert ids_path.exists(), f"{ids_path.name} missing next to {faiss_path.name}"

    row_ids = np.load(ids_path)
    expected = np.repeat(np.array(list(data["cards"]), dtype=row_ids.dtype),
                         [len(ref["desc"]) for ref in data["cards"].values()])
    np.testing.assert_array_equal(row_ids, expected)

    read = faiss.read_index if algorithm == "sift" else faiss.read_index_binary
    index = read(str(faiss_path))
    assert index.ntotal == len(row_ids)
    assert index.d == (128 if algorithm == "sift" else 256)  # binary index dims are in bits


@pytest.mark.parametrize("model", ["dinov3", "radio"])
def test_foundation_index_aligned_with_sqlite(model: str, db_ids: np.ndarray):
    faiss_path = real_index(model)
    ids_path = faiss_path.with_suffix(".ids.npy")
    assert ids_path.exists() and meta_path(faiss_path).exists()

    index = faiss.read_index(str(faiss_path))
    ids = np.load(ids_path)
    with open(meta_path(faiss_path), encoding="utf-8") as f:
        meta = json.load(f)

    np.testing.assert_array_equal(ids, db_ids)  # one embedding per card, primary-key order
    assert index.ntotal == len(ids)

    # The sidecar matches the index and the current config (else the identifier refuses it)
    model_cfg = cfg.benchmark["identifiers"]["foundation"][model]
    assert meta == {
        "model": model,
        "input_size": [int(model_cfg["input_width"]), int(model_cfg["input_height"])],
        "target_size": list(TARGET_SIZE),
        "dim": index.d,
    }

    # Rows are L2-normalized, so inner product is cosine similarity
    norms = np.linalg.norm(index.reconstruct_n(0, index.ntotal), axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-4)


def test_foundation_dims_match_models():
    """DINOv3 ViT-S/16 gives a 384-d CLS token; RADIOv2.5-B concatenates its teacher summaries."""
    for model, dim in (("dinov3", 384), ("radio", 2304)):
        path = INDICES_DIR / cfg.paths["indices"][model]
        if path.exists():
            assert faiss.read_index(str(path)).d == dim, model


# ═════════════════════════════════════════════════════════════════════════════
# Part 2: loaders on tiny temp indices
# ═════════════════════════════════════════════════════════════════════════════


@pytest.fixture
def sample_card_ids(db: CardDatabase) -> list[int]:
    """Five real catalog ids, so loaded rows still resolve through the database."""
    return [r.id for r in db.all_records()[:5]]


# mock_paths (an isolated paths.yaml in tmp_path) comes from tests/conftest.py


def mock_index(mock_paths: dict, key: str) -> Path:
    return Path(mock_paths["database"]["indices_dir"]) / mock_paths["indices"][key]


# ── pHash ────────────────────────────────────────────────────────────────────


def write_phash(path: Path, ids: list[int], hash_size: int = HASH_SIZE) -> None:
    rng = np.random.default_rng(0)
    np.savez_compressed(path, ids=np.array(ids, dtype=np.int32),
                        hashes=rng.integers(0, 2, (len(ids), hash_size ** 2), dtype=np.uint8),
                        hash_size=np.int32(hash_size))


def test_phash_loader_keeps_alignment(db, mock_paths, sample_card_ids):
    write_phash(mock_index(mock_paths, "phash"), sample_card_ids)
    ident = PHashIdentifier(db, mock_paths, cfg.benchmark, cfg.camera)
    assert list(ident.reference_ids) == sample_card_ids
    assert ident.reference_hashes.shape == (len(sample_card_ids), HASH_SIZE ** 2)


def test_missing_phash_index_raises(db, mock_paths):
    with pytest.raises(FileNotFoundError, match="pHash index not found"):
        PHashIdentifier(db, mock_paths, cfg.benchmark, cfg.camera)


def test_stale_phash_hash_size_raises(db, mock_paths, sample_card_ids):
    write_phash(mock_index(mock_paths, "phash"), sample_card_ids, hash_size=HASH_SIZE * 2)
    with pytest.raises(ValueError, match="hash_size"):
        PHashIdentifier(db, mock_paths, cfg.benchmark, cfg.camera)


# ── SIFT / ORB ───────────────────────────────────────────────────────────────


def fake_features(algorithm: str, ids: list[int], n_desc: int = 40) -> dict:
    rng = np.random.default_rng(0)
    width = DESC_WIDTH[algorithm]
    return {cid: {"pts": rng.uniform(0, 300, (n_desc, 7)).astype(np.float32),
                  "desc": rng.integers(0, 256, (n_desc, width), dtype=np.uint8)} for cid in ids}


def write_features(mock_paths: dict, algorithm: str, cards: dict, *, row_ids=None,
                   max_keypoints: int = MAX_KEYPOINTS) -> None:
    """Writes the .pkl and its global index + .ids.npy as 02a_build_indices.py does."""
    with open(mock_index(mock_paths, algorithm), "wb") as f:
        pickle.dump({"detector": algorithm.upper(), "max_keypoints": max_keypoints,
                     "target_size": TARGET_SIZE, "cards": cards}, f)
    descriptors = [c["desc"] for c in cards.values()]
    faiss_path = mock_index(mock_paths, f"{algorithm}_faiss")
    write_global_index(build_global_index(algorithm, descriptors, nlist=1), algorithm, faiss_path)
    if row_ids is None:
        row_ids = np.repeat(np.array(list(cards), dtype=np.int32), [len(d) for d in descriptors])
    np.save(faiss_path.with_suffix(".ids.npy"), row_ids)


@pytest.mark.parametrize("algorithm", ["sift", "orb"])
def test_feature_loader_keeps_alignment(db, mock_paths, sample_card_ids, algorithm):
    write_features(mock_paths, algorithm, fake_features(algorithm, sample_card_ids))
    ident = FeatureIdentifier(db, mock_paths, cfg.benchmark, algorithm, cfg.camera, search="shortlist")
    assert ident.reference_ids == sample_card_ids
    assert ident.global_index.ntotal == len(ident.descriptor_owner)
    # Each global row maps back to the card position whose descriptors it came from
    np.testing.assert_array_equal(np.bincount(ident.descriptor_owner),
                                  [len(d) for d in ident.reference_desc])


@pytest.mark.parametrize("algorithm", ["sift", "orb"])
def test_missing_feature_index_raises(db, mock_paths, algorithm):
    with pytest.raises(FileNotFoundError, match="Feature index not found"):
        FeatureIdentifier(db, mock_paths, cfg.benchmark, algorithm, cfg.camera)


@pytest.mark.parametrize("algorithm", ["sift", "orb"])
def test_missing_global_index_raises_only_for_shortlist(db, mock_paths, sample_card_ids, algorithm):
    write_features(mock_paths, algorithm, fake_features(algorithm, sample_card_ids))
    mock_index(mock_paths, f"{algorithm}_faiss").unlink()
    with pytest.raises(FileNotFoundError, match="Global index"):
        FeatureIdentifier(db, mock_paths, cfg.benchmark, algorithm, cfg.camera, search="shortlist")
    # Exhaustive search needs only the .pkl
    ident = FeatureIdentifier(db, mock_paths, cfg.benchmark, algorithm, cfg.camera, search="exhaustive")
    assert ident.global_index is None and ident.reference_ids == sample_card_ids


@pytest.mark.parametrize("algorithm", ["sift", "orb"])
def test_missing_global_ids_raises(db, mock_paths, sample_card_ids, algorithm):
    write_features(mock_paths, algorithm, fake_features(algorithm, sample_card_ids))
    mock_index(mock_paths, f"{algorithm}_faiss").with_suffix(".ids.npy").unlink()
    with pytest.raises(FileNotFoundError, match="ids.npy"):
        FeatureIdentifier(db, mock_paths, cfg.benchmark, algorithm, cfg.camera, search="shortlist")


@pytest.mark.parametrize("algorithm", ["sift", "orb"])
def test_misaligned_global_ids_raise(db, mock_paths, sample_card_ids, algorithm):
    """A stale .ids.npy (cards swapped) would credit descriptors to the wrong card."""
    cards = fake_features(algorithm, sample_card_ids)
    rows = np.repeat(np.array(sample_card_ids[::-1], dtype=np.int32), 40)
    write_features(mock_paths, algorithm, cards, row_ids=rows)
    with pytest.raises(ValueError, match="doesn't match"):
        FeatureIdentifier(db, mock_paths, cfg.benchmark, algorithm, cfg.camera, search="shortlist")


@pytest.mark.parametrize("algorithm", ["sift", "orb"])
def test_global_ids_count_mismatch_raises(db, mock_paths, sample_card_ids, algorithm):
    cards = fake_features(algorithm, sample_card_ids)
    rows = np.repeat(np.array(sample_card_ids, dtype=np.int32), 40)[:-1]  # one row short
    write_features(mock_paths, algorithm, cards, row_ids=rows)
    with pytest.raises(ValueError, match="doesn't match"):
        FeatureIdentifier(db, mock_paths, cfg.benchmark, algorithm, cfg.camera, search="shortlist")


@pytest.mark.parametrize("algorithm", ["sift", "orb"])
def test_stale_feature_settings_raise(db, mock_paths, sample_card_ids, algorithm):
    write_features(mock_paths, algorithm, fake_features(algorithm, sample_card_ids),
                   max_keypoints=MAX_KEYPOINTS + 1)
    with pytest.raises(ValueError, match="max_keypoints"):
        FeatureIdentifier(db, mock_paths, cfg.benchmark, algorithm, cfg.camera)


# ── DINOv3 / RADIO ───────────────────────────────────────────────────────────


@pytest.fixture
def no_model(monkeypatch):
    """Skip loading real weights so only index validation runs."""
    monkeypatch.setattr(FoundationIdentifier, "_load_model", lambda self: None)
    monkeypatch.setattr(FoundationIdentifier, "_normalization", lambda self: (None, None))


def foundation(db, mock_paths, model: str) -> FoundationIdentifier:
    return FoundationIdentifier(db, mock_paths, cfg.benchmark, model_name=model, camera_cfg=cfg.camera)


def write_foundation(mock_paths: dict, model: str, ids: list[int], dim: int, *,
                     n_rows: int | None = None, meta_override: dict | None = None) -> None:
    """Writes .faiss + .ids.npy + .meta.json as 02a_build_indices.py does."""
    rng = np.random.default_rng(0)
    path = mock_index(mock_paths, model)
    faiss.write_index(build_embedding_index(rng.standard_normal((n_rows or len(ids), dim))), str(path))
    np.save(path.with_suffix(".ids.npy"), np.array(ids, dtype=np.int32))
    model_cfg = cfg.benchmark["identifiers"]["foundation"][model]
    meta = {"model": model, "input_size": [int(model_cfg["input_width"]), int(model_cfg["input_height"])],
            "target_size": list(TARGET_SIZE), "dim": dim, **(meta_override or {})}
    meta_path(path).write_text(json.dumps(meta), encoding="utf-8")


@pytest.mark.parametrize("model, dim", [("dinov3", 384), ("radio", 2304)])
def test_foundation_loader_keeps_alignment(db, mock_paths, sample_card_ids, no_model, model, dim):
    write_foundation(mock_paths, model, sample_card_ids, dim)
    ident = foundation(db, mock_paths, model)
    assert list(ident.reference_ids) == sample_card_ids
    assert ident.index.ntotal == len(sample_card_ids) and ident.index.d == dim


@pytest.mark.parametrize("model", ["dinov3", "radio"])
@pytest.mark.parametrize("missing", [".faiss", ".ids.npy", ".meta.json"])
def test_missing_foundation_file_raises(db, mock_paths, sample_card_ids, no_model, model, missing):
    write_foundation(mock_paths, model, sample_card_ids, 384)
    mock_index(mock_paths, model).with_suffix(missing).unlink()
    with pytest.raises(FileNotFoundError, match=f"{model}{missing} not found"):
        foundation(db, mock_paths, model)


@pytest.mark.parametrize("model", ["dinov3", "radio"])
def test_missing_foundation_index_raises(db, mock_paths, no_model, model):
    with pytest.raises(FileNotFoundError, match="not found"):
        foundation(db, mock_paths, model)


@pytest.mark.parametrize("model", ["dinov3", "radio"])
def test_foundation_row_count_mismatch_raises(db, mock_paths, sample_card_ids, no_model, model):
    write_foundation(mock_paths, model, sample_card_ids, 384, n_rows=len(sample_card_ids) + 1)
    with pytest.raises(ValueError, match="rows"):
        foundation(db, mock_paths, model)


@pytest.mark.parametrize("override", [{"dim": 768}, {"input_size": [1, 1]}, {"target_size": [1, 1]},
                                      {"model": "other"}])
def test_stale_foundation_meta_raises(db, mock_paths, sample_card_ids, no_model, override):
    write_foundation(mock_paths, "dinov3", sample_card_ids, 384, meta_override=override)
    with pytest.raises(ValueError, match="was built with"):
        foundation(db, mock_paths, "dinov3")


# ── Device override (dinov3_cpu / radio_cpu) ─────────────────────────────────


@pytest.mark.parametrize("model, dim", [("dinov3", 384), ("radio", 2304)])
def test_foundation_device_cpu_override(db, mock_paths, sample_card_ids, no_model, model, dim):
    """device="cpu" forces the CPU (and FP32) whatever benchmark.yaml or the hardware says,
    while loading the same, still-aligned index."""
    write_foundation(mock_paths, model, sample_card_ids, dim)
    ident = FoundationIdentifier(db, mock_paths, cfg.benchmark, model_name=model,
                                 camera_cfg=cfg.camera, device="cpu")
    assert ident.device.type == "cpu" and ident.use_fp16 is False
    assert list(ident.reference_ids) == sample_card_ids


def test_foundation_device_defaults_to_config(db, mock_paths, sample_card_ids, no_model, monkeypatch):
    """Without the argument, runtime.device from benchmark.yaml decides."""
    write_foundation(mock_paths, "dinov3", sample_card_ids, 384)
    bench = {**cfg.benchmark, "runtime": {**cfg.benchmark["runtime"], "device": "cpu"}}
    assert FoundationIdentifier(db, mock_paths, bench, model_name="dinov3",
                                camera_cfg=cfg.camera).device.type == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    bench["runtime"] = {**bench["runtime"], "device": "auto", "use_fp16": True}
    ident = FoundationIdentifier(db, mock_paths, bench, model_name="dinov3", camera_cfg=cfg.camera)
    assert ident.device.type == "cuda" and ident.use_fp16 is True


def test_foundation_device_override_beats_config(db, mock_paths, sample_card_ids, no_model, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    write_foundation(mock_paths, "dinov3", sample_card_ids, 384)
    bench = {**cfg.benchmark, "runtime": {**cfg.benchmark["runtime"], "device": "cuda"}}
    ident = FoundationIdentifier(db, mock_paths, bench, model_name="dinov3",
                                 camera_cfg=cfg.camera, device="cpu")
    assert ident.device.type == "cpu" and ident.use_fp16 is False


def test_foundation_unavailable_gpu_override_raises(db, mock_paths, sample_card_ids, no_model, monkeypatch):
    """Asking for a GPU the machine lacks fails loudly instead of quietly timing the CPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    write_foundation(mock_paths, "dinov3", sample_card_ids, 384)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        FoundationIdentifier(db, mock_paths, cfg.benchmark, model_name="dinov3",
                             camera_cfg=cfg.camera, device="cuda")
```

### `tests/test_occlusion.py`

```python
"""Verify occlusion masking: which of two overlapping cards is on top, and how the lower one is masked.

Draws synthetic frames (bordered cards with noisy art on a dark table), so it needs no data or models.

    uv run pytest tests/test_occlusion.py
"""
from __future__ import annotations

import src  # noqa: F401  (keep above every other project / third-party import)

# isort: split

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from src.detection.base import DetectedCard, warp_card  # noqa: E402
from src.detection.occlusion import (  # noqa: E402
    crop_homography,
    edge_visibility,
    mask_overlapping_cards,
    stacking_pairs,
)

FRAME_W, FRAME_H = 1000, 700
CROP_W, CROP_H = 360, 503
BORDER = 14


def rect_quad(x: float, y: float, w: float = 250, h: float = 350) -> np.ndarray:
    """[TL, TR, BR, BL] corners of an upright w x h card at (x, y)."""
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float32)


def draw_card(frame: np.ndarray, quad: np.ndarray, border_color, seed: int) -> None:
    """A card as the detectors see one: a flat colored border around busy art."""
    x0, y0 = quad.min(axis=0).astype(int)
    x1, y1 = quad.max(axis=0).astype(int)
    frame[y0:y1, x0:x1] = border_color
    rng = np.random.default_rng(seed)
    art = rng.integers(0, 256, (y1 - y0 - 2 * BORDER, x1 - x0 - 2 * BORDER, 3), dtype=np.uint8)
    frame[y0 + BORDER:y1 - BORDER, x0 + BORDER:x1 - BORDER] = cv2.resize(
        art[::8, ::8], (art.shape[1], art.shape[0]), interpolation=cv2.INTER_NEAREST)


def table() -> np.ndarray:
    return np.full((FRAME_H, FRAME_W, 3), 35, np.uint8)


def detected(frame: np.ndarray, quad: np.ndarray, confidence: float = 1.0) -> DetectedCard:
    crop, corners = warp_card(frame, quad, CROP_W, CROP_H)
    return DetectedCard(rectified_crop=crop, quad_points=corners, confidence=confidence)


@pytest.fixture
def stacked():
    """Card 0 lies underneath; card 1 is drawn over its lower-right corner."""
    bottom, top = rect_quad(150, 100), rect_quad(300, 250)
    frame = table()
    draw_card(frame, bottom, (230, 230, 230), seed=1)
    draw_card(frame, top, (20, 200, 240), seed=2)
    return frame, bottom, top


# ── stacking_pairs ───────────────────────────────────────────────────────────

def test_top_card_is_found_in_either_input_order(stacked) -> None:
    frame, bottom, top = stacked
    assert stacking_pairs(frame, [bottom, top]) == [(1, 0)]
    assert stacking_pairs(frame, [top, bottom]) == [(0, 1)]


def test_fewer_than_two_quads_have_no_pairs(stacked) -> None:
    frame, bottom, _ = stacked
    assert stacking_pairs(frame, []) == []
    assert stacking_pairs(frame, [bottom]) == []


def test_separate_cards_have_no_pairs() -> None:
    a, b = rect_quad(50, 100), rect_quad(600, 100)
    frame = table()
    draw_card(frame, a, (230, 230, 230), seed=1)
    draw_card(frame, b, (20, 200, 240), seed=2)
    assert stacking_pairs(frame, [a, b]) == []


def test_tiny_overlap_is_ignored() -> None:
    # 2 px of overlap along one edge: far below MIN_OVERLAP_FRACTION of a card
    a, b = rect_quad(100, 100), rect_quad(348, 100)
    frame = table()
    draw_card(frame, a, (230, 230, 230), seed=1)
    draw_card(frame, b, (20, 200, 240), seed=2)
    assert stacking_pairs(frame, [a, b]) == []


# ── edge_visibility ──────────────────────────────────────────────────────────

def test_top_cards_edge_shows_more_than_the_hidden_one(stacked) -> None:
    frame, bottom, top = stacked
    img = cv2.GaussianBlur(frame, (5, 5), 0).astype(np.float32)
    vis_top = edge_visibility(img, top, bottom)
    vis_bottom = edge_visibility(img, bottom, top)
    assert vis_top is not None and vis_bottom is not None
    assert vis_top > vis_bottom


def test_edge_visibility_is_none_when_outline_never_enters_other() -> None:
    a, b = rect_quad(50, 100), rect_quad(600, 100)
    frame = table()
    draw_card(frame, a, (230, 230, 230), seed=1)
    img = frame.astype(np.float32)
    assert edge_visibility(img, a, b) is None


# ── crop_homography ──────────────────────────────────────────────────────────

def test_crop_homography_maps_quad_onto_crop_corners(stacked) -> None:
    frame, bottom, _ = stacked
    card = detected(frame, bottom)
    mapped = cv2.perspectiveTransform(card.quad_points.reshape(-1, 1, 2), crop_homography(card))
    expected = np.array([[0, 0], [CROP_W - 1, 0], [CROP_W - 1, CROP_H - 1], [0, CROP_H - 1]], np.float32)
    np.testing.assert_allclose(mapped.reshape(4, 2), expected, atol=1e-3)


# ── mask_overlapping_cards ───────────────────────────────────────────────────

def test_lower_card_is_masked_and_top_card_is_untouched(stacked) -> None:
    frame, bottom, top = stacked
    cards = [detected(frame, bottom), detected(frame, top)]
    top_before = cards[1].rectified_crop.copy()

    assert mask_overlapping_cards(frame, cards) is cards

    low, high = cards
    assert low.metadata["occluded_by"] == [1]
    assert high.metadata["occluded_by"] == []
    assert high.metadata["visible_fraction"] == 1.0
    assert (high.visible_mask == 255).all()
    np.testing.assert_array_equal(high.rectified_crop, top_before)

    # The top card covers the bottom card's lower-right 100x200 of 250x350 (~23%); dilation
    # grows the mask a little past that
    assert 0.70 < low.metadata["visible_fraction"] < 0.77
    assert low.visible_mask.shape == (CROP_H, CROP_W)
    assert low.rectified_crop.shape == (CROP_H, CROP_W, 3)
    assert (low.rectified_crop[low.visible_mask == 0] == 0).all()
    # The hidden area is the crop's lower-right; its upper-left stays visible
    assert low.visible_mask[-5, -5] == 0
    assert low.visible_mask[5, 5] == 255


def test_lone_card_gets_a_full_mask(stacked) -> None:
    frame, bottom, _ = stacked
    cards = mask_overlapping_cards(frame, [detected(frame, bottom)])
    assert cards[0].metadata == {"occluded_by": [], "visible_fraction": 1.0}
    assert (cards[0].visible_mask == 255).all()


def test_empty_list_is_returned_unchanged() -> None:
    assert mask_overlapping_cards(table(), []) == []
```

### `tests/test_ocr_crops.py`

```python
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pytest

from src.identification.ocr import OCRIdentifier
from src.utils.config import load_project_config
from src.utils.db import CardDatabase, CardRecord

cfg = load_project_config()
TARGET_SIZE = (cfg.camera["rectification"]["target_width"], cfg.camera["rectification"]["target_height"])
# Name crops from test_title_box_lines_up_in_every_set are saved here for a visual check
MONTAGE_PATH = cfg.root_dir / "results" / "test_ocr_crops" / "name_crops.png"


@pytest.fixture(scope="module")
def ocr_setup():
    """Load config, database, and OCRIdentifier once for the test module."""
    sqlite_path = cfg.resolve_path(cfg.paths["database"]["sqlite_path"])
    db = CardDatabase(sqlite_path, cfg.root_dir)
    identifier = OCRIdentifier(db, cfg.paths, cfg.camera, cfg.benchmark)
    return db, identifier


@pytest.fixture(scope="module")
def location_ids() -> set:
    # The database doesn't store card types, so read which cards are locations from the catalog
    with open(cfg.path("database", "raw_catalog_json"), encoding="utf-8") as f:
        return {c["id"] for c in json.load(f)["cards"] if c.get("type") == "Location"}


def load_rectified(db: CardDatabase, record: CardRecord, is_location: bool = False) -> np.ndarray:
    """A reference scan as the detector would hand it over: upright, at the rectified size."""
    image_path = db.resolve_image_path(record)
    assert image_path.exists(), f"Reference image missing on disk: {image_path}"
    img = cv2.imread(str(image_path))
    assert img is not None, f"Failed to load image via OpenCV: {image_path}"
    if is_location:
        # Locations are scanned sideways; the detector turns them so the name is legible
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        return cv2.resize(img, TARGET_SIZE[::-1], interpolation=cv2.INTER_AREA)
    return cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_AREA)


def cards_per_set(db: CardDatabase, skip: set, n: int) -> Dict[str, List[CardRecord]]:
    """The n lowest-id non-location cards in each image folder (one folder per set)."""
    by_set: Dict[str, List[CardRecord]] = {}
    for rec in db.all_records():
        cards = by_set.setdefault(Path(rec.image_path).parent.name, [])
        if rec.id not in skip and len(cards) < n:
            cards.append(rec)
    return by_set


def test_ocr_identifies_exact_reference_crop(ocr_setup) -> None:
    """Feed a pristine reference card into OCRIdentifier and verify it matches top-1."""
    db, identifier = ocr_setup
    records = db.all_records()
    assert len(records) > 0, "Database must not be empty to test OCR crops."

    # Pick the first reference card in the database
    sample = records[0]
    crop = load_rectified(db, sample)

    # Run Stage 2 identification
    result = identifier.identify(crop, top_k=5)

    assert result.predicted_ids, f"OCRIdentifier returned empty predictions. metadata: {result.metadata}"
    # OCR reads only the name, and reprints share it, so compare names rather than ids
    top1 = db.get_by_id(result.top1_id)
    assert top1.simple_name == sample.simple_name, (
        f"Top-1 mismatch for '{sample.simple_name}': got '{top1.simple_name}' "
        f"(score: {result.top1_score}), metadata: {result.metadata}"
    )
    assert result.top1_score is not None
    assert result.top1_score > 0.8, f"OCR confidence score too low: {result.top1_score}"
    assert result.metadata["confident"]


def test_title_box_lines_up_in_every_set(ocr_setup, location_ids) -> None:
    """The title box must land on the name banner in every set's frame design.

    Reads up to 5 cards per set and fails a set when most of them misread. A few special-art
    cards (e.g. some challenge2 / cc1 full-art frames) print the name lower than the standard
    banner, so a single miss is reported but tolerated. Every read name crop is saved as a
    montage (results/test_ocr_crops/name_crops.png) to check by eye.
    """
    db, identifier = ocr_setup
    failures: List[str] = []
    tolerated: List[str] = []
    tiles: List[np.ndarray] = []
    for set_name, recs in sorted(cards_per_set(db, location_ids, n=5).items()):
        misses = []
        for rec in recs:
            crop = load_rectified(db, rec)
            result = identifier.identify(crop, top_k=5)
            read = db.get_by_id(result.top1_id).simple_name if result.top1_id else None
            ok = read == rec.simple_name
            if not ok:
                misses.append(f"'{rec.simple_name}' read {result.metadata['raw_text']!r} -> '{read}'")

            tile = cv2.resize(identifier.crop_name(crop), (480, 60), interpolation=cv2.INTER_AREA)
            label = np.zeros((22, 480, 3), np.uint8)
            text = f"{set_name}: {result.metadata['raw_text']}".encode("ascii", "replace").decode()
            cv2.putText(label, text[:70], (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (80, 220, 80) if ok else (0, 0, 255), 1, cv2.LINE_AA)
            tiles.append(np.vstack([tile, label]))

        if recs and len(misses) * 2 > len(recs):
            failures.append(f"{set_name}: {len(misses)}/{len(recs)} misread: " + "; ".join(misses))
        elif misses:
            tolerated += [f"{set_name}: {m}" for m in misses]

    MONTAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(MONTAGE_PATH), np.vstack(tiles))
    if tolerated:
        print("Tolerated single-card misreads (special frames):\n  " + "\n  ".join(tolerated))
    assert not failures, (f"Title box misses most cards in {len(failures)} set(s) "
                          f"(see {MONTAGE_PATH}):\n" + "\n".join(failures))


def test_location_title_box_lines_up(ocr_setup, location_ids) -> None:
    """Locations are landscape once upright and use location_title_box."""
    db, identifier = ocr_setup
    locations = [rec for rec in db.all_records() if rec.id in location_ids]
    assert locations, "No location cards found in the catalog."

    sample = locations[0]
    crop = load_rectified(db, sample, is_location=True)
    result = identifier.identify(crop, top_k=5, is_location=True)
    top1 = db.get_by_id(result.top1_id) if result.top1_id else None
    assert top1 is not None and top1.simple_name == sample.simple_name, (
        f"Location '{sample.simple_name}' misread: {result.metadata}")


@pytest.mark.parametrize("card_height", [503, 300])
def test_accuracy_on_reference_sample(ocr_setup, location_ids, card_height: int) -> None:
    """Top-1 name accuracy on 100 reference cards, at full rectified size and as a card
    ~300 px tall in a webcam frame would be (downscaled, then rectified back up)."""
    db, identifier = ocr_setup
    records = [r for r in db.all_records() if r.id not in location_ids]
    sample = records[:: max(1, len(records) // 100)][:100]

    misses = []
    for rec in sample:
        crop = load_rectified(db, rec)
        small = (round(card_height * TARGET_SIZE[0] / TARGET_SIZE[1]), card_height)
        crop = cv2.resize(cv2.resize(crop, small, interpolation=cv2.INTER_AREA), TARGET_SIZE)
        result = identifier.identify(crop, top_k=5)
        if result.top1_id is None or db.get_by_id(result.top1_id).simple_name != rec.simple_name:
            misses.append(f"{rec.simple_name!r} read as {result.metadata['raw_text']!r}")

    accuracy = 1 - len(misses) / len(sample)
    assert accuracy >= 0.9, f"Top-1 accuracy {accuracy:.0%} at {card_height}px; misses: {misses[:10]}"
```

### `tests/test_ocr_text.py`

```python
"""Verify the OCR identifier's text handling: name cleaning, edit distance and ranking.

Builds the identifier without loading RapidOCR (its _read is stubbed), so it needs no models.

    uv run pytest tests/test_ocr_text.py
"""
from __future__ import annotations

import src  # noqa: F401  (keep above every other project / third-party import)

# isort: split

from typing import List  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from src.identification.ocr import OCRIdentifier  # noqa: E402
from src.utils.config import load_project_config  # noqa: E402
from src.utils.db import CardRecord  # noqa: E402

CFG = load_project_config()

CATALOG = [
    (1, "tanana wise woman"),
    (2, "tangle"),
    (3, "mr smee bumbling mate"),
    (4, "mickey mouse brave little tailor"),
    (5, "mickey mouse true friend"),
    (6, "felix fixer"),
]


def make_identifier(read_text: str, names: List[tuple] = CATALOG, max_edit_distance: int = 3) -> OCRIdentifier:
    """An OCRIdentifier with a fixed catalog whose OCR always reads `read_text`."""
    ocr = OCRIdentifier.__new__(OCRIdentifier)
    ocr.upscale, ocr.padding = 1, 0
    ocr.regions = CFG.camera["ocr_regions"]
    ocr.max_edit_distance = max_edit_distance
    ocr.name_index = {name: CardRecord(id=i, simple_name=name, image_path=f"{i}.png")
                      for i, name in names}
    ocr._names = list(ocr.name_index)
    ocr._read = lambda crop: read_text
    return ocr


CARD = np.full((503, 360, 3), 200, np.uint8)


# ── _clean_name ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw, expected", [
    ("Mr. Smee 3", "mr smee"),
    ("Pongo OL' RASCAL", "pongo ol' rascal"),
    ("Pongo OL’ RASCAL", "pongo ol' rascal"),
    ("‘Tis", "'tis"),
    ("Félix  Fixer", "felix fixer"),
    ("4 Elsa 2 Spirit of Winter 5", "elsa spirit of winter"),
    ("Hei-Hei & Friends*", "hei-hei & friends*"),
    ("Stitch, Rock Star!", "stitch rock star"),
    ("  spaced   out  ", "spaced out"),
    ("Goofy3", "goofy3"),  # digits inside a word are kept: only whole-number words are cost/stats
    ("7 8", ""),
    ("", ""),
])
def test_clean_name_matches_simple_name_format(raw, expected) -> None:
    assert OCRIdentifier._clean_name(raw) == expected


# ── _distance ────────────────────────────────────────────────────────────────

def test_exact_name_has_zero_distance() -> None:
    assert OCRIdentifier._distance("tangle", "tangle") == 0


def test_name_without_subtitle_matches_its_card_over_a_similar_short_name() -> None:
    # "tanana" vs "tanana wise woman" is 11 edits whole, but 0 + PREFIX_PENALTY by prefix
    to_tanana = OCRIdentifier._distance("tanana", "tanana wise woman")
    to_tangle = OCRIdentifier._distance("tanana", "tangle")
    assert to_tanana == OCRIdentifier.PREFIX_PENALTY
    assert to_tanana < to_tangle


def test_complete_read_beats_prefix_match() -> None:
    # "mickey mouse" is a full card name and a prefix of another: the full name must win
    assert OCRIdentifier._distance("mickey mouse", "mickey mouse") < \
        OCRIdentifier._distance("mickey mouse", "mickey mouse true friend")


def test_longer_query_is_not_prefix_matched() -> None:
    # The query has more words than the name: plain Levenshtein only
    assert OCRIdentifier._distance("tangle extra", "tangle") == len(" extra")


# ── identify ─────────────────────────────────────────────────────────────────

def test_exact_read_is_top1_and_confident() -> None:
    result = make_identifier("Tangle 4").identify(CARD, top_k=3)
    assert result.top1_id == 2
    assert result.top1_score == 1.0
    assert result.metadata["raw_text"] == "Tangle 4"
    assert result.metadata["query"] == "tangle"
    assert result.metadata["distances"][0] == 0
    assert result.metadata["confident"] is True
    assert len(result.predicted_ids) == 3
    assert result.scores == sorted(result.scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in result.scores)


def test_small_misread_is_still_confident() -> None:
    result = make_identifier("Mr Snee Bumbling Mate").identify(CARD)
    assert result.top1_id == 3
    assert result.metadata["distances"][0] == 1
    assert result.metadata["confident"] is True


def test_tied_top_match_is_not_confident() -> None:
    # "mickey mouse" alone matches both Mickey versions by prefix equally
    result = make_identifier("Mickey Mouse").identify(CARD)
    assert set(result.predicted_ids[:2]) == {4, 5}
    assert result.metadata["distances"][0] == result.metadata["distances"][1]
    assert result.metadata["confident"] is False


def test_far_read_is_not_confident() -> None:
    result = make_identifier("zzzzzzzz qqqq", max_edit_distance=2).identify(CARD)
    assert result.metadata["distances"][0] > 2
    assert result.metadata["confident"] is False


@pytest.mark.parametrize("text", ["", "3 5"])
def test_unreadable_banner_returns_empty_result(text) -> None:
    result = make_identifier(text).identify(CARD)
    assert result.predicted_ids == []
    assert result.top1_id is None
    assert result.metadata["confident"] is False


def test_top_k_larger_than_catalog() -> None:
    result = make_identifier("tangle").identify(CARD, top_k=50)
    assert len(result.predicted_ids) == len(CATALOG)


def test_location_uses_its_own_name_region() -> None:
    ocr = make_identifier("tangle")
    portrait = ocr.crop_name(CARD)
    landscape = ocr.crop_name(np.zeros((360, 503, 3), np.uint8), is_location=True)
    assert portrait.size and landscape.size
    assert ocr.regions["title_box"] != ocr.regions["location_title_box"]
```

### `tests/test_phash.py`

```python
"""PHashIdentifier on the real pHash index (data/indices/phash_table.npz).

A reference scan goes through the same resize and hash as scripts/02a_build_indices.py, so it
must find its own hash at distance 0. Also checks the result contract, that scores and the
`confident` flag follow the documented formulas, and that size, colour and repeat calls don't
change the answer. Skips when the catalog or the index isn't built.
Loader failures (missing / stale index) are in test_indices.py.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.identification.phash import PHashIdentifier


@pytest.fixture(scope="module")
def phash(real_db) -> PHashIdentifier:
    try:
        return PHashIdentifier(real_db)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


def test_reference_scan_finds_itself(phash, real_db, reference_samples, check_result):
    for record, crop in reference_samples:
        result = phash.identify(crop, top_k=5)
        check_result(result, real_db, 5)
        distances = result.metadata["distances"]
        # Its own hash is in the index, so Top-1 is an exact match. An identical-art reprint
        # with the same hash can rank first (ties keep catalog order), so check the name and
        # that the card itself is among the exact matches.
        assert distances[0] == 0, f"{record.simple_name}: Top-1 distance {distances[0]}"
        assert record.id in result.predicted_ids, f"{record.simple_name} not in Top-5"
        assert distances[result.predicted_ids.index(record.id)] == 0
        assert real_db.get_by_id(result.top1_id).simple_name == record.simple_name
        assert result.metadata["confident"] is True


def test_scores_and_confident_follow_the_distances(phash, reference_samples):
    _, crop = reference_samples[0]
    result = phash.identify(crop, top_k=10)
    distances = result.metadata["distances"]
    assert len(distances) == len(result.predicted_ids) == 10
    assert all(type(d) is int and 0 <= d <= phash.max_bits for d in distances)
    assert distances == sorted(distances)
    assert result.scores == pytest.approx([1.0 - d / phash.max_bits for d in distances])
    assert result.metadata["confident"] is (distances[0] <= phash.max_hamming_distance)


@pytest.mark.parametrize("top_k", [1, 3, 10])
def test_returns_exactly_top_k(phash, real_db, reference_samples, check_result, top_k):
    # Brute force over every card, so there are always top_k candidates
    result = phash.identify(reference_samples[1][1], top_k=top_k)
    check_result(result, real_db, top_k)
    assert len(result.predicted_ids) == top_k


def test_smaller_and_grayscale_crops_give_the_same_card(phash, real_db, reference_samples):
    for record, crop in reference_samples:
        small = cv2.resize(crop, (129, 180), interpolation=cv2.INTER_AREA)  # a card 180 px tall
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        for variant in (small, gray):
            top1 = real_db.get_by_id(phash.identify(variant).top1_id)
            assert top1.simple_name == record.simple_name


def test_same_crop_same_answer(phash, reference_samples):
    _, crop = reference_samples[2]
    a, b = phash.identify(crop), phash.identify(crop.copy())
    assert (a.predicted_ids, a.scores, a.metadata) == (b.predicted_ids, b.scores, b.metadata)


def test_noise_is_not_confident(phash, real_db, check_result):
    noise = np.random.default_rng(0).integers(0, 256, (503, 360, 3), dtype=np.uint8)
    result = phash.identify(noise)
    check_result(result, real_db, 5)
    assert result.metadata["distances"][0] > phash.max_hamming_distance
    assert result.metadata["confident"] is False
```

### `tests/test_synthetic.py`

```python
"""Verify scripts/02b_generate_detector_scenes.py: exact OBB labels, card-free scenes, overlap
limits and reproducible scenes."""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

# The script's name starts with a digit, so load it from its file rather than `import`
_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "02b_generate_detector_scenes.py"
_spec = importlib.util.spec_from_file_location("generate_detector_scenes", _SCRIPT)
gen = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = gen  # dataclasses look their module up while it executes
_spec.loader.exec_module(gen)

SMALL = gen.SceneSettings(imgsz=480, max_cards=6)


@pytest.fixture(scope="module")
def card_paths(tmp_path_factory) -> list[Path]:
    """Solid-red stand-in scans: a card is easy to find by its colour in the scene."""
    folder = tmp_path_factory.mktemp("scans")
    paths = []
    for i in range(8):
        path = folder / f"{i}.jpg"
        cv2.imwrite(str(path), np.full((280, 200, 3), (0, 0, 255), np.uint8))
        paths.append(path)
    return paths


def test_rounded_card_clears_corners_only():
    rgba = gen.create_rounded_card_rgba(np.full((200, 140, 3), 255, np.uint8), 0.07)
    alpha = rgba[:, :, 3]
    assert rgba.shape == (200, 140, 4)
    assert alpha[0, 0] == 0 and alpha[-1, -1] == 0 and alpha[0, -1] == 0 and alpha[-1, 0] == 0
    assert alpha[100, 70] == 255 and alpha[0, 70] == 255 and alpha[100, 0] == 255


def test_label_line_is_normalized_obb():
    quad = np.array([[10, 20], [110, 20], [110, 160], [10, 160]], np.float32)
    fields = gen.obb_label_line(quad, 200, 400).split()
    assert fields[0] == "0" and len(fields) == 9
    np.testing.assert_allclose([float(v) for v in fields[1:]],
                               [0.05, 0.05, 0.55, 0.05, 0.55, 0.4, 0.05, 0.4], atol=1e-6)


def test_labels_match_where_cards_are_drawn(card_paths):
    """Inside every label the scene is red (the card); labels stay inside the image."""
    settings = replace(SMALL, empty_scene_probability=0.0, max_covered_fraction=0.0,
                       sleeve_probability=0.0, glare_probability=0.0)
    for index in range(10):
        image, record = gen.render_scene(index, 7, card_paths, [], settings)
        h, w = image.shape[:2]
        assert (record["width"], record["height"]) == (w, h)
        assert record["cards"], "a scene with cards was expected"
        for card in record["cards"]:
            quad = np.array(card["quad"], np.float32)
            assert (quad >= -1).all() and (quad[:, 0] <= w + 1).all() and (quad[:, 1] <= h + 1).all()
            # Shrink toward the centre to stay clear of the anti-aliased rounded edge
            inner = (quad - quad.mean(axis=0)) * 0.6 + quad.mean(axis=0)
            mask = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(mask, np.round(inner).astype(np.int32), 1)
            b, g, r = cv2.mean(image, mask)[:3]
            assert r > g + 60 and r > b + 60, f"scene {index}: label is not on a card"
        assert len(gen.scene_labels(record).splitlines()) == len(record["cards"])


def test_empty_scenes_have_no_labels(card_paths):
    settings = replace(SMALL, empty_scene_probability=1.0)
    _, record = gen.render_scene(0, 1, card_paths, [], settings)
    assert record["cards"] == [] and gen.scene_labels(record) == ""


def test_scenes_are_reproducible(card_paths):
    a, rec_a = gen.render_scene(3, 11, card_paths, [], SMALL)
    b, rec_b = gen.render_scene(3, 11, card_paths, [], SMALL)
    c, _ = gen.render_scene(4, 11, card_paths, [], SMALL)
    assert np.array_equal(a, b) and rec_a == rec_b
    assert a.shape != c.shape or not np.array_equal(a, c)


def test_placed_cards_respect_overlap_limit():
    import random
    settings = replace(SMALL, max_covered_fraction=0.2)
    quads = gen.place_cards(480, 480, 12, settings, random.Random(5))
    assert quads and max(gen.covered_fractions(quads)) <= 0.2


@pytest.mark.parametrize("layout", ["scatter", *gen.OVERLAP_LAYOUTS])
def test_every_layout_keeps_cards_in_frame_and_under_overlap_limit(layout):
    import random
    settings = replace(SMALL, max_covered_fraction=0.55)
    for seed in range(5):
        quads = gen.place_cards(480, 640, 12, settings, random.Random(seed), layout)
        assert quads and max(gen.covered_fractions(quads)) <= 0.55
        for quad in quads:
            assert (quad >= 0).all() and (quad[:, 0] <= 480).all() and (quad[:, 1] <= 640).all()


def test_overlap_layouts_overlap_more_than_scatter():
    import random
    settings = replace(SMALL, max_covered_fraction=0.55)

    def mean_cover(layout: str) -> float:
        covers = [f for seed in range(20)
                  for f in gen.covered_fractions(gen.place_cards(640, 640, 10, settings,
                                                                 random.Random(seed), layout))]
        return float(np.mean(covers))

    assert mean_cover("cluster") > mean_cover("scatter")


def test_occluders_respect_overlap_limit():
    import random
    settings = replace(SMALL, max_covered_fraction=0.4, occluder_probability=1.0)
    found = 0
    for seed in range(10):
        rng = random.Random(seed)
        quads = gen.place_cards(640, 640, 8, settings, rng, "cluster")
        occluders = gen.place_occluders(quads, settings, rng)
        found += len(occluders)
        shapes = [*quads, *(o["poly"] for o in occluders)]
        assert max(gen.covered_fractions(shapes)[:len(quads)]) <= 0.4
    assert found, "occluder_probability=1 should place some occluders"


def test_scene_record_lists_layout_and_occluders(card_paths):
    settings = replace(SMALL, empty_scene_probability=0.0, occluder_probability=1.0,
                       overlap_layout_probability=1.0)
    image, record = gen.render_scene(2, 9, card_paths, [], settings)
    assert record["layout"] in gen.OVERLAP_LAYOUTS
    assert all(o["kind"] in gen.OCCLUDER_KINDS for o in record["occluders"])
    assert gen.draw_labels(image, record).shape == image.shape


def test_dataset_yaml_lists_all_three_splits(tmp_path):
    text = gen.write_dataset_yaml(tmp_path).read_text(encoding="utf-8")
    for split in ("train", "val", "test"):
        assert f"{split}: {split}/images" in text


def test_covered_fractions():
    square = lambda x, y: np.array([[x, y], [x + 100, y], [x + 100, y + 100], [x, y + 100]], np.float32)
    first, second = gen.covered_fractions([square(0, 0), square(70, 0)])
    assert first == pytest.approx(0.3) and second == 0.0


def test_canvas_sizes_keep_long_side_and_multiples_of_32():
    import random
    rng = random.Random(0)
    for _ in range(20):
        w, h = gen.canvas_size(1024, rng)
        assert max(w, h) == 1024 and w % 32 == 0 and h % 32 == 0


def test_settings_reject_bad_values():
    with pytest.raises(ValueError):
        gen.SceneSettings(max_cards=0).validate()
    with pytest.raises(ValueError):
        gen.SceneSettings(sleeve_probability=1.5).validate()


@pytest.fixture(scope="module")
def photos(tmp_path_factory) -> list[Path]:
    """Two small stand-in background photos with a recognisable colour gradient."""
    folder = tmp_path_factory.mktemp("backgrounds")
    paths = []
    for i, color in enumerate(((40, 160, 40), (160, 40, 160))):
        img = np.zeros((300, 400, 3), np.uint8)
        img[:] = color
        img[:, :, 0] = np.linspace(0, 255, 400, dtype=np.uint8)[None, :]
        path = folder / f"bg_{i}.png"
        cv2.imwrite(str(path), img)
        paths.append(path)
    return paths


def test_background_mix_follows_photo_probability(photos):
    import random
    def sources(probability, use_photos=True):
        out = []
        for i in range(200):
            rng = random.Random(i)
            image, source = gen.make_background(photos if use_photos else [], 96, 64, probability, rng)
            assert image.shape == (64, 96, 3) and image.dtype == np.uint8
            out.append(source.split(":")[0])
        return out

    assert set(sources(1.0)) == {"photo"}
    all_synthetic = sources(0.0)
    assert "photo" not in all_synthetic
    # Photo-based synthetic styles join the generated ones when photos exist
    assert {"photo_recolor", "photo_collage", "synthetic"} <= set(all_synthetic)
    half = sources(0.5)
    assert 70 <= half.count("photo") <= 130
    # Without photos, every background is generated
    assert set(sources(0.5, use_photos=False)) == {"synthetic"}


def test_recolor_and_collage_change_the_photo(photos):
    import random
    rng = random.Random(3)
    crop = gen.photo_crop(gen.load_photo(photos[0]), 120, 80, rng)
    recolored = gen.recolor_photo(crop, rng)
    assert recolored.shape == crop.shape and not np.array_equal(recolored, crop)
    collage = gen.photo_collage(photos, 120, 80, rng)
    assert collage.shape == (80, 120, 3)


def test_settings_reject_bad_photo_probability():
    with pytest.raises(ValueError):
        gen.SceneSettings(photo_background_probability=-0.1).validate()


def test_unreadable_and_tiny_backgrounds_are_skipped(tmp_path, photos):
    broken = tmp_path / "page_script.jpg"
    broken.write_text("not an image")
    icon = tmp_path / "icon.jpg"
    cv2.imwrite(str(icon), np.zeros((110, 110, 3), np.uint8))
    usable, skipped = gen.usable_photos([photos[0], broken, icon])
    assert usable == [photos[0]]
    assert {p.name: reason.split()[0] for p, reason in skipped} == {"page_script.jpg": "unreadable",
                                                                    "icon.jpg": "too"}


def test_photos_opencv_cannot_decode_load_through_pillow(tmp_path):
    from PIL import Image
    path = tmp_path / "saved_from_web.jpg"  # really an AVIF under a .jpg name, as web pages save them
    Image.new("RGB", (400, 300), (255, 0, 0)).save(path, format="AVIF")
    assert cv2.imread(str(path)) is None, "OpenCV must fail here for the test to mean anything"
    gen.load_photo.cache_clear()
    image = gen.load_photo(path)
    assert image.shape == (300, 400, 3)
    b, g, r = image[150, 200]
    assert r > 200 and g < 50 and b < 50  # red, in BGR order (AVIF is lossy)
```

### `tests/test_yolo_detector.py`

```python
"""YOLO-OBB detector accuracy on the held-out synthetic test split.

Runs YOLOOBBDetector (benchmark.yaml's imgsz / conf / NMS IoU, runtime device) over every scene
in <dataset_dir>/test from scripts/02b_generate_detector_scenes.py, matches its card corners
one-to-one to the labels at polygon IoU >= MATCH_IOU, and checks precision, recall and corner
fit against the thresholds below. 02c never trains or picks checkpoints on this split.

Uses models/best.pt (paths.yaml models.yolo_obb_weights) unless --model names another:
    uv run pytest tests/test_yolo_detector.py -s
    uv run pytest tests/test_yolo_detector.py -s --model models/best_continue.pt
    uv run pytest tests/test_yolo_detector.py -s --model best_mac          # looked up in models/
    VISIONBORN_YOLO_TEST_DIR=path/to/dataset/test   # another split folder with images/ and labels/

Skips if the default weights or the test split don't exist yet; fails if --model names a
checkpoint that can't be found.
"""
from __future__ import annotations

import src  # noqa: F401  (keep above every other project / third-party import)

# isort: split

import copy  # noqa: E402
import os  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import List  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from src.evaluation.metrics import MATCH_IOU, match_detections, polygon_iou  # noqa: E402
from src.utils.config import load_project_config  # noqa: E402

CFG = load_project_config()
MODELS_DIR = CFG.root_dir / "models"
TEST_DIR = CFG.resolve_path(os.environ.get("VISIONBORN_YOLO_TEST_DIR")
                            or Path(CFG.paths["detector_training"]["dataset_dir"]) / "test")
RECT_W = int(CFG.camera["rectification"]["target_width"])
RECT_H = int(CFG.camera["rectification"]["target_height"])

MIN_PRECISION = 0.97     # share of detections that are real cards
MIN_RECALL = 0.95        # share of labelled cards found (incl. partly covered ones)
MIN_MEAN_IOU = 0.88      # corner fit of found cards: the perspective warp depends on it
MAX_EMPTY_SCENE_FP = 0.05  # card-free scenes with any detection


def match_ious(preds: List[np.ndarray], gts: List[np.ndarray], min_iou: float) -> List[float]:
    """Greedy one-to-one matching, highest IoU first; the IoU of each matched pair."""
    return [iou for _, _, iou in match_detections(preds, gts, min_iou)]


def load_labels(path: Path, width: int, height: int) -> List[np.ndarray]:
    """YOLO-OBB label file (class x1 y1 ... x4 y4, normalized) -> 4x2 pixel quads."""
    if not path.is_file():
        return []
    return [np.array(parts[1:], np.float32).reshape(4, 2) * (width, height)
            for parts in (line.split() for line in path.read_text().splitlines()) if len(parts) == 9]


def test_polygon_matching_helpers():
    square = lambda x: np.array([[x, 0], [x + 10, 0], [x + 10, 10], [x, 10]], np.float32)
    assert polygon_iou(square(0), square(0)) == pytest.approx(1.0)
    assert polygon_iou(square(0), square(5)) == pytest.approx(50 / 150)
    # Each label matches at most one prediction
    assert match_ious([square(0), square(1)], [square(0)], 0.5) == [pytest.approx(1.0)]
    assert match_ious([square(0)], [square(20)], 0.5) == []


def resolve_weights(name: str, models_dir: Path = MODELS_DIR) -> Path | None:
    """--model as given (from the working directory or project root), else a file in models_dir,
    with .pt added if the name has no extension; None if none of those exists."""
    path = Path(name)
    candidates = [path, CFG.root_dir / path, models_dir / path]
    if not path.suffix:
        candidates.append(models_dir / f"{path.name}.pt")
    return next((c.resolve() for c in candidates if c.is_file()), None)


def test_resolve_weights(tmp_path):
    (tmp_path / "best_x.pt").write_bytes(b"")
    expected = (tmp_path / "best_x.pt").resolve()
    assert resolve_weights(str(tmp_path / "best_x.pt"), tmp_path) == expected
    assert resolve_weights("best_x.pt", tmp_path) == expected
    assert resolve_weights("best_x", tmp_path) == expected
    assert resolve_weights("nope.pt", tmp_path) is None


@pytest.fixture(scope="module")
def weights(request) -> Path:
    """--model if given (an error if it can't be found), else paths.yaml's weights (skip if missing)."""
    name = request.config.getoption("--model")
    if name is None:
        path = CFG.resolve_path(CFG.paths["models"]["yolo_obb_weights"])
        if not path.is_file():
            pytest.skip(f"No YOLO weights at {path} (train with scripts/02c_train_yolo_obb.py, "
                        "or pass --model)")
        return path
    path = resolve_weights(name)
    if path is None:
        available = ", ".join(sorted(p.name for p in MODELS_DIR.glob("*.pt"))) or "none"
        pytest.fail(f"--model {name!r} not found (models/ has: {available})", pytrace=False)
    return path


@dataclass
class SplitResult:
    model: str = ""
    scenes: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    empty_scenes: int = 0
    empty_scenes_with_fp: int = 0
    matched_ious: List[float] = field(default_factory=list, repr=False)
    bad_crop_shapes: List[tuple] = field(default_factory=list, repr=False)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    @property
    def mean_iou(self) -> float:
        return float(np.mean(self.matched_ious)) if self.matched_ious else 0.0

    def summary(self) -> str:
        return (f"{self.model} on {self.scenes} test scenes: TP={self.tp} FP={self.fp} FN={self.fn} | "
                f"precision={self.precision:.4f} recall={self.recall:.4f} mean IoU={self.mean_iou:.4f} | "
                f"empty scenes with detections {self.empty_scenes_with_fp}/{self.empty_scenes}")


@pytest.fixture(scope="module")
def result(weights: Path) -> SplitResult:
    images = sorted(p for p in (TEST_DIR / "images").iterdir() if p.suffix in (".jpg", ".png"))
    if not images:
        pytest.skip(f"No test split in {TEST_DIR} (generate with scripts/02b_generate_detector_scenes.py)")

    from src.detection.yolo_obb import YOLOOBBDetector

    paths_cfg = copy.deepcopy(CFG.paths)
    paths_cfg["models"]["yolo_obb_weights"] = str(weights)
    detector = YOLOOBBDetector(paths_cfg, CFG.camera, CFG.benchmark)

    res = SplitResult(model=weights.name)
    for path in images:
        frame = cv2.imread(str(path))
        h, w = frame.shape[:2]
        gts = load_labels(TEST_DIR / "labels" / f"{path.stem}.txt", w, h)
        detections = detector.detect_and_rectify(frame)  # most confident first
        ious = match_ious([d.quad_points for d in detections], gts, MATCH_IOU)

        res.scenes += 1
        res.tp += len(ious)
        res.fp += len(detections) - len(ious)
        res.fn += len(gts) - len(ious)
        res.matched_ious.extend(ious)
        if not gts:
            res.empty_scenes += 1
            res.empty_scenes_with_fp += bool(detections)
        res.bad_crop_shapes.extend(d.rectified_crop.shape for d in detections
                                   if d.rectified_crop.shape != (RECT_H, RECT_W, 3))
    print("\n" + res.summary())
    return res


def test_precision(result):
    assert result.precision >= MIN_PRECISION, result.summary()


def test_recall(result):
    assert result.recall >= MIN_RECALL, result.summary()


def test_corner_fit(result):
    assert result.mean_iou >= MIN_MEAN_IOU, result.summary()


def test_empty_scenes_stay_empty(result):
    if not result.empty_scenes:
        pytest.skip("test split has no card-free scenes")
    rate = result.empty_scenes_with_fp / result.empty_scenes
    assert rate <= MAX_EMPTY_SCENE_FP, result.summary()


def test_crops_are_rectified_size(result):
    assert not result.bad_crop_shapes, f"expected {(RECT_H, RECT_W, 3)}, got {result.bad_crop_shapes[:5]}"
```
