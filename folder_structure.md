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
├── data/                     # Datasets & lookup artifacts (git-ignored except allCards.json)
│   ├── allCards.json         # Raw LorcanaJSON card catalog (source for DB, tracked)
│   ├── images/               # Reference card scans, one folder per set (set1/, promo1/, ...)
│   ├── lorcana_cards.db      # SQLite 3 `cards` table (id, simple_name, image_path)
│   ├── indices/              # Precomputed lookup indices (scripts/02_build_indices.py)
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
├── models/                   # Local model weights (git-ignored except the .onnx files)
│   ├── best.pt               # Lorcana YOLO26 OBB detector from 02c (paths.yaml yolo_obb_weights)
│   ├── det.onnx              # RapidOCR text detection model
│   ├── cls.onnx              # RapidOCR text angle classification model
│   ├── rec.onnx              # RapidOCR text recognition model
│   ├── dinov3/               # DINOv3 ViT-S/16 trading-card embedder (HF transformers, 384-d)
│   └── radio/                # NVlabs RADIOv2.5-B checkpoint + its remote-code modules
│
├── scripts/                  # CLI entry points (run in order)
│   ├── 01_ingest_catalog.py  # Parse allCards.json -> SQLite DB & download images/
│   ├── 02_build_indices.py   # Precompute pHash, SIFT, ORB, DINOv3 & RADIO indices
│   ├── 02b_generate_detector_scenes.py # Synthetic Lorcana scenes -> YOLO-OBB train/val dataset
│   ├── 02c_train_yolo_obb.py # Train YOLO26 OBB on that dataset -> models/best.pt
│   ├── 03a_capture_video.py  # Record USB / iPhone 16 evaluation clips (commented out, pending rework)
│   ├── 03b_live_sandbox.py   # Live camera / still-image debugger for detectors & identifiers
│   ├── 03c_generate_corrupted_cards.py  # Corrupted card crops for identifier-only tests
│   ├── 04_run_benchmark.py   # Execute 2x4 pipeline permutations
│   └── 05_generate_plots.py  # Export accuracy/latency & sweep charts
│
├── src/                      # Core modular Python package
│   ├── __init__.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── config.py         # Loads configs/*.yaml & resolves paths.yaml entries
│   │   ├── device.py         # Auto-select CUDA vs. MPS/CPU
│   │   ├── db.py             # Read-only, in-memory SQLite catalog (id / name -> CardRecord)
│   │   ├── timer.py          # Stage-wise latency profiler (ms)
│   │   └── corruptions.py    # Glare, blur, tilt & occlusion sweeps
│   │
│   ├── detection/            # Stage 1: Detection & rectification
│   │   ├── __init__.py
│   │   ├── base.py           # BaseDetector interface returning rectified DetectedCards
│   │   ├── classical.py      # CLAHE -> Canny -> Contour filter -> Perspective warp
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
│       ├── harness.py        # Feeds identical frames to pipelines
│       └── metrics.py        # Top-1/5 accuracy, FPS & VRAM logging
│
├── tests/                    # Pytest unit tests (Section 6.3.4)
│   ├── images/               # Sample tabletop photos (test_1-3.jpg)
│   ├── conftest.py           # Imports src first so the MPS fallback is set before torch loads
│   ├── test_db.py            # Verify CardDatabase loading, lookups & read-only access
│   ├── test_device.py        # Verify CUDA -> MPS -> CPU selection, sync, cache clearing & hardware info
│   ├── test_homography.py    # Verify 4-point perspective unskewing (commented out, pending rework)
│   ├── test_ocr_crops.py     # Verify title crop alignment per set & OCR accuracy
│   ├── test_indices.py       # Verify Stage 2 indices align 1-to-1 with SQLite ids & fail cleanly when missing
│   ├── test_corruptions.py   # Verify synthetic degradation transforms
│   └── test_synthetic.py     # Verify 02b's synthetic scenes & their OBB labels
│
├── results/                  # Logged outputs (git-ignored)
│   ├── raw_logs/             # Per-frame latency & prediction CSVs
│   ├── summary_tables/       # Aggregated matrices for Section 7.5
│   ├── figures/              # Degradation & latency breakdown plots
│   ├── detector_runs/        # YOLO-OBB training runs from 02c + cached pretrained checkpoint
│   └── test_ocr_crops/       # name_crops.png montage saved by test_ocr_crops.py
│
├── .gitignore                # Excludes .venv, caches, *.db, data/ (but allCards.json),
│                             # models/ (but *.onnx) & results/
├── breakdown.md              # Per-pipeline walkthrough, artifacts & measured speed/accuracy
├── folder_structure.md       # This file
├── pyproject.toml            # Package metadata, dependencies (Python >= 3.14), dev group,
│                             # uv CUDA torch index (Windows) & pytest config
├── uv.lock                   # Exact versions for every platform (commit it; `uv sync` installs from it)
└── README.md                 # Project description & uv setup
```
