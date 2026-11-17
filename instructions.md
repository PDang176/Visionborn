# Visionborn Project Directory Structure

```text
Visionborn/
├── configs/                  # YAML/JSON run parameters
│   ├── paths.yaml            # DB, images, indices & weights paths
│   ├── camera.yaml           # USB webcam vs. iPhone 16 settings
│   └── benchmark.yaml        # Synthetic corruption sweep levels
│
├── data/                     # Datasets & lookup artifacts (git-ignored)
│   ├── allCards.json         # Raw card catalog JSON (source for DB)
│   ├── images/               # High-res reference card images
│   ├── lorcana_cards.db      # SQLite 3 (name, version, ID, path)
│   ├── indices/              # Serialized precomputed lookup indices
│   │   ├── phash_table.npz   # 64-bit hashes + primary key map
│   │   ├── sift.pkl          # Precomputed SIFT keypoints & descriptors
│   │   ├── orb.pkl           # Precomputed ORB keypoints & descriptors
│   │   ├── dinov3.faiss      # Normalized 768-d FP32 Faiss index
│   │   └── radio.faiss       # Normalized NVlabs RADIO Faiss index
│   └── eval_captures/        # Ground-truth tabletop video feeds
│       ├── usb_webcam_1080p/ # Recordings + ground-truth JSONs
│       └── iphone_16/        # Recordings + ground-truth JSONs
│
├── models/                   # Local model weights (git-ignored)
│   ├── yolo_obb_best.pt      # Exported Roboflow YOLO-OBB weights
│   ├── det.onnx              # RapidOCR text detection model
│   ├── cls.onnx              # RapidOCR text angle classification model
│   ├── rec.onnx              # RapidOCR text recognition model
│   ├── dinov3/               # DINOv3 ViT-S/16 card embedder (HF transformers, 384-d)
│   └── radio/                # NVlabs RADIO v2.5-B checkpoint
│
├── scripts/                  # CLI entry points (run in order)
│   ├── 01_ingest_catalog.py  # Parse allCards.json -> DB & images/
│   ├── 02_build_indices.py   # Precompute pHash, SIFT, ORB & ViT indices
│   ├── 03a_capture_video.py  # Record USB / iPhone 16 evaluation clips
│   ├── 03b_live_sandbox.py   # Live/still debugger for detectors & identifiers
│   ├── 04_run_benchmark.py   # Execute 2x4 pipeline permutations
│   └── 05_generate_plots.py  # Export accuracy/latency & sweep charts
│
├── src/                      # Core modular Python package
│   ├── __init__.py
│   ├── utils/
│   │   ├── config.py         # Loads configs/*.yaml & resolves paths.yaml entries
│   │   ├── device.py         # Auto-select CUDA vs. MPS/CPU
│   │   ├── db.py             # SQLite 3 query & ID lookup helpers
│   │   ├── timer.py          # Stage-wise latency profiler (ms)
│   │   └── corruptions.py    # Glare, blur, tilt & occlusion sweeps
│   │
│   ├── detection/            # Stage 1: Detection & rectification
│   │   ├── base.py           # Interface returning rectified crops
│   │   ├── classical.py      # CLAHE -> Canny -> Contour -> Homography
│   │   └── yolo_obb.py       # YOLO-OBB inference + angle unskewing
│   │
│   ├── identification/       # Stage 2: Extraction & retrieval
│   │   ├── base.py           # Interface returning Top-1 / Top-5 IDs
│   │   ├── ocr.py            # Region crop -> RapidOCR -> RapidFuzz
│   │   ├── phash.py          # 2D DCT hash -> Hamming distance search
│   │   ├── features.py       # SIFT/ORB -> FLANN -> Ratio -> RANSAC
│   │   └── foundation.py     # DINOv3 & NVlabs RADIO -> Faiss search
│   │
│   └── evaluation/           # Benchmark harness & metrics
│       ├── harness.py        # Feeds identical frames to pipelines
│       └── metrics.py        # Top-1/5 accuracy, FPS & VRAM logging
│
├── tests/                    # Unit tests (Section 6.3.4)
│   ├── test_homography.py    # Verify 4-point perspective unskewing
│   ├── test_ocr_crops.py     # Verify title & ID crop alignment
│   ├── test_indices.py       # Verify index shapes & SQLite keys
│   └── test_corruptions.py   # Verify synthetic degradation transforms
│
├── results/                  # Logged benchmark outputs
│   ├── raw_logs/             # Per-frame latency & prediction CSVs
│   ├── summary_tables/       # Aggregated matrices for Section 7.5
│   └── figures/              # Degradation & latency breakdown plots
│
├── .gitignore                # Exclude data/, models/, results/ & .venv
├── pyproject.toml            # Dependencies (CUDA vs. macOS extras)
├── requirements.txt          # Pinned Python 3 packages
└── README.md                 # Reproduction protocol & CLI guide
```

We're changing the folder structure system to what's listed above. We have a couple of files that already exist. So far card_processor.py is similar to the search that happens with rapidocr. Rapidocr_processor is what grabs the text from the image. These are part of the ocr.py identification file. image_processor.py is essentially what classical.py needs to be. It's the classical way of utilizing edge detection to find a card. Infer where the rest of the existing files need to go to for this new file structure based on the information. For the files that currently do not have any prebuilt code just create the file but leave it blank.
