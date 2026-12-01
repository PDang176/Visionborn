"""Train an Ultralytics YOLO26 OBB card detector on the synthetic dataset from 02b_generate_detector_scenes.py.

    python scripts/02c_train_yolo_obb.py                                  # yolo26n-obb, 10 epochs, imgsz 640, batch 16
    python scripts/02c_train_yolo_obb.py --base-model yolo26s-obb.pt --epochs 20
    python scripts/02c_train_yolo_obb.py --no-keep-run                    # delete the run folder afterwards
    python scripts/02c_train_yolo_obb.py --resume results/detector_runs/lorcana_yolo26/weights/last.pt

The best weights are copied to models/best.pt (paths.yaml models.yolo_obb_weights), the weights
YOLOOBBDetector (src/detection/yolo_obb.py) loads, so the sandbox and benchmark use the new
model straight away. The full Ultralytics run folder (last.pt, best.pt, plots, logs) is kept in
results/detector_runs/<name>/ (a repeated --name gets a numbered suffix: lorcana_yolo262, ...),
which an interrupted run needs for --resume. The pretrained checkpoint (yolo26n-obb.pt) is
downloaded once into results/detector_runs/ and reused by later runs. --no-keep-run trains in a
temporary folder instead and deletes the run folder afterwards (the cached checkpoint stays).

Starts from Ultralytics' pretrained YOLO26 OBB weights. Augmentations that make no sense here
are off: mosaic / mixup, since every scene is already a composite of up to 20 overlapping cards,
and flips, since a mirrored card doesn't exist. Rotation, scale and brightness jitter stay on,
lightly. --imgsz defaults to benchmark.yaml detectors.yolo_obb.imgsz (640), the size
YOLOOBBDetector runs at, so the model is trained at the size it is used at. If you train at a
different size, change benchmark.yaml to match.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

# Make `src` importable when run as a script from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src  # noqa: F401  (sets the MPS fallback before torch is imported)
from src.utils.config import load_project_config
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

    parser = argparse.ArgumentParser(description="Train Ultralytics YOLO26 OBB on synthetic Lorcana cards.")
    parser.add_argument("--data", type=Path,
                        default=cfg.resolve_path(train_cfg["dataset_dir"]) / "lorcana_obb.yaml")
    parser.add_argument("--base-model", default=train_cfg["base_model"],
                        help="yolo26n-obb.pt, yolo26s-obb.pt, yolo26m-obb.pt, ... or a local checkpoint")
    parser.add_argument("--epochs", type=int, default=10, help="Fine-tuning passes over the train scenes")
    parser.add_argument("--imgsz", type=int, default=int(cfg.benchmark["detectors"]["yolo_obb"]["imgsz"]),
                        help="Training size; defaults to the size the detector runs at (benchmark.yaml)")
    parser.add_argument("--batch", type=int, default=16, help="-1 = CUDA auto-batch")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default=str(cfg.benchmark["runtime"]["device"]),
                        help="auto, cuda, mps or cpu")
    parser.add_argument("--keep-run", action=argparse.BooleanOptionalAction, default=True,
                        help="Keep the full Ultralytics run folder (last.pt, plots, logs) in runs_dir "
                             "(default); --no-keep-run deletes it after copying best.pt")
    parser.add_argument("--name", default="lorcana_yolo26", help="Run folder name in runs_dir")
    parser.add_argument("--resume", type=Path, help="last.pt of an interrupted run")
    args = parser.parse_args()
    if args.epochs <= 0 or args.imgsz <= 0 or args.workers < 0:
        parser.error("--epochs and --imgsz must be positive, --workers >= 0")
    if args.resume and not args.resume.is_file():
        parser.error(f"No checkpoint at {args.resume}")
    if not args.resume and not args.data.is_file():
        sys.exit(f"No dataset config at {args.data}\n"
                 "Generate one first: python scripts/02b_generate_detector_scenes.py")

    from ultralytics import YOLO  # heavy: only once the arguments are known to be good

    device = ultralytics_device(args.device)
    runs_dir = cfg.resolve_path(train_cfg["runs_dir"])
    resume = args.resume.resolve() if args.resume else None
    data = args.data.resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)
    cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="visionborn_yolo_") as tmp:
        scratch = Path(tmp)
        base_model = None if resume else resolve_base_model(args.base_model, cfg.root_dir, runs_dir)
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
                    data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                    workers=args.workers, device=device,
                    project=str(runs_dir if args.keep_run else scratch / "runs"), name=args.name,
                    plots=args.keep_run,
                    # Every scene already holds up to 20 overlapping cards, and a mirrored card isn't real
                    mosaic=0.0, mixup=0.0, fliplr=0.0, flipud=0.0,
                    degrees=15.0, scale=0.25, hsv_v=0.25,
                )
            save_best(Path(results.save_dir), weights_path)
            if args.keep_run or resume:
                print(f"Run folder kept -> {results.save_dir}")
        finally:
            os.chdir(cwd)


if __name__ == "__main__":
    main()
