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
