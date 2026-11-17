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
