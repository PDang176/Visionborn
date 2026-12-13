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
