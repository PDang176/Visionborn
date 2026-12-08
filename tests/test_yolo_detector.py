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

import copy  # noqa: E402
import os  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import List  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from src.utils.config import load_project_config  # noqa: E402

CFG = load_project_config()
MODELS_DIR = CFG.root_dir / "models"
TEST_DIR = CFG.resolve_path(os.environ.get("VISIONBORN_YOLO_TEST_DIR")
                            or Path(CFG.paths["detector_training"]["dataset_dir"]) / "test")
RECT_W = int(CFG.camera["rectification"]["target_width"])
RECT_H = int(CFG.camera["rectification"]["target_height"])

MATCH_IOU = 0.5          # polygon IoU for a detection to count as finding a labelled card
MIN_PRECISION = 0.97     # share of detections that are real cards
MIN_RECALL = 0.95        # share of labelled cards found (incl. partly covered ones)
MIN_MEAN_IOU = 0.88      # corner fit of found cards: the perspective warp depends on it
MAX_EMPTY_SCENE_FP = 0.05  # card-free scenes with any detection


def polygon_iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    inter, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return float(inter / union) if union > 0 else 0.0


def match_ious(preds: List[np.ndarray], gts: List[np.ndarray], min_iou: float) -> List[float]:
    """Greedy one-to-one matching, highest IoU first; the IoU of each matched pair."""
    if not preds or not gts:
        return []
    ious = np.array([[polygon_iou(p, g) for g in gts] for p in preds])
    used_p, used_g, matched = set(), set(), []
    for flat in np.argsort(-ious, axis=None):
        i, j = np.unravel_index(flat, ious.shape)
        if ious[i, j] < min_iou:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            matched.append(float(ious[i, j]))
    return matched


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
