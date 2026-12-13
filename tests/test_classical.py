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
