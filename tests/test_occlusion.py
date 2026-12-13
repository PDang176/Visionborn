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
