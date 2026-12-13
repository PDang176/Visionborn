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
