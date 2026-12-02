"""Mask out the parts of a rectified card that other detected cards lie on top of.

The detectors label every card with its full outline, even when part of it is hidden under
another card. Warping that outline also pulls in the top card's art, so an identifier may
match the top card instead. The fix:

  1. Stacking order: for every pair of overlapping quads, check which card's edge shows inside
     the other one. Only the top card's border is visible across the overlap; the lower
     card's edge there is hidden under the top card's art, so it shows no consistent step
     in color.
  2. Masking: map the outline of each card above into the lower card's upright crop (same
     homography as its warp) and black that area out. The crop keeps its 360x503 (5:7) size and orientation.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.detection.base import DetectedCard

# The smallest overlap, as a fraction of the smaller card's area, that is worth checking
MIN_OVERLAP_FRACTION = 0.01
# Pixels per edge sample, and how far (as a fraction of the card's short side) to look either side of an edge
SAMPLE_SPACING = 3.0
PROBE_FRACTION = 0.02
# How far into the other card an edge sample has to be, so the other card's own border doesn't count
INSIDE_MARGIN_FRACTION = 0.03
# Keeps the edge score finite for a perfectly flat border (8-bit color units)
BORDER_SPREAD_EPS = 5.0
# Grow the mask by this fraction of the crop width, to cover the top card's border, shadow and quad error
MASK_DILATE_FRACTION = 0.015


def _quad_area(quad: np.ndarray) -> float:
    return float(abs(cv2.contourArea(quad.astype(np.float32))))


def _overlap_area(a: np.ndarray, b: np.ndarray) -> float:
    area, _ = cv2.intersectConvexConvex(a.astype(np.float32), b.astype(np.float32))
    return float(area)


def _sample_color(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinear colors (N, C) at float points (N, 2) of a float32 image."""
    map_xy = pts.astype(np.float32).reshape(-1, 1, 2)
    out = cv2.remap(img, map_xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return out.reshape(len(pts), -1)


def edge_visibility(img: np.ndarray, quad: np.ndarray, other: np.ndarray) -> Optional[float]:
    """How clearly `quad`'s outline shows where it runs inside `other`.

    Samples the outline every few pixels and keeps the points well inside `other`. Two cues:
      - step: the color change across the edge (outside vs inside, a few pixels away); the
        best of a few shifts along the normal absorbs small quad errors.
      - spread: how much the color just inside the edge varies along it. On the top card
        that strip is its own border (fairly uniform); on a hidden card it is the top
        card's art.
    Returns median step / (spread + BORDER_SPREAD_EPS), or None if no part of the outline
    lies inside `other`.
    """
    quad = quad.astype(np.float32)
    center = quad.mean(axis=0)
    sides = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
    short = float(sides.min())
    probe = max(2.0, PROBE_FRACTION * short)
    margin = max(3.0, INSIDE_MARGIN_FRACTION * short)
    contour = other.astype(np.float32).reshape(-1, 1, 2)
    h, w = img.shape[:2]

    points, normals = [], []
    for k in range(4):
        p0, p1 = quad[k], quad[(k + 1) % 4]
        length = float(np.linalg.norm(p1 - p0))
        if length < 1:
            continue
        direction = (p1 - p0) / length
        normal = np.array([-direction[1], direction[0]], np.float32)
        if np.dot(normal, (p0 + p1) / 2 - center) < 0:  # point it outward
            normal = -normal
        # Skip the rounded corners: only the straight run of each edge
        for t in np.arange(0.08 * length, 0.92 * length, SAMPLE_SPACING):
            p = p0 + direction * t
            if not (2 * probe <= p[0] < w - 2 * probe and 2 * probe <= p[1] < h - 2 * probe):
                continue
            if cv2.pointPolygonTest(contour, (float(p[0]), float(p[1])), True) < margin:
                continue
            points.append(p)
            normals.append(normal)

    if len(points) < 5:
        return None
    pts, nrm = np.array(points, np.float32), np.array(normals, np.float32)
    best = np.zeros(len(pts), np.float32)
    spread = np.inf
    for shift in (-1.0, -0.5, 0.0, 0.5, 1.0):
        edge = pts + nrm * shift * probe
        outside = _sample_color(img, edge + nrm * probe)
        inside = _sample_color(img, edge - nrm * probe)
        best = np.maximum(best, np.linalg.norm(outside - inside, axis=1))
        spread = min(spread, float(np.median(np.linalg.norm(inside - np.median(inside, axis=0), axis=1))))
    return float(np.median(best)) / (spread + BORDER_SPREAD_EPS)


def stacking_pairs(frame: np.ndarray, quads: List[np.ndarray],
                   confidences: Optional[List[float]] = None) -> List[Tuple[int, int]]:
    """(top, bottom) index pairs for every two overlapping quads, in frame coordinates."""
    if len(quads) < 2:
        return []
    confidences = confidences or [1.0] * len(quads)
    img: Optional[np.ndarray] = None
    areas = [_quad_area(q) for q in quads]

    pairs = []
    for i in range(len(quads)):
        for j in range(i + 1, len(quads)):
            if _overlap_area(quads[i], quads[j]) < MIN_OVERLAP_FRACTION * min(areas[i], areas[j]):
                continue
            if img is None:  # only blur the frame once two cards actually overlap
                img = cv2.GaussianBlur(frame, (5, 5), 0).astype(np.float32)
            vis_i = edge_visibility(img, quads[i], quads[j])
            vis_j = edge_visibility(img, quads[j], quads[i])
            if vis_i is None and vis_j is None:
                continue
            if vis_j is None:      # only i's outline crosses j, so i lies inside j: i is on top
                i_on_top = True
            elif vis_i is None:
                i_on_top = False
            elif vis_i != vis_j:
                i_on_top = vis_i > vis_j
            else:
                i_on_top = confidences[i] >= confidences[j]
            pairs.append((i, j) if i_on_top else (j, i))
    return pairs


def crop_homography(card: DetectedCard) -> np.ndarray:
    """The frame -> crop perspective transform the card was warped with."""
    h, w = card.rectified_crop.shape[:2]
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    return cv2.getPerspectiveTransform(card.quad_points.astype(np.float32), dst)


def mask_overlapping_cards(frame: np.ndarray, cards: List[DetectedCard]) -> List[DetectedCard]:
    """Black out the parts of each card's crop that lie under another detected card, in place.

    Sets card.visible_mask (uint8, 255 = the card's own visible pixels) on every card, and
    metadata["occluded_by"] (indices into `cards`) and metadata["visible_fraction"].
    Returns `cards` for chaining.
    """
    quads = [c.quad_points for c in cards]
    above: List[List[int]] = [[] for _ in cards]
    for top, bottom in stacking_pairs(frame, quads, [c.confidence for c in cards]):
        above[bottom].append(top)

    for idx, card in enumerate(cards):
        h, w = card.rectified_crop.shape[:2]
        hidden = np.zeros((h, w), np.uint8)
        if above[idx]:
            matrix = crop_homography(card)
            for top in above[idx]:
                poly = cv2.perspectiveTransform(quads[top].reshape(-1, 1, 2).astype(np.float32), matrix)
                cv2.fillPoly(hidden, [np.round(poly).astype(np.int32)], 255)
            k = max(3, int(round(MASK_DILATE_FRACTION * w)) * 2 + 1)
            hidden = cv2.dilate(hidden, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

        visible = cv2.bitwise_not(hidden)
        if hidden.any():
            crop = card.rectified_crop.copy()
            crop[hidden > 0] = 0  # black out every card lying on top
            card.rectified_crop = crop

        card.visible_mask = visible
        card.metadata["occluded_by"] = list(above[idx])
        card.metadata["visible_fraction"] = float(np.count_nonzero(visible)) / visible.size
    return cards
