"""Shared output contract for Stage 1 detectors, so the evaluation harness can treat the
classical (contour) and YOLO-OBB detectors interchangeably."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class DetectedCard:
    """Standardized output for a single detected and rectified card instance.

    Attributes:
        rectified_crop: Upright, perspective-warped BGR crop at camera.yaml's rectification
            size (360x503), cut from the full-resolution frame.
        quad_points: 4x2 float32 array of the frame coordinates that map to the crop's
            [TL, TR, BR, BL] corners. For a card lying sideways (exerted, or a location) these
            are the card's own corners, not the frame's top-left-first order.
        confidence: Detector confidence score in [0.0, 1.0]; 1.0 for detectors without one.
        metadata: Optional detector diagnostics (e.g., contour area ratio, OBB angle).
        visible_mask: uint8 mask the size of rectified_crop, 255 where the card itself shows,
            0 where another detected card lies on top of it (that area of rectified_crop is
            blacked out). None until occlusion masking runs.
    """

    rectified_crop: np.ndarray
    quad_points: np.ndarray
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    visible_mask: Optional[np.ndarray] = None


class BaseDetector(ABC):
    """Abstract base class for Stage 1 card detection and perspective rectification."""

    @abstractmethod
    def detect_and_rectify(self, frame: np.ndarray) -> List[DetectedCard]:
        """Detect card candidates in a raw camera frame and warp each to upright view.

        Args:
            frame: Raw BGR video frame from webcam, iPhone 16, or evaluation clip.

        Returns:
            List of DetectedCard instances sorted by descending confidence/area.
        """
        raise NotImplementedError


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points clockwise as [TL, TR, BR, BL].

    Sorts by angle around the centroid rather than by x+y / y-x, which can pick the same point
    twice when a card sits near 45 degrees.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    # Image y points down, so increasing atan2 angle runs clockwise on screen
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]
    # Start at the top-left (smallest x + y)
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def warp_card(frame: np.ndarray, corners: np.ndarray, width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
    """Warp a card's 4 frame corners to an upright width x height crop.

    Returns (crop, source corners used), the corners in the order that maps to the crop's
    [TL, TR, BR, BL]. Raises ValueError for a degenerate quad (collinear or repeated corners),
    which has no meaningful perspective transform.
    """
    src_pts = order_corners(corners)
    if abs(cv2.contourArea(src_pts)) < 1.0:
        raise ValueError(f"Degenerate card quad (zero area): {src_pts.tolist()}")
    tl, tr, _, bl = src_pts

    # A card lying sideways (exerted, or a location) has its long edge across: start the
    # corners at its bottom-left so the warp also turns it 90 degrees clockwise
    if np.linalg.norm(tr - tl) > np.linalg.norm(bl - tl):
        src_pts = np.roll(src_pts, 1, axis=0)

    # Every card is warped to the same upright size, so downstream crops and descriptors
    # see a consistent scale no matter how far the card is from the camera
    dst_pts = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                       dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return cv2.warpPerspective(frame, matrix, (width, height)), src_pts
