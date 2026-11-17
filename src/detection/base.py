"""Shared output contract for Stage 1 detectors, so the evaluation harness can treat the
classical (contour) and YOLO-OBB detectors interchangeably."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List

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
    """

    rectified_crop: np.ndarray
    quad_points: np.ndarray
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)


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
