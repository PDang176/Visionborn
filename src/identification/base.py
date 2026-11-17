from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class IdentificationResult:
    """Standardized output returned by every Stage 2 identification strategy.

    Attributes:
        predicted_ids: Ranked list of SQLite primary keys (`cards.id`), length <= top_k.
        scores: Corresponding similarity/confidence scores aligned with `predicted_ids`.
        metadata: Optional strategy-specific diagnostics (e.g., raw OCR strings,
            Hamming distances, RANSAC inlier counts, or cosine similarities).
    """

    predicted_ids: List[int] = field(default_factory=list)
    scores: List[float] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def top1_id(self) -> Optional[int]:
        """Return the highest-ranked database ID, or None if no candidate matched."""
        return self.predicted_ids[0] if self.predicted_ids else None

    @property
    def top1_score(self) -> Optional[float]:
        """Return the confidence/similarity score of the Top-1 prediction."""
        return self.scores[0] if self.scores else None


class BaseIdentifier(ABC):
    """Abstract base class for Stage 2 card identification engines."""

    @abstractmethod
    def identify(
        self, rectified_crop: np.ndarray, top_k: int = 5
    ) -> IdentificationResult:
        """Identify an upright, perspective-rectified BGR card crop.

        Args:
            rectified_crop: Upright BGR image standardized to target dimensions
                (e.g., 360x503 from configs/camera.yaml).
            top_k: Maximum number of ranked candidate IDs to return.

        Returns:
            IdentificationResult with ranked database primary keys and scores.
        """
        raise NotImplementedError
