from __future__ import annotations

import heapq
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from rapidfuzz.distance import Levenshtein
from rapidocr import RapidOCR

from src.identification.base import BaseIdentifier, IdentificationResult
from src.utils.config import get_config
from src.utils.db import CardDatabase, CardRecord


class OCRIdentifier(BaseIdentifier):
    """Rule-based region-crop OCR identifier using RapidOCR + RapidFuzz.

    Workflow:
      1. Crops the name banner from an upright rectified card image (locations are
         landscape once upright and have their own region).
      2. Upscales and pads the crop, then runs local ONNX text detection, angle
         classification, and recognition via RapidOCR.
      3. Cleans the text into the catalog's simple_name format ("ariel on human legs") and
         ranks catalog names by Levenshtein distance to it.
    """

    # Small text OCRs much better when enlarged
    UPSCALE = 3
    # px border added after upscaling; text touching the crop edge often goes undetected
    PADDING = 15
    # RapidOCR's text detector resizes every image before searching it; its default ("min", 736)
    # enlarges the short side to 736 px, turning a 954x150 name banner into ~4700x736 and taking
    # ~1 s. Capping the long side reads names 5x faster and more accurately.
    DET_LIMIT = {"Det.limit_type": "max", "Det.limit_side_len": 960}
    # Extra edit charged when the read matches only the start of a name (see _distance)
    PREFIX_PENALTY = 1

    def __init__(
        self,
        db: Optional[CardDatabase] = None,
        paths_cfg: Optional[Dict[str, Any]] = None,
        camera_cfg: Optional[Dict[str, Any]] = None,
        benchmark_cfg: Optional[Dict[str, Any]] = None,
        threads: int = -1,
        upscale: int = UPSCALE,
        padding: int = PADDING,
    ) -> None:
        cfg = get_config()
        paths_cfg = paths_cfg or cfg.paths
        camera_cfg = camera_cfg or cfg.camera
        benchmark_cfg = benchmark_cfg or cfg.benchmark

        # threads caps the CPU cores each read uses (-1 = all), leaving room for other work
        self.upscale = upscale
        self.padding = padding

        # Region-of-interest boxes from camera.yaml, as (x0, y0, x1, y1) fractions of the image
        self.regions: Dict[str, List[float]] = camera_cfg["ocr_regions"]

        # Max edit distance for the Top-1 match to count as confident
        self.max_edit_distance = int(benchmark_cfg["identifiers"]["ocr"]["max_edit_distance"])

        # Load local RapidOCR ONNX models
        models = paths_cfg["models"]["rapidocr"]
        self.engine = RapidOCR(
            params={
                "Det.model_path": str(cfg.resolve_path(models["det_model_path"])),
                "Cls.model_path": str(cfg.resolve_path(models["cls_model_path"])),
                "Rec.model_path": str(cfg.resolve_path(models["rec_model_path"])),
                "EngineConfig.onnxruntime.intra_op_num_threads": threads,
                **self.DET_LIMIT,
            }
        )

        # In-memory catalog; pass one in to share it with other identifiers
        self.db = db or CardDatabase()
        # Reprints and enchanted versions share a name, so search against the first printing.
        # simple_name ("pongo ol' rascal") is the format _clean_name produces.
        self.name_index: Dict[str, CardRecord] = {
            name: self.db.get_by_name(name)[0] for name in self.db.names()}
        self._names: List[str] = list(self.name_index)

    # ── Cropping ─────────────────────────────────────────────────────────────

    def crop_name(self, card_img: np.ndarray, is_location: bool = False) -> np.ndarray:
        """Cut the name banner out of an upright card (the detector's rectified crop)."""
        x0, y0, x1, y1 = self.regions["location_title_box" if is_location else "title_box"]
        h, w = card_img.shape[:2]
        return card_img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]

    # ── Text extraction (RapidOCR) ───────────────────────────────────────────

    def extract_name(self, crop: np.ndarray) -> Tuple[str, str]:
        """Return (raw OCR text, text cleaned into the catalog's simple_name format)."""
        raw = self._read(crop)
        return raw, self._clean_name(raw)

    def _read(self, crop: np.ndarray) -> str:
        if crop.size == 0:
            return ""
        if self.upscale != 1:
            crop = cv2.resize(crop, None, fx=self.upscale, fy=self.upscale,
                              interpolation=cv2.INTER_CUBIC)
        if self.padding:
            p = self.padding
            crop = cv2.copyMakeBorder(crop, p, p, p, p, cv2.BORDER_REPLICATE)
        result = self.engine(crop)
        return " ".join(result.txts).strip() if result.txts else ""

    @staticmethod
    def _clean_name(raw: str) -> str:
        # Match the database's simple_name: "Mr. Smee 3" -> "mr smee", "Pongo OL' RASCAL" -> "pongo ol' rascal"
        if not raw:
            return ""

        # Drop the cost/strength/willpower digits that share the name banner
        words = [word for word in raw.split() if not word.isdigit()]
        text = " ".join(words).lower().replace("’", "'").replace("‘", "'")
        # Strip accents ("Félix" -> "felix"), then keep only what simple_name keeps
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
        cleaned = re.sub(r"[^a-z0-9 '&*\-]+", "", text)

        return " ".join(cleaned.split())

    # ── Catalog search (RapidFuzz) ───────────────────────────────────────────

    def identify(self, rectified_crop: np.ndarray, top_k: int = 5,
                 is_location: bool = False) -> IdentificationResult:
        """Read the name banner and rank catalog cards by how closely their names match.

        Candidates are ranked by Levenshtein edit distance (see _distance); scores are
        1 - distance / longer length, in [0, 1]. metadata["confident"] is True when the Top-1
        match is within max_edit_distance edits and no other card ties it.
        """
        raw, query = self.extract_name(self.crop_name(rectified_crop, is_location))
        metadata: Dict[str, Any] = {"raw_text": raw, "query": query, "confident": False}
        if not query:
            return IdentificationResult(metadata=metadata)

        # Rank by edit count; an exact read has distance 0 and comes first. One extra candidate
        # shows whether the Top-1 distance is tied.
        closest = heapq.nsmallest(max(top_k, 2), ((self._distance(query, name), i, name)
                                                  for i, name in enumerate(self._names)))
        distances = [dist for dist, _, _ in closest]
        result = IdentificationResult(
            predicted_ids=[self.name_index[name].id for _, _, name in closest[:top_k]],
            scores=[1 - dist / max(len(query), len(name)) for dist, _, name in closest[:top_k]],
            metadata=metadata,
        )
        metadata["distances"] = distances[:top_k]
        # A name-only read ("tanana") ties every version of that character, so it can't be
        # confident even though it matches them
        tied = len(distances) > 1 and distances[1] == distances[0]
        metadata["confident"] = distances[0] <= self.max_edit_distance and not tied
        return result

    @classmethod
    def _distance(cls, query: str, name: str) -> int:
        """Levenshtein edits from the OCR'd query to a catalog name.

        Small or blurry cards often lose the version subtitle, leaving just "tanana" for
        "tanana wise woman". Compared whole that's 11 edits, more than the 3 to "tangle", so the
        query is also compared with the same number of the name's leading words, charged
        PREFIX_PENALTY extra so a complete read still wins.
        """
        dist = Levenshtein.distance(query, name)
        query_words, name_words = query.count(" ") + 1, name.split()
        if query_words < len(name_words):
            prefix = " ".join(name_words[:query_words])
            dist = min(dist, Levenshtein.distance(query, prefix) + cls.PREFIX_PENALTY)
        return dist
