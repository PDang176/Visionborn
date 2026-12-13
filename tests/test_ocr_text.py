"""Verify the OCR identifier's text handling: name cleaning, edit distance and ranking.

Builds the identifier without loading RapidOCR (its _read is stubbed), so it needs no models.

    uv run pytest tests/test_ocr_text.py
"""
from __future__ import annotations

import src  # noqa: F401  (keep above every other project / third-party import)

# isort: split

from typing import List  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from src.identification.ocr import OCRIdentifier  # noqa: E402
from src.utils.config import load_project_config  # noqa: E402
from src.utils.db import CardRecord  # noqa: E402

CFG = load_project_config()

CATALOG = [
    (1, "tanana wise woman"),
    (2, "tangle"),
    (3, "mr smee bumbling mate"),
    (4, "mickey mouse brave little tailor"),
    (5, "mickey mouse true friend"),
    (6, "felix fixer"),
]


def make_identifier(read_text: str, names: List[tuple] = CATALOG, max_edit_distance: int = 3) -> OCRIdentifier:
    """An OCRIdentifier with a fixed catalog whose OCR always reads `read_text`."""
    ocr = OCRIdentifier.__new__(OCRIdentifier)
    ocr.upscale, ocr.padding = 1, 0
    ocr.regions = CFG.camera["ocr_regions"]
    ocr.max_edit_distance = max_edit_distance
    ocr.name_index = {name: CardRecord(id=i, simple_name=name, image_path=f"{i}.png")
                      for i, name in names}
    ocr._names = list(ocr.name_index)
    ocr._read = lambda crop: read_text
    return ocr


CARD = np.full((503, 360, 3), 200, np.uint8)


# ── _clean_name ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw, expected", [
    ("Mr. Smee 3", "mr smee"),
    ("Pongo OL' RASCAL", "pongo ol' rascal"),
    ("Pongo OL’ RASCAL", "pongo ol' rascal"),
    ("‘Tis", "'tis"),
    ("Félix  Fixer", "felix fixer"),
    ("4 Elsa 2 Spirit of Winter 5", "elsa spirit of winter"),
    ("Hei-Hei & Friends*", "hei-hei & friends*"),
    ("Stitch, Rock Star!", "stitch rock star"),
    ("  spaced   out  ", "spaced out"),
    ("Goofy3", "goofy3"),  # digits inside a word are kept: only whole-number words are cost/stats
    ("7 8", ""),
    ("", ""),
])
def test_clean_name_matches_simple_name_format(raw, expected) -> None:
    assert OCRIdentifier._clean_name(raw) == expected


# ── _distance ────────────────────────────────────────────────────────────────

def test_exact_name_has_zero_distance() -> None:
    assert OCRIdentifier._distance("tangle", "tangle") == 0


def test_name_without_subtitle_matches_its_card_over_a_similar_short_name() -> None:
    # "tanana" vs "tanana wise woman" is 11 edits whole, but 0 + PREFIX_PENALTY by prefix
    to_tanana = OCRIdentifier._distance("tanana", "tanana wise woman")
    to_tangle = OCRIdentifier._distance("tanana", "tangle")
    assert to_tanana == OCRIdentifier.PREFIX_PENALTY
    assert to_tanana < to_tangle


def test_complete_read_beats_prefix_match() -> None:
    # "mickey mouse" is a full card name and a prefix of another: the full name must win
    assert OCRIdentifier._distance("mickey mouse", "mickey mouse") < \
        OCRIdentifier._distance("mickey mouse", "mickey mouse true friend")


def test_longer_query_is_not_prefix_matched() -> None:
    # The query has more words than the name: plain Levenshtein only
    assert OCRIdentifier._distance("tangle extra", "tangle") == len(" extra")


# ── identify ─────────────────────────────────────────────────────────────────

def test_exact_read_is_top1_and_confident() -> None:
    result = make_identifier("Tangle 4").identify(CARD, top_k=3)
    assert result.top1_id == 2
    assert result.top1_score == 1.0
    assert result.metadata["raw_text"] == "Tangle 4"
    assert result.metadata["query"] == "tangle"
    assert result.metadata["distances"][0] == 0
    assert result.metadata["confident"] is True
    assert len(result.predicted_ids) == 3
    assert result.scores == sorted(result.scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in result.scores)


def test_small_misread_is_still_confident() -> None:
    result = make_identifier("Mr Snee Bumbling Mate").identify(CARD)
    assert result.top1_id == 3
    assert result.metadata["distances"][0] == 1
    assert result.metadata["confident"] is True


def test_tied_top_match_is_not_confident() -> None:
    # "mickey mouse" alone matches both Mickey versions by prefix equally
    result = make_identifier("Mickey Mouse").identify(CARD)
    assert set(result.predicted_ids[:2]) == {4, 5}
    assert result.metadata["distances"][0] == result.metadata["distances"][1]
    assert result.metadata["confident"] is False


def test_far_read_is_not_confident() -> None:
    result = make_identifier("zzzzzzzz qqqq", max_edit_distance=2).identify(CARD)
    assert result.metadata["distances"][0] > 2
    assert result.metadata["confident"] is False


@pytest.mark.parametrize("text", ["", "3 5"])
def test_unreadable_banner_returns_empty_result(text) -> None:
    result = make_identifier(text).identify(CARD)
    assert result.predicted_ids == []
    assert result.top1_id is None
    assert result.metadata["confident"] is False


def test_top_k_larger_than_catalog() -> None:
    result = make_identifier("tangle").identify(CARD, top_k=50)
    assert len(result.predicted_ids) == len(CATALOG)


def test_location_uses_its_own_name_region() -> None:
    ocr = make_identifier("tangle")
    portrait = ocr.crop_name(CARD)
    landscape = ocr.crop_name(np.zeros((360, 503, 3), np.uint8), is_location=True)
    assert portrait.size and landscape.size
    assert ocr.regions["title_box"] != ocr.regions["location_title_box"]
