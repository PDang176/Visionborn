"""PHashIdentifier on the real pHash index (data/indices/phash_table.npz).

A reference scan goes through the same resize and hash as scripts/02a_build_indices.py, so it
must find its own hash at distance 0. Also checks the result contract, that scores and the
`confident` flag follow the documented formulas, and that size, colour and repeat calls don't
change the answer. Skips when the catalog or the index isn't built.
Loader failures (missing / stale index) are in test_indices.py.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.identification.phash import PHashIdentifier


@pytest.fixture(scope="module")
def phash(real_db) -> PHashIdentifier:
    try:
        return PHashIdentifier(real_db)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


def test_reference_scan_finds_itself(phash, real_db, reference_samples, check_result):
    for record, crop in reference_samples:
        result = phash.identify(crop, top_k=5)
        check_result(result, real_db, 5)
        distances = result.metadata["distances"]
        # Its own hash is in the index, so Top-1 is an exact match. An identical-art reprint
        # with the same hash can rank first (ties keep catalog order), so check the name and
        # that the card itself is among the exact matches.
        assert distances[0] == 0, f"{record.simple_name}: Top-1 distance {distances[0]}"
        assert record.id in result.predicted_ids, f"{record.simple_name} not in Top-5"
        assert distances[result.predicted_ids.index(record.id)] == 0
        assert real_db.get_by_id(result.top1_id).simple_name == record.simple_name
        assert result.metadata["confident"] is True


def test_scores_and_confident_follow_the_distances(phash, reference_samples):
    _, crop = reference_samples[0]
    result = phash.identify(crop, top_k=10)
    distances = result.metadata["distances"]
    assert len(distances) == len(result.predicted_ids) == 10
    assert all(type(d) is int and 0 <= d <= phash.max_bits for d in distances)
    assert distances == sorted(distances)
    assert result.scores == pytest.approx([1.0 - d / phash.max_bits for d in distances])
    assert result.metadata["confident"] is (distances[0] <= phash.max_hamming_distance)


@pytest.mark.parametrize("top_k", [1, 3, 10])
def test_returns_exactly_top_k(phash, real_db, reference_samples, check_result, top_k):
    # Brute force over every card, so there are always top_k candidates
    result = phash.identify(reference_samples[1][1], top_k=top_k)
    check_result(result, real_db, top_k)
    assert len(result.predicted_ids) == top_k


def test_smaller_and_grayscale_crops_give_the_same_card(phash, real_db, reference_samples):
    for record, crop in reference_samples:
        small = cv2.resize(crop, (129, 180), interpolation=cv2.INTER_AREA)  # a card 180 px tall
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        for variant in (small, gray):
            top1 = real_db.get_by_id(phash.identify(variant).top1_id)
            assert top1.simple_name == record.simple_name


def test_same_crop_same_answer(phash, reference_samples):
    _, crop = reference_samples[2]
    a, b = phash.identify(crop), phash.identify(crop.copy())
    assert (a.predicted_ids, a.scores, a.metadata) == (b.predicted_ids, b.scores, b.metadata)


def test_noise_is_not_confident(phash, real_db, check_result):
    noise = np.random.default_rng(0).integers(0, 256, (503, 360, 3), dtype=np.uint8)
    result = phash.identify(noise)
    check_result(result, real_db, 5)
    assert result.metadata["distances"][0] > phash.max_hamming_distance
    assert result.metadata["confident"] is False
