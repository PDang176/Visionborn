"""FeatureIdentifier (SIFT and ORB) on the real indices (data/indices/<algo>.pkl, .faiss, .ids.npy).

A reference scan must verify against its own keypoints and come back as Top-1 (by name: reprints
share art). Also checks the result contract, that inliers / scores / votes line up with the
predictions, that a featureless crop returns nothing, and that exhaustive search agrees with the
shortlist. Skips when the catalog or an index isn't built.
Loader failures (missing / stale / misaligned index) are in test_indices.py.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.identification.features import FeatureIdentifier


def _build(db, algorithm: str, search: str = "shortlist") -> FeatureIdentifier:
    try:
        return FeatureIdentifier(db, algorithm=algorithm, search=search)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


@pytest.fixture(scope="module", params=["sift", "orb"])
def features(request, real_db) -> FeatureIdentifier:
    return _build(real_db, request.param)


def test_reference_scan_finds_itself(features, real_db, reference_samples, check_result):
    for record, crop in reference_samples:
        result = features.identify(crop, top_k=5)
        check_result(result, real_db, 5)
        assert result.predicted_ids, f"{features.algorithm}: nothing verified for {record.simple_name}"
        assert real_db.get_by_id(result.top1_id).simple_name == record.simple_name, (
            f"{features.algorithm}: {record.simple_name} -> "
            f"{real_db.get_by_id(result.top1_id).simple_name}")
        assert result.metadata["confident"] is True


def test_metadata_lines_up_with_predictions(features, reference_samples):
    _, crop = reference_samples[0]
    result = features.identify(crop, top_k=5)
    meta, n = result.metadata, len(result.predicted_ids)
    assert meta["search"] == "shortlist"
    assert meta["keypoints"] > 0
    assert len(meta["inliers"]) == len(meta["good_matches"]) == len(meta["votes"]) == n
    assert all(i >= features.min_inliers for i in meta["inliers"])
    assert meta["inliers"] == sorted(meta["inliers"], reverse=True)
    # RANSAC inliers are a subset of the ratio-test matches
    assert all(g >= i for g, i in zip(meta["good_matches"], meta["inliers"]))
    assert result.scores == pytest.approx(
        [min(1.0, i / features.FULL_SCORE_INLIERS) for i in meta["inliers"]])
    assert meta["confident"] is (n > 0)


def test_top_k_caps_the_predictions(features, real_db, reference_samples, check_result):
    result = features.identify(reference_samples[1][1], top_k=1)
    check_result(result, real_db, 1)
    assert len(result.predicted_ids) == 1


def test_smaller_crop_gives_the_same_card(features, real_db, reference_samples):
    # A card 300 px tall in the frame (180 px is below what ORB / SIFT reliably handle, §7.2)
    for record, crop in reference_samples:
        small = cv2.resize(crop, (215, 300), interpolation=cv2.INTER_AREA)
        result = features.identify(small)
        assert result.predicted_ids, f"{features.algorithm}: nothing verified for {record.simple_name}"
        assert real_db.get_by_id(result.top1_id).simple_name == record.simple_name


def test_featureless_crop_returns_nothing(features, real_db, check_result):
    blank = np.full((503, 360, 3), 128, np.uint8)
    result = features.identify(blank)
    check_result(result, real_db, 5)
    assert result.predicted_ids == [] and result.scores == []
    assert result.metadata["keypoints"] == 0
    assert result.metadata["confident"] is False


def test_exhaustive_search_agrees_with_the_shortlist(real_db, reference_samples):
    # The shortlist approximates exhaustive search. ORB only, one card: exhaustive takes ~8 s
    shortlist = _build(real_db, "orb", "shortlist")
    exhaustive = _build(real_db, "orb", "exhaustive")
    assert exhaustive.global_index is None  # exhaustive never loads the FAISS index
    record, crop = reference_samples[0]
    a, b = shortlist.identify(crop), exhaustive.identify(crop)
    assert b.metadata["search"] == "exhaustive" and "votes" not in b.metadata
    assert real_db.get_by_id(b.top1_id).simple_name == record.simple_name
    assert a.top1_id == b.top1_id
