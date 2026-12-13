"""FoundationIdentifier (DINOv3 and RADIO) on the real weights (models/) and indices (data/indices/).

A reference scan's embedding is in the index, so it must come back as Top-1 (by name: reprints
share art) at a cosine similarity of ~1. Also checks the result contract, that scores are the
cosine similarities and `confident` follows min_similarity, that a smaller crop gives the same
card, that batching doesn't change embeddings, and that the GPU and the CPU agree. Runs on
benchmark.yaml's device (CUDA / MPS / CPU). Skips when the catalog, weights or an index is missing.
Loader failures (missing / stale index, devices) are in test_indices.py.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.identification.foundation import FoundationIdentifier
from src.utils.device import clear_memory

SELF_SIMILARITY = 0.98  # FP16 on the GPU vs the index's batched build: ~1 minus rounding


def _build(db, model_name: str, device=None) -> FoundationIdentifier:
    try:
        return FoundationIdentifier(db, model_name=model_name, device=device)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


@pytest.fixture(scope="module", params=["dinov3", "radio"])
def foundation(request, real_db):
    identifier = _build(real_db, request.param)
    yield identifier
    device = identifier.device
    del identifier
    clear_memory(device)  # free GPU memory before the next model loads


def test_reference_scan_finds_itself(foundation, real_db, reference_samples, check_result):
    for record, crop in reference_samples:
        result = foundation.identify(crop, top_k=5)
        check_result(result, real_db, 5)
        name = foundation.model_name
        assert real_db.get_by_id(result.top1_id).simple_name == record.simple_name, (
            f"{name}: {record.simple_name} -> {real_db.get_by_id(result.top1_id).simple_name}")
        assert record.id in result.predicted_ids, f"{name}: {record.simple_name} not in Top-5"
        own = result.scores[result.predicted_ids.index(record.id)]
        assert own >= SELF_SIMILARITY, f"{name}: {record.simple_name} matched itself at {own:.4f}"
        assert result.metadata["confident"] is True


def test_scores_are_cosine_similarities(foundation, reference_samples):
    _, crop = reference_samples[0]
    result = foundation.identify(crop, top_k=10)
    assert len(result.predicted_ids) == 10
    assert result.metadata["similarities"] == result.scores
    assert all(-1.001 <= s <= 1.001 for s in result.scores)
    assert result.metadata["confident"] is (result.scores[0] >= foundation.min_similarity)


@pytest.mark.parametrize("top_k", [1, 3])
def test_returns_exactly_top_k(foundation, real_db, reference_samples, check_result, top_k):
    result = foundation.identify(reference_samples[1][1], top_k=top_k)
    check_result(result, real_db, top_k)
    assert len(result.predicted_ids) == top_k


def test_smaller_crop_gives_the_same_card(foundation, real_db, reference_samples):
    for record, crop in reference_samples:
        small = cv2.resize(crop, (129, 180), interpolation=cv2.INTER_AREA)  # a card 180 px tall
        top1 = real_db.get_by_id(foundation.identify(small).top1_id)
        assert top1.simple_name == record.simple_name


def test_embeddings_are_unit_length_and_fit_the_index(foundation, reference_samples):
    crops = [crop for _, crop in reference_samples[:3]]
    vecs = foundation.extract_embeddings(crops)
    assert vecs.shape == (3, foundation.index.d) and vecs.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)


def test_batching_does_not_change_embeddings(foundation, reference_samples):
    # Batching every card in a frame into one forward pass relies on this
    crops = [crop for _, crop in reference_samples[:4]]
    batched = foundation.extract_embeddings(crops)
    single = np.stack([foundation.extract_embedding(c) for c in crops])
    cosines = np.sum(batched * single, axis=1)
    assert np.all(cosines >= 0.999), f"batched vs single cosine: {cosines}"


def test_gpu_and_cpu_agree(foundation, real_db, reference_samples):
    if str(foundation.device).startswith("cpu"):
        pytest.skip("Running on the CPU already: no GPU to compare against")
    cpu = _build(real_db, foundation.model_name, device="cpu")
    assert str(cpu.device) == "cpu" and cpu.use_fp16 is False
    try:
        for record, crop in reference_samples[:3]:
            cosine = float(foundation.extract_embedding(crop) @ cpu.extract_embedding(crop))
            assert cosine >= 0.99, f"{record.simple_name}: GPU vs CPU cosine {cosine:.4f}"
            assert foundation.identify(crop).top1_id == cpu.identify(crop).top1_id
    finally:
        del cpu
