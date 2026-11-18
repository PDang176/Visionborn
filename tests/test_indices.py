"""Precomputed Stage 2 artifacts (scripts/02_build_indices.py) must stay aligned 1-to-1 with the
SQLite catalog's card ids, and every identifier must fail cleanly when one is missing or stale.

Part 1 checks the real files in data/indices/ (each test skips if its file isn't built yet).
Part 2 builds tiny indices in a temp folder and checks how the loaders react to them.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import faiss
import numpy as np
import pytest

from src.identification.features import FeatureIdentifier, build_global_index, write_global_index
from src.identification.foundation import FoundationIdentifier, build_embedding_index, meta_path
from src.identification.phash import PHashIdentifier
from src.utils.config import load_project_config
from src.utils.db import CardDatabase

cfg = load_project_config()
INDICES_DIR = cfg.path("database", "indices_dir")
RECT = cfg.camera["rectification"]
TARGET_SIZE = (int(RECT["target_width"]), int(RECT["target_height"]))
HASH_SIZE = int(cfg.benchmark["identifiers"]["phash"]["hash_size"])
MAX_KEYPOINTS = int(cfg.benchmark["identifiers"]["features"]["max_keypoints"])
DESC_WIDTH = {"sift": 128, "orb": 32}  # SIFT: 128 uint8 values; ORB: 256 bits packed in 32 bytes


def real_index(key: str) -> Path:
    """Path of a real built artifact, skipping the test if it hasn't been built."""
    path = INDICES_DIR / cfg.paths["indices"][key]
    if not path.exists():
        pytest.skip(f"{path.name} not built (run scripts/02_build_indices.py)")
    return path


@pytest.fixture(scope="module")
def db() -> CardDatabase:
    return CardDatabase(cfg.path("database", "sqlite_path"), project_root=cfg.root_dir)


@pytest.fixture(scope="module")
def db_ids(db: CardDatabase) -> np.ndarray:
    """Every SQLite primary key, ascending (the order 02_build_indices.py walks the catalog)."""
    return np.array([r.id for r in db.all_records()], dtype=np.int64)


# ═════════════════════════════════════════════════════════════════════════════
# Part 1: real artifacts vs. the SQLite catalog
# ═════════════════════════════════════════════════════════════════════════════


def test_phash_index_aligned_with_sqlite(db_ids: np.ndarray):
    with np.load(real_index("phash")) as data:
        ids, hashes, hash_size = data["ids"], data["hashes"], int(data["hash_size"])

    assert hash_size == HASH_SIZE, "rebuild: benchmark.yaml hash_size changed"
    np.testing.assert_array_equal(ids, db_ids)  # every card, once, in primary-key order
    assert hashes.shape == (len(db_ids), HASH_SIZE ** 2)
    assert set(np.unique(hashes)) <= {0, 1}


@pytest.fixture(scope="module", params=["sift", "orb"])
def feature_pkl(request) -> tuple[str, dict]:
    algorithm = request.param
    with open(real_index(algorithm), "rb") as f:
        return algorithm, pickle.load(f)


def test_feature_index_aligned_with_sqlite(feature_pkl, db_ids: np.ndarray):
    algorithm, data = feature_pkl
    assert data["detector"] == algorithm.upper()
    assert data["max_keypoints"] == MAX_KEYPOINTS
    assert tuple(data["target_size"]) == TARGET_SIZE

    ids = np.array(list(data["cards"]), dtype=np.int64)
    # 02_build_indices.py only drops a card that yields no keypoints at all, which no Lorcana
    # scan does, so every catalog card must be present exactly once, in primary-key order
    np.testing.assert_array_equal(ids, db_ids)


def test_feature_index_entries_well_formed(feature_pkl):
    algorithm, data = feature_pkl
    for card_id, ref in data["cards"].items():
        pts, desc = ref["pts"], ref["desc"]
        # OpenCV's SIFT keeps every keypoint tied with the last one at the nfeatures cutoff, so
        # it can return a few more than max_keypoints (up to 503 of 500 in the real index)
        limit = MAX_KEYPOINTS + (5 if algorithm == "sift" else 0)
        assert 0 < len(desc) <= limit, f"card {card_id}: {len(desc)} descriptors"
        assert pts.shape == (len(desc), 7), f"card {card_id}: keypoints and descriptors out of step"
        assert desc.shape[1] == DESC_WIDTH[algorithm] and desc.dtype == np.uint8
        # Keypoints lie inside the rectified crop they were detected on
        assert (pts[:, 0] >= 0).all() and (pts[:, 0] <= TARGET_SIZE[0]).all()
        assert (pts[:, 1] >= 0).all() and (pts[:, 1] <= TARGET_SIZE[1]).all()


def test_feature_global_index_aligned_with_pkl(feature_pkl):
    """Row i of {algo}.faiss is a descriptor of card ids[i], following the .pkl's card order."""
    algorithm, data = feature_pkl
    faiss_path = real_index(f"{algorithm}_faiss")
    ids_path = faiss_path.with_suffix(".ids.npy")
    assert ids_path.exists(), f"{ids_path.name} missing next to {faiss_path.name}"

    row_ids = np.load(ids_path)
    expected = np.repeat(np.array(list(data["cards"]), dtype=row_ids.dtype),
                         [len(ref["desc"]) for ref in data["cards"].values()])
    np.testing.assert_array_equal(row_ids, expected)

    read = faiss.read_index if algorithm == "sift" else faiss.read_index_binary
    index = read(str(faiss_path))
    assert index.ntotal == len(row_ids)
    assert index.d == (128 if algorithm == "sift" else 256)  # binary index dims are in bits


@pytest.mark.parametrize("model", ["dinov3", "radio"])
def test_foundation_index_aligned_with_sqlite(model: str, db_ids: np.ndarray):
    faiss_path = real_index(model)
    ids_path = faiss_path.with_suffix(".ids.npy")
    assert ids_path.exists() and meta_path(faiss_path).exists()

    index = faiss.read_index(str(faiss_path))
    ids = np.load(ids_path)
    with open(meta_path(faiss_path), encoding="utf-8") as f:
        meta = json.load(f)

    np.testing.assert_array_equal(ids, db_ids)  # one embedding per card, primary-key order
    assert index.ntotal == len(ids)

    # The sidecar matches the index and the current config (else the identifier refuses it)
    model_cfg = cfg.benchmark["identifiers"]["foundation"][model]
    assert meta == {
        "model": model,
        "input_size": [int(model_cfg["input_width"]), int(model_cfg["input_height"])],
        "target_size": list(TARGET_SIZE),
        "dim": index.d,
    }

    # Rows are L2-normalized, so inner product is cosine similarity
    norms = np.linalg.norm(index.reconstruct_n(0, index.ntotal), axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-4)


def test_foundation_dims_match_models():
    """DINOv3 ViT-S/16 gives a 384-d CLS token; RADIOv2.5-B concatenates its teacher summaries."""
    for model, dim in (("dinov3", 384), ("radio", 2304)):
        path = INDICES_DIR / cfg.paths["indices"][model]
        if path.exists():
            assert faiss.read_index(str(path)).d == dim, model


# ═════════════════════════════════════════════════════════════════════════════
# Part 2: loaders on tiny temp indices
# ═════════════════════════════════════════════════════════════════════════════


@pytest.fixture
def sample_card_ids(db: CardDatabase) -> list[int]:
    """Five real catalog ids, so loaded rows still resolve through the database."""
    return [r.id for r in db.all_records()[:5]]


# mock_paths (an isolated paths.yaml in tmp_path) comes from tests/conftest.py


def mock_index(mock_paths: dict, key: str) -> Path:
    return Path(mock_paths["database"]["indices_dir"]) / mock_paths["indices"][key]


# ── pHash ────────────────────────────────────────────────────────────────────


def write_phash(path: Path, ids: list[int], hash_size: int = HASH_SIZE) -> None:
    rng = np.random.default_rng(0)
    np.savez_compressed(path, ids=np.array(ids, dtype=np.int32),
                        hashes=rng.integers(0, 2, (len(ids), hash_size ** 2), dtype=np.uint8),
                        hash_size=np.int32(hash_size))


def test_phash_loader_keeps_alignment(db, mock_paths, sample_card_ids):
    write_phash(mock_index(mock_paths, "phash"), sample_card_ids)
    ident = PHashIdentifier(db, mock_paths, cfg.benchmark, cfg.camera)
    assert list(ident.reference_ids) == sample_card_ids
    assert ident.reference_hashes.shape == (len(sample_card_ids), HASH_SIZE ** 2)


def test_missing_phash_index_raises(db, mock_paths):
    with pytest.raises(FileNotFoundError, match="pHash index not found"):
        PHashIdentifier(db, mock_paths, cfg.benchmark, cfg.camera)


def test_stale_phash_hash_size_raises(db, mock_paths, sample_card_ids):
    write_phash(mock_index(mock_paths, "phash"), sample_card_ids, hash_size=HASH_SIZE * 2)
    with pytest.raises(ValueError, match="hash_size"):
        PHashIdentifier(db, mock_paths, cfg.benchmark, cfg.camera)


# ── SIFT / ORB ───────────────────────────────────────────────────────────────


def fake_features(algorithm: str, ids: list[int], n_desc: int = 40) -> dict:
    rng = np.random.default_rng(0)
    width = DESC_WIDTH[algorithm]
    return {cid: {"pts": rng.uniform(0, 300, (n_desc, 7)).astype(np.float32),
                  "desc": rng.integers(0, 256, (n_desc, width), dtype=np.uint8)} for cid in ids}


def write_features(mock_paths: dict, algorithm: str, cards: dict, *, row_ids=None,
                   max_keypoints: int = MAX_KEYPOINTS) -> None:
    """Writes the .pkl and its global index + .ids.npy as 02_build_indices.py does."""
    with open(mock_index(mock_paths, algorithm), "wb") as f:
        pickle.dump({"detector": algorithm.upper(), "max_keypoints": max_keypoints,
                     "target_size": TARGET_SIZE, "cards": cards}, f)
    descriptors = [c["desc"] for c in cards.values()]
    faiss_path = mock_index(mock_paths, f"{algorithm}_faiss")
    write_global_index(build_global_index(algorithm, descriptors, nlist=1), algorithm, faiss_path)
    if row_ids is None:
        row_ids = np.repeat(np.array(list(cards), dtype=np.int32), [len(d) for d in descriptors])
    np.save(faiss_path.with_suffix(".ids.npy"), row_ids)


@pytest.mark.parametrize("algorithm", ["sift", "orb"])
def test_feature_loader_keeps_alignment(db, mock_paths, sample_card_ids, algorithm):
    write_features(mock_paths, algorithm, fake_features(algorithm, sample_card_ids))
    ident = FeatureIdentifier(db, mock_paths, cfg.benchmark, algorithm, cfg.camera, search="shortlist")
    assert ident.reference_ids == sample_card_ids
    assert ident.global_index.ntotal == len(ident.descriptor_owner)
    # Each global row maps back to the card position whose descriptors it came from
    np.testing.assert_array_equal(np.bincount(ident.descriptor_owner),
                                  [len(d) for d in ident.reference_desc])


@pytest.mark.parametrize("algorithm", ["sift", "orb"])
def test_missing_feature_index_raises(db, mock_paths, algorithm):
    with pytest.raises(FileNotFoundError, match="Feature index not found"):
        FeatureIdentifier(db, mock_paths, cfg.benchmark, algorithm, cfg.camera)


@pytest.mark.parametrize("algorithm", ["sift", "orb"])
def test_missing_global_index_raises_only_for_shortlist(db, mock_paths, sample_card_ids, algorithm):
    write_features(mock_paths, algorithm, fake_features(algorithm, sample_card_ids))
    mock_index(mock_paths, f"{algorithm}_faiss").unlink()
    with pytest.raises(FileNotFoundError, match="Global index"):
        FeatureIdentifier(db, mock_paths, cfg.benchmark, algorithm, cfg.camera, search="shortlist")
    # Exhaustive search needs only the .pkl
    ident = FeatureIdentifier(db, mock_paths, cfg.benchmark, algorithm, cfg.camera, search="exhaustive")
    assert ident.global_index is None and ident.reference_ids == sample_card_ids


@pytest.mark.parametrize("algorithm", ["sift", "orb"])
def test_missing_global_ids_raises(db, mock_paths, sample_card_ids, algorithm):
    write_features(mock_paths, algorithm, fake_features(algorithm, sample_card_ids))
    mock_index(mock_paths, f"{algorithm}_faiss").with_suffix(".ids.npy").unlink()
    with pytest.raises(FileNotFoundError, match="ids.npy"):
        FeatureIdentifier(db, mock_paths, cfg.benchmark, algorithm, cfg.camera, search="shortlist")


@pytest.mark.parametrize("algorithm", ["sift", "orb"])
def test_misaligned_global_ids_raise(db, mock_paths, sample_card_ids, algorithm):
    """A stale .ids.npy (cards swapped) would credit descriptors to the wrong card."""
    cards = fake_features(algorithm, sample_card_ids)
    rows = np.repeat(np.array(sample_card_ids[::-1], dtype=np.int32), 40)
    write_features(mock_paths, algorithm, cards, row_ids=rows)
    with pytest.raises(ValueError, match="doesn't match"):
        FeatureIdentifier(db, mock_paths, cfg.benchmark, algorithm, cfg.camera, search="shortlist")


@pytest.mark.parametrize("algorithm", ["sift", "orb"])
def test_global_ids_count_mismatch_raises(db, mock_paths, sample_card_ids, algorithm):
    cards = fake_features(algorithm, sample_card_ids)
    rows = np.repeat(np.array(sample_card_ids, dtype=np.int32), 40)[:-1]  # one row short
    write_features(mock_paths, algorithm, cards, row_ids=rows)
    with pytest.raises(ValueError, match="doesn't match"):
        FeatureIdentifier(db, mock_paths, cfg.benchmark, algorithm, cfg.camera, search="shortlist")


@pytest.mark.parametrize("algorithm", ["sift", "orb"])
def test_stale_feature_settings_raise(db, mock_paths, sample_card_ids, algorithm):
    write_features(mock_paths, algorithm, fake_features(algorithm, sample_card_ids),
                   max_keypoints=MAX_KEYPOINTS + 1)
    with pytest.raises(ValueError, match="max_keypoints"):
        FeatureIdentifier(db, mock_paths, cfg.benchmark, algorithm, cfg.camera)


# ── DINOv3 / RADIO ───────────────────────────────────────────────────────────


@pytest.fixture
def no_model(monkeypatch):
    """Skip loading real weights so only index validation runs."""
    monkeypatch.setattr(FoundationIdentifier, "_load_model", lambda self: None)
    monkeypatch.setattr(FoundationIdentifier, "_normalization", lambda self: (None, None))


def foundation(db, mock_paths, model: str) -> FoundationIdentifier:
    return FoundationIdentifier(db, mock_paths, cfg.benchmark, model_name=model, camera_cfg=cfg.camera)


def write_foundation(mock_paths: dict, model: str, ids: list[int], dim: int, *,
                     n_rows: int | None = None, meta_override: dict | None = None) -> None:
    """Writes .faiss + .ids.npy + .meta.json as 02_build_indices.py does."""
    rng = np.random.default_rng(0)
    path = mock_index(mock_paths, model)
    faiss.write_index(build_embedding_index(rng.standard_normal((n_rows or len(ids), dim))), str(path))
    np.save(path.with_suffix(".ids.npy"), np.array(ids, dtype=np.int32))
    model_cfg = cfg.benchmark["identifiers"]["foundation"][model]
    meta = {"model": model, "input_size": [int(model_cfg["input_width"]), int(model_cfg["input_height"])],
            "target_size": list(TARGET_SIZE), "dim": dim, **(meta_override or {})}
    meta_path(path).write_text(json.dumps(meta), encoding="utf-8")


@pytest.mark.parametrize("model, dim", [("dinov3", 384), ("radio", 2304)])
def test_foundation_loader_keeps_alignment(db, mock_paths, sample_card_ids, no_model, model, dim):
    write_foundation(mock_paths, model, sample_card_ids, dim)
    ident = foundation(db, mock_paths, model)
    assert list(ident.reference_ids) == sample_card_ids
    assert ident.index.ntotal == len(sample_card_ids) and ident.index.d == dim


@pytest.mark.parametrize("model", ["dinov3", "radio"])
@pytest.mark.parametrize("missing", [".faiss", ".ids.npy", ".meta.json"])
def test_missing_foundation_file_raises(db, mock_paths, sample_card_ids, no_model, model, missing):
    write_foundation(mock_paths, model, sample_card_ids, 384)
    mock_index(mock_paths, model).with_suffix(missing).unlink()
    with pytest.raises(FileNotFoundError, match=f"{model}{missing} not found"):
        foundation(db, mock_paths, model)


@pytest.mark.parametrize("model", ["dinov3", "radio"])
def test_missing_foundation_index_raises(db, mock_paths, no_model, model):
    with pytest.raises(FileNotFoundError, match="not found"):
        foundation(db, mock_paths, model)


@pytest.mark.parametrize("model", ["dinov3", "radio"])
def test_foundation_row_count_mismatch_raises(db, mock_paths, sample_card_ids, no_model, model):
    write_foundation(mock_paths, model, sample_card_ids, 384, n_rows=len(sample_card_ids) + 1)
    with pytest.raises(ValueError, match="rows"):
        foundation(db, mock_paths, model)


@pytest.mark.parametrize("override", [{"dim": 768}, {"input_size": [1, 1]}, {"target_size": [1, 1]},
                                      {"model": "other"}])
def test_stale_foundation_meta_raises(db, mock_paths, sample_card_ids, no_model, override):
    write_foundation(mock_paths, "dinov3", sample_card_ids, 384, meta_override=override)
    with pytest.raises(ValueError, match="was built with"):
        foundation(db, mock_paths, "dinov3")


# ── Device override (dinov3_cpu / radio_cpu) ─────────────────────────────────


@pytest.mark.parametrize("model, dim", [("dinov3", 384), ("radio", 2304)])
def test_foundation_device_cpu_override(db, mock_paths, sample_card_ids, no_model, model, dim):
    """device="cpu" forces the CPU (and FP32) whatever benchmark.yaml or the hardware says,
    while loading the same, still-aligned index."""
    write_foundation(mock_paths, model, sample_card_ids, dim)
    ident = FoundationIdentifier(db, mock_paths, cfg.benchmark, model_name=model,
                                 camera_cfg=cfg.camera, device="cpu")
    assert ident.device.type == "cpu" and ident.use_fp16 is False
    assert list(ident.reference_ids) == sample_card_ids


def test_foundation_device_defaults_to_config(db, mock_paths, sample_card_ids, no_model, monkeypatch):
    """Without the argument, runtime.device from benchmark.yaml decides."""
    import torch
    write_foundation(mock_paths, "dinov3", sample_card_ids, 384)
    bench = {**cfg.benchmark, "runtime": {**cfg.benchmark["runtime"], "device": "cpu"}}
    assert FoundationIdentifier(db, mock_paths, bench, model_name="dinov3",
                                camera_cfg=cfg.camera).device.type == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    bench["runtime"] = {**bench["runtime"], "device": "auto", "use_fp16": True}
    ident = FoundationIdentifier(db, mock_paths, bench, model_name="dinov3", camera_cfg=cfg.camera)
    assert ident.device.type == "cuda" and ident.use_fp16 is True


def test_foundation_device_override_beats_config(db, mock_paths, sample_card_ids, no_model, monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    write_foundation(mock_paths, "dinov3", sample_card_ids, 384)
    bench = {**cfg.benchmark, "runtime": {**cfg.benchmark["runtime"], "device": "cuda"}}
    ident = FoundationIdentifier(db, mock_paths, bench, model_name="dinov3",
                                 camera_cfg=cfg.camera, device="cpu")
    assert ident.device.type == "cpu" and ident.use_fp16 is False


def test_foundation_unavailable_gpu_override_raises(db, mock_paths, sample_card_ids, no_model, monkeypatch):
    """Asking for a GPU the machine lacks fails loudly instead of quietly timing the CPU."""
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    write_foundation(mock_paths, "dinov3", sample_card_ids, 384)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        FoundationIdentifier(db, mock_paths, cfg.benchmark, model_name="dinov3",
                             camera_cfg=cfg.camera, device="cuda")
