"""Precompute the Stage 2 lookup indices (pHash, SIFT, ORB, foundation embeddings).

    python scripts/02_build_indices.py                  # every index whose identifier exists
    python scripts/02_build_indices.py --index phash    # just one

Every reference scan is first resized to the rectified crop size from camera.yaml (360x503),
so the indices describe exactly what the detector hands identifiers at query time. Files go
in paths.yaml's database.indices_dir under the names in its `indices` section; settings come
from benchmark.yaml's `identifiers`.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Iterator, Optional, Tuple

import cv2
import imagehash
import numpy as np
from PIL import Image
from tqdm import tqdm

# Make `src` importable when run as a script from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import ProjectConfig, load_project_config
from src.utils.db import CardDatabase, CardRecord

INDEX_NAMES = ["phash", "sift", "orb", "dinov3", "radio"]


def iter_reference_crops(
    db: CardDatabase, cfg: ProjectConfig, desc: str, grayscale: bool = False
) -> Iterator[Tuple[CardRecord, np.ndarray]]:
    """Yield (record, image) for every card, resized to the rectified crop size.

    Location scans are already sideways (portrait), the same orientation the detector's warp
    produces, so every reference is used as-is.
    """
    rect = cfg.camera["rectification"]
    size = (int(rect["target_width"]), int(rect["target_height"]))
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    for rec in tqdm(db.all_records(), desc=desc):
        img_path = db.resolve_image_path(rec)
        img = cv2.imread(str(img_path), flag) if img_path.exists() else None
        if img is None:
            tqdm.write(f"Warning: missing or unreadable reference image for card ID {rec.id}: {img_path}")
            continue
        yield rec, cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def build_phash_index(db: CardDatabase, cfg: ProjectConfig, output_path: Path) -> None:
    """Computes perceptual hashes for all reference cards and saves to .npz."""
    hash_size = int(cfg.benchmark["identifiers"]["phash"]["hash_size"])
    ids, hashes = [], []
    for rec, crop in iter_reference_crops(db, cfg, "pHash"):
        pil_img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        ids.append(rec.id)
        hashes.append(imagehash.phash(pil_img, hash_size=hash_size).hash.flatten())

    np.savez_compressed(
        output_path,
        ids=np.array(ids, dtype=np.int32),
        hashes=np.array(hashes, dtype=np.uint8),  # (cards, hash_size**2) bits as 0/1
        hash_size=np.int32(hash_size),
    )
    print(f"Saved pHash index: {output_path} ({len(ids)} records, {hash_size ** 2}-bit hashes)")


def build_features_index(
    db: CardDatabase, cfg: ProjectConfig, algorithm: str, output_path: Path, faiss_path: Path
) -> None:
    """Extracts SIFT or ORB keypoints and descriptors for all reference cards and saves to .pkl,
    then builds the global descriptor index over all of them (.faiss + .ids.npy).

    Pickle layout:
        {"detector": "SIFT" | "ORB", "max_keypoints": int, "target_size": (w, h),
         "cards": {card_id: {"pts": float32 array (n, 7): x, y, size, angle, response, octave, class_id,
                             "desc": uint8 array (n, 128 SIFT | 32 ORB)}}}

    SIFT descriptors are whole numbers 0-255, so storing them as uint8 is lossless and 4x
    smaller; convert back with desc.astype(np.float32) before L2 matching.
    """
    # The identifier creates its query detector and reads the global index with the same
    # helpers, so both sides always agree
    from src.identification.features import build_global_index, create_detector, write_global_index

    feat_cfg = cfg.benchmark["identifiers"]["features"]
    max_keypoints = int(feat_cfg["max_keypoints"])
    detector = create_detector(algorithm, max_keypoints)
    detector_name = algorithm.upper()

    rect = cfg.camera["rectification"]
    feature_data = {}
    for rec, crop in iter_reference_crops(db, cfg, f"{detector_name} features", grayscale=True):
        keypoints, descriptors = detector.detectAndCompute(crop, None)
        if descriptors is None:
            tqdm.write(f"Warning: no {detector_name} keypoints for card ID {rec.id}")
            continue
        # Keypoints as one float32 row each (millions of Python tuples would bloat the pickle
        # and load slowly); descriptors as compact uint8 arrays
        pts = np.array([(*kp.pt, kp.size, kp.angle, kp.response, kp.octave, kp.class_id)
                        for kp in keypoints], dtype=np.float32)
        feature_data[rec.id] = {"pts": pts, "desc": descriptors.astype(np.uint8)}

    with open(output_path, "wb") as f:
        pickle.dump({
            "detector": detector_name,
            "max_keypoints": max_keypoints,
            "target_size": (int(rect["target_width"]), int(rect["target_height"])),
            "cards": feature_data,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    size_mb = output_path.stat().st_size / 1e6
    print(f"Saved {detector_name} feature index: {output_path} ({len(feature_data)} cards, {size_mb:.0f} MB)")

    # Global descriptor index for the shortlist. Rows follow the .pkl's card order; the ids
    # file names each row's card, so the identifier can check the two files line up.
    descriptors = [card["desc"] for card in feature_data.values()]
    index = build_global_index(algorithm, descriptors, int(feat_cfg["index_nlist"]))
    write_global_index(index, algorithm, faiss_path)
    ids_path = faiss_path.with_suffix(".ids.npy")
    row_ids = np.repeat(np.array(list(feature_data), dtype=np.int32), [len(d) for d in descriptors])
    np.save(ids_path, row_ids)
    size_mb = faiss_path.stat().st_size / 1e6
    print(f"Saved {detector_name} global index: {faiss_path} and {ids_path} "
          f"({len(row_ids):,} descriptors, {size_mb:.0f} MB)")


def build_faiss_index(
    db: CardDatabase, cfg: ProjectConfig, model_name: str, output_path: Path
) -> None:
    """Embeds every reference card with DINOv3 or RADIO and saves an exact cosine FAISS index
    (.faiss), its row -> card id mapping (.ids.npy) and the settings it was built with
    (.meta.json), which the identifier checks against the config on load."""
    import json

    import faiss

    # The identifier embeds queries and builds the index with the same code, so both sides agree
    from src.identification.foundation import FoundationIdentifier, build_embedding_index, meta_path

    from src.utils.device import clear_memory

    identifier = FoundationIdentifier(db, cfg.paths, cfg.benchmark, model_name=model_name,
                                      camera_cfg=cfg.camera, load_index=False)
    print(f"Embedding with {model_name.upper()} on {identifier.device}")
    embeddings, ids, batch = [], [], []

    def flush() -> None:
        embeddings.append(identifier.extract_embeddings([crop for _, crop in batch]))
        ids.extend(rec.id for rec, _ in batch)
        batch.clear()

    for rec, crop in iter_reference_crops(db, cfg, model_name.upper()):
        batch.append((rec, crop))
        if len(batch) == identifier.build_batch_size:
            flush()
    if batch:
        flush()

    # Free the model before the next one loads (DINOv3 and RADIO build back to back with --index all)
    device = identifier.device
    identifier.model = None
    clear_memory(device)

    if not embeddings:
        raise RuntimeError(f"No embeddings extracted for {model_name}. Check reference images.")

    index = build_embedding_index(np.vstack(embeddings))
    faiss.write_index(index, str(output_path))

    # Row i of the index is card ids[i]
    ids_path = output_path.with_suffix(".ids.npy")
    np.save(ids_path, np.array(ids, dtype=np.int32))
    with open(meta_path(output_path), "w", encoding="utf-8") as f:
        json.dump(identifier.index_settings(index.d), f, indent=2)
    print(f"Saved {model_name.upper()} FAISS index: {output_path} and {ids_path} "
          f"({len(ids)} vectors, {index.d}-d)")


def foundation_implemented() -> Optional[str]:
    """None if FoundationIdentifier exists, else the reason it can't be used."""
    try:
        from src.identification.foundation import FoundationIdentifier  # noqa: F401
    except ImportError as exc:
        return str(exc)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 2 lookup indices for Visionborn.")
    parser.add_argument(
        "--index",
        choices=INDEX_NAMES + ["all"],
        default="all",
        help="Which index artifact to build (all = every index whose identifier exists).",
    )
    args = parser.parse_args()

    cfg = load_project_config()
    db = CardDatabase(cfg.path("database", "sqlite_path"), cfg.root_dir)
    selected = INDEX_NAMES if args.index == "all" else [args.index]

    indices_dir = cfg.path("database", "indices_dir")
    indices_dir.mkdir(parents=True, exist_ok=True)

    for name in selected:
        output_path = indices_dir / cfg.paths["indices"][name]

        if name == "phash":
            build_phash_index(db, cfg, output_path)
        elif name in ("sift", "orb"):
            faiss_path = indices_dir / cfg.paths["indices"][f"{name}_faiss"]
            build_features_index(db, cfg, name, output_path, faiss_path)
        else:
            missing = foundation_implemented()
            if missing:
                message = f"Skipping {name}: FoundationIdentifier isn't implemented yet ({missing})."
                if args.index != "all":
                    sys.exit(message)
                print(message)
                continue
            build_faiss_index(db, cfg, name, output_path)

    print("Index building completed.")


if __name__ == "__main__":
    main()
