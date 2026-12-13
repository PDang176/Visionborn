from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import faiss
import numpy as np

from src.identification.base import BaseIdentifier, IdentificationResult
from src.utils.config import get_config
from src.utils.db import CardDatabase

ALGORITHMS = ("sift", "orb")
# shortlist:  FAISS vote shortlist, then RANSAC on the top cards (needs .pkl + .faiss + .ids.npy)
# exhaustive: ratio test + RANSAC against every card, the original approach (needs only the .pkl)
SEARCH_MODES = ("shortlist", "exhaustive")


def create_detector(algorithm: str, max_keypoints: int) -> cv2.Feature2D:
    """The keypoint detector for `algorithm`. scripts/02a_build_indices.py builds the reference
    index with this same function, so queries and references always use identical settings."""
    if algorithm == "sift":
        return cv2.SIFT_create(nfeatures=max_keypoints)
    if algorithm == "orb":
        return cv2.ORB_create(nfeatures=max_keypoints)
    raise ValueError(f"Unsupported feature algorithm: {algorithm!r} (expected one of {ALGORITHMS})")


# Training sample for the IVF clustering; a fixed seed makes every build identical.
INDEX_TRAIN_SAMPLES = 160_000  # FAISS wants >= 39 samples per IVF cluster (39 x 4096)


def build_global_index(algorithm: str, descriptors: List[np.ndarray], nlist: int) -> Any:
    """IVF index over every reference descriptor, rows in the order given.

    Both are approximate (only the clusters nearest a query are searched), which is fine for
    a shortlist that RANSAC verifies afterwards; measured on ORB it found the same shortlist
    as exact search, 100x faster.
      sift: float vectors stored as 8-bit (SIFT values are 0-255, so ~lossless): 215 MB, not 860.
      orb:  binary vectors compared by Hamming distance.
    """
    stacked = np.vstack(descriptors)
    if algorithm == "sift":
        stacked = stacked.astype(np.float32)
        dim = stacked.shape[1]
        index = faiss.IndexIVFScalarQuantizer(faiss.IndexFlatL2(dim), dim, nlist,
                                              faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_L2)
    elif algorithm == "orb":
        stacked = stacked.astype(np.uint8)
        bits = stacked.shape[1] * 8
        index = faiss.IndexBinaryIVF(faiss.IndexBinaryFlat(bits), bits, nlist)
    else:
        raise ValueError(f"Unsupported feature algorithm: {algorithm!r} (expected one of {ALGORITHMS})")
    sample = np.random.default_rng(0).choice(len(stacked), min(INDEX_TRAIN_SAMPLES, len(stacked)),
                                             replace=False)
    index.train(stacked[sample])
    index.add(stacked)
    return index


def write_global_index(index: Any, algorithm: str, path: Path) -> None:
    (faiss.write_index if algorithm == "sift" else faiss.write_index_binary)(index, str(path))


def read_global_index(algorithm: str, path: Path) -> Any:
    return (faiss.read_index if algorithm == "sift" else faiss.read_index_binary)(str(path))


class FeatureIdentifier(BaseIdentifier):
    """Local keypoint identifier (SIFT or ORB) with RANSAC geometric verification.

    Workflow:
      1. Resizes the rectified crop to camera.yaml's size (as the index was built) and detects
         up to max_keypoints SIFT/ORB keypoints.
      2. Candidates, by search mode (benchmark.yaml's features.search, or the `search` argument):
           shortlist:  every query descriptor finds its nearest neighbour among ALL reference
                       descriptors (one global FAISS index, prebuilt by 02a_build_indices.py)
                       and votes for that neighbour's card; the shortlist_size most-voted
                       cards go on.
           exhaustive: every card goes on. Very slow (measured median ~8-10 s per query for
                       ORB, ~13-21 s for SIFT, on CPU), but it needs only the .pkl and is the
                       baseline the shortlist approximates.
      3. Verification, per candidate card: k=2 matching + Lowe's ratio test, then a RANSAC
         homography; cards are ranked by RANSAC inlier count.
    """

    # Ratio-test survivors needed before attempting a homography
    MIN_GOOD_MATCHES = 10
    # Inlier count that maps to a score of 1.0
    FULL_SCORE_INLIERS = 50.0

    def __init__(
        self,
        db: Optional[CardDatabase] = None,
        paths_cfg: Optional[Dict[str, Any]] = None,
        benchmark_cfg: Optional[Dict[str, Any]] = None,
        algorithm: str = "sift",
        camera_cfg: Optional[Dict[str, Any]] = None,
        search: Optional[str] = None,
    ) -> None:
        """search overrides benchmark.yaml's features.search ("shortlist" or "exhaustive")."""
        cfg = get_config()
        paths_cfg = paths_cfg or cfg.paths
        benchmark_cfg = benchmark_cfg or cfg.benchmark
        camera_cfg = camera_cfg or cfg.camera

        self.algorithm = algorithm.lower()
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"Unsupported feature algorithm: {algorithm!r} (expected one of {ALGORITHMS})")

        # In-memory catalog; pass one in to share it with other identifiers
        self.db = db or CardDatabase()

        # Shared by SIFT and ORB, as the foundation block is shared by DINOv3 and RADIO
        algo_cfg = benchmark_cfg["identifiers"]["features"]
        self.max_keypoints = int(algo_cfg["max_keypoints"])
        self.lowe_ratio = float(algo_cfg["lowe_ratio"])
        self.ransac_reproj_thresh = float(algo_cfg["ransac_reproj_thresh"])
        self.min_inliers = int(algo_cfg["min_inliers"])
        self.shortlist_size = int(algo_cfg["shortlist_size"])
        self.index_nprobe = int(algo_cfg["index_nprobe"])
        self.search = (search or algo_cfg["search"]).lower()
        if self.search not in SEARCH_MODES:
            raise ValueError(f"Unsupported search mode: {self.search!r} (expected one of {SEARCH_MODES})")

        rect = camera_cfg["rectification"]
        self.target_size = (int(rect["target_width"]), int(rect["target_height"]))

        # Initialize feature detector and matching configuration based on algorithm
        self.detector = create_detector(self.algorithm, self.max_keypoints)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2 if self.algorithm == "sift" else cv2.NORM_HAMMING)

        # Resolve the precomputed indices generated by 02a_build_indices.py
        indices_dir = cfg.resolve_path(paths_cfg["database"]["indices_dir"])
        self.index_path = indices_dir / paths_cfg["indices"][self.algorithm]
        self.global_index_path = indices_dir / paths_cfg["indices"][f"{self.algorithm}_faiss"]
        self.reference_ids, self.reference_pts, self.reference_desc = self._load_index()
        # Exhaustive search never touches the global index, so it isn't loaded (or required)
        self.global_index, self.descriptor_owner = (
            self._load_global_index() if self.search == "shortlist" else (None, None))

    # ── Setup ────────────────────────────────────────────────────────────────

    def _load_index(self) -> Tuple[List[int], List[np.ndarray], List[np.ndarray]]:
        """Loads the precomputed keypoints and descriptors, checking they match this config."""
        if not self.index_path.exists():
            raise FileNotFoundError(
                f"Feature index not found at {self.index_path}. "
                f"Run `python scripts/02a_build_indices.py --index {self.algorithm}` first."
            )
        with open(self.index_path, "rb") as f:
            data = pickle.load(f)

        built = (data["detector"], data["max_keypoints"], tuple(data["target_size"]))
        expected = (self.algorithm.upper(), self.max_keypoints, self.target_size)
        if built != expected:
            raise ValueError(
                f"{self.index_path.name} was built for (detector, max_keypoints, size) {built}, "
                f"but the config says {expected}. Rebuild it with "
                f"`python scripts/02a_build_indices.py --index {self.algorithm}`."
            )

        ids, pts, desc = [], [], []
        for card_id, ref in data["cards"].items():
            ids.append(int(card_id))
            pts.append(ref["pts"][:, :2])  # x, y
            # SIFT is stored as lossless uint8; L2 matching needs float32. ORB stays binary.
            desc.append(ref["desc"].astype(np.float32) if self.algorithm == "sift" else ref["desc"])
        return ids, pts, desc

    def _load_global_index(self) -> Tuple[Any, np.ndarray]:
        """The prebuilt global descriptor index, plus each row's card position in self.reference_*."""
        ids_path = self.global_index_path.with_suffix(".ids.npy")
        rebuild = f"Run `python scripts/02a_build_indices.py --index {self.algorithm}`."
        if not self.global_index_path.exists() or not ids_path.exists():
            raise FileNotFoundError(f"Global index {self.global_index_path} or {ids_path.name} not found. {rebuild}")

        row_ids = np.load(ids_path)
        # Both files come from one build; a stale one would silently attribute descriptors to
        # the wrong cards, so check the rows follow the .pkl's cards and descriptor counts
        expected = np.repeat(np.array(self.reference_ids, dtype=row_ids.dtype),
                             [len(d) for d in self.reference_desc])
        index = read_global_index(self.algorithm, self.global_index_path)
        if index.ntotal != len(expected) or not np.array_equal(row_ids, expected):
            raise ValueError(f"{self.global_index_path.name} doesn't match {self.index_path.name}. {rebuild}")
        index.nprobe = self.index_nprobe

        owner = np.repeat(np.arange(len(self.reference_ids)), [len(d) for d in self.reference_desc])
        return index, owner.astype(np.int64)

    # ── Identification ───────────────────────────────────────────────────────

    def extract_query_features(self, crop: np.ndarray) -> Tuple[list, Optional[np.ndarray]]:
        """Keypoints and descriptors of a crop, preprocessed like the index."""
        crop = cv2.resize(crop, self.target_size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        if descriptors is not None and self.algorithm == "sift":
            descriptors = descriptors.astype(np.float32)
        return keypoints, descriptors

    def identify(self, rectified_crop: np.ndarray, top_k: int = 5) -> IdentificationResult:
        """Pick candidate cards (shortlist or every card), then rank them by RANSAC inliers.

        Only cards with at least min_inliers inliers are returned. Scores are
        min(1, inliers / 50). metadata["confident"] is True when any card verified.
        """
        query_kp, query_desc = self.extract_query_features(rectified_crop)
        metadata: Dict[str, Any] = {"keypoints": len(query_kp), "search": self.search, "confident": False}
        if query_desc is None or len(query_kp) < 4:
            return IdentificationResult(metadata=metadata)

        # 1. Candidates
        if self.search == "shortlist":
            # Nearest reference descriptor per query descriptor votes for its card
            _, nearest = self.global_index.search(query_desc, 1)
            nearest = nearest[:, 0]
            votes = np.bincount(self.descriptor_owner[nearest[nearest >= 0]],
                                minlength=len(self.reference_ids))
            candidates = [int(i) for i in np.argsort(-votes, kind="stable")[:self.shortlist_size]
                          if votes[i] > 0]
        else:
            candidates = range(len(self.reference_ids))

        # 2. Verify each candidate geometrically
        query_pts = np.float32([kp.pt for kp in query_kp])
        verified = []  # (inliers, ratio-test matches, card position)
        for pos in candidates:
            inliers, good = self._ransac_inliers(query_pts, query_desc, pos)
            if inliers >= self.min_inliers:
                verified.append((inliers, good, pos))

        # Highest inlier count first; ratio-test matches break ties
        verified.sort(key=lambda v: (v[0], v[1]), reverse=True)
        verified = verified[:top_k]
        metadata.update({
            "inliers": [v[0] for v in verified],
            "good_matches": [v[1] for v in verified],
            "confident": bool(verified),
        })
        if self.search == "shortlist":
            metadata["votes"] = [int(votes[v[2]]) for v in verified]
            # Every card that reached verification, most votes first: lets the benchmark tell a
            # miss the shortlist caused from one RANSAC caused (shortlist_rank / shortlist_recall)
            metadata["shortlist"] = [int(self.reference_ids[pos]) for pos in candidates]
        return IdentificationResult(
            predicted_ids=[self.reference_ids[pos] for _, _, pos in verified],
            scores=[min(1.0, inliers / self.FULL_SCORE_INLIERS) for inliers, _, _ in verified],
            metadata=metadata,
        )

    def _ransac_inliers(self, query_pts: np.ndarray, query_desc: np.ndarray, pos: int) -> Tuple[int, int]:
        """k=2 matches + Lowe's ratio test against one reference card, then RANSAC.
        Returns (inliers, ratio-test survivors)."""
        ref_desc = self.reference_desc[pos]
        if len(ref_desc) < 2:
            return 0, 0
        good = [pair[0] for pair in self.matcher.knnMatch(query_desc, ref_desc, k=2)
                if len(pair) == 2 and pair[0].distance < self.lowe_ratio * pair[1].distance]
        if len(good) < self.MIN_GOOD_MATCHES:
            return 0, len(good)

        src_pts = query_pts[[m.queryIdx for m in good]].reshape(-1, 1, 2)
        dst_pts = self.reference_pts[pos][[m.trainIdx for m in good]].reshape(-1, 1, 2)
        # RANSAC homography geometric verification
        _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, self.ransac_reproj_thresh)
        return (int(mask.sum()) if mask is not None else 0), len(good)
