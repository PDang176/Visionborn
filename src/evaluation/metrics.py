"""Scoring for the benchmark: Top-k accuracy, confidence calibration, detector matching,
latency and GPU memory.

The harness (src/evaluation/harness.py) logs raw rows; everything here turns them into numbers.
Accuracy is counted two ways, since reprints share a name (and often the art):

  * by id:   the exact printing (`rank`, the position of the true id in predicted_ids)
  * by name: any printing with the true simple_name (`name_rank`)

A rank of -1 means "not in the predictions" (or, end to end, the detector never found the card).
"""
from __future__ import annotations

if __name__ == "__main__":  # library module: import it, don't run it
    raise SystemExit("src/evaluation/metrics.py is a library module and can't be run on its own. "
                     "Import it (from src.evaluation.metrics import ...) or run a script in scripts/.")

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from src.utils.timer import latency_stats

MATCH_IOU = 0.5  # polygon IoU for a detection to count as finding a labelled card


# ==============================================================================
# Identification
# ==============================================================================

def rank_of(predicted_ids: Sequence[int], true_id: Optional[int]) -> int:
    """Position of true_id in predicted_ids (0 = Top-1), or -1 if it isn't there."""
    if true_id is None:
        return -1
    for i, pid in enumerate(predicted_ids):
        if int(pid) == int(true_id):
            return i
    return -1


def name_rank(predicted_names: Sequence[Optional[str]], true_name: Optional[str]) -> int:
    """Position of the first prediction with the true card's simple_name, or -1."""
    if not true_name:
        return -1
    for i, name in enumerate(predicted_names):
        if name == true_name:
            return i
    return -1


def _rank_column(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(df[column], errors="coerce").fillna(-1).astype(int)


def topk_accuracy(ranks: pd.Series, k: int) -> float:
    """Share of rows whose rank is within the first k (rank -1 counts as a miss)."""
    if len(ranks) == 0:
        return float("nan")
    return float(((ranks >= 0) & (ranks < k)).mean())


def confidence_stats(confident: pd.Series, correct: pd.Series) -> Dict[str, float]:
    """How well an identifier's own `confident` flag predicts a correct Top-1.

    coverage:  share of rows flagged confident
    precision: share of confident rows whose Top-1 is right (what a user can trust)
    recall:    share of right Top-1s that were flagged confident (what the flag throws away)
    """
    confident = confident.fillna(False).astype(bool)
    correct = correct.fillna(False).astype(bool)
    n_conf, n_correct = int(confident.sum()), int(correct.sum())
    both = int((confident & correct).sum())
    return {
        "coverage": n_conf / len(confident) if len(confident) else float("nan"),
        "conf_precision": both / n_conf if n_conf else float("nan"),
        "conf_recall": both / n_correct if n_correct else float("nan"),
    }


def identification_summary(cards: pd.DataFrame, group_by: Sequence[str] = ("pipeline",),
                           top_k: Sequence[int] = (1, 5),
                           latency_column: str = "identify_ms") -> pd.DataFrame:
    """One row per group: Top-k accuracy by id and by name, confidence calibration and latency.

    Rows without a true card (false-positive detections) are left out of accuracy; they are
    negatives and only feed `fp_confident`, the share of them an identifier wrongly calls confident.
    """
    rows = []
    for key, group in cards.groupby(list(group_by), dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        labelled = group[group["true_id"].notna()]
        negatives = group[group["true_id"].isna()]
        ranks = _rank_column(labelled, "rank")
        names = _rank_column(labelled, "name_rank")
        row: Dict[str, object] = dict(zip(group_by, key))
        row["n"] = len(labelled)
        for k in top_k:
            row[f"top{k}"] = topk_accuracy(ranks, k)
        for k in top_k:
            row[f"name_top{k}"] = topk_accuracy(names, k)
        row.update(confidence_stats(labelled["confident"], ranks == 0))
        row["n_negatives"] = len(negatives)
        row["fp_confident"] = (float(negatives["confident"].fillna(False).astype(bool).mean())
                               if len(negatives) else float("nan"))
        if latency_column in group:
            stats = latency_stats(group[latency_column].dropna())
            row.update({"median_ms": stats["median_ms"], "p95_ms": stats["p95_ms"],
                        "fps": stats["fps"]})
        rows.append(row)
    return pd.DataFrame(rows)


# ==============================================================================
# Detection
# ==============================================================================

def polygon_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two convex quads (4x2, any corner order that traces the outline)."""
    a, b = np.asarray(a, np.float32).reshape(-1, 2), np.asarray(b, np.float32).reshape(-1, 2)
    inter, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return float(inter / union) if union > 0 else 0.0


def match_detections(preds: Sequence[np.ndarray], gts: Sequence[np.ndarray],
                     min_iou: float = MATCH_IOU) -> List[Tuple[int, int, float]]:
    """Greedy one-to-one matching, highest IoU first: (pred index, gt index, IoU) per pair."""
    if len(preds) == 0 or len(gts) == 0:
        return []
    ious = np.array([[polygon_iou(p, g) for g in gts] for p in preds])
    used_p, used_g, pairs = set(), set(), []
    for flat in np.argsort(-ious, axis=None):
        i, j = (int(v) for v in np.unravel_index(flat, ious.shape))
        if ious[i, j] < min_iou:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            pairs.append((i, j, float(ious[i, j])))
    return pairs


def detection_summary(frames: pd.DataFrame, cards: pd.DataFrame,
                      group_by: Sequence[str] = ("detector",)) -> pd.DataFrame:
    """One row per group: precision, recall, mean IoU of found cards, false detections on
    card-free scenes, and detector latency per frame."""
    rows = []
    for key, group in frames.groupby(list(group_by), dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        n_gt, n_det, tp = (int(group[c].sum()) for c in ("n_gt", "n_det", "n_matched"))
        mask = np.ones(len(cards), dtype=bool)
        for col, val in zip(group_by, key):
            mask &= (cards[col] == val).to_numpy() if not pd.isna(val) else cards[col].isna().to_numpy()
        ious = cards.loc[mask & cards["matched"].fillna(False).astype(bool).to_numpy(), "iou"]
        empty = group[group["n_gt"] == 0]
        stats = latency_stats(group["detect_ms"].dropna())
        row: Dict[str, object] = dict(zip(group_by, key))
        row.update({
            "frames": len(group),
            "n_gt": n_gt,
            "n_det": n_det,
            "precision": tp / n_det if n_det else float("nan"),
            "recall": tp / n_gt if n_gt else float("nan"),
            "mean_iou": float(ious.mean()) if len(ious) else float("nan"),
            "empty_frames": len(empty),
            "empty_with_detections": float((empty["n_det"] > 0).mean()) if len(empty) else float("nan"),
            "median_ms": stats["median_ms"],
            "p95_ms": stats["p95_ms"],
            "fps": stats["fps"],
        })
        rows.append(row)
    return pd.DataFrame(rows)


# ==============================================================================
# GPU memory
# ==============================================================================

def reset_peak_memory(device=None) -> None:
    """Start a new peak-memory window on a CUDA device (no-op elsewhere)."""
    import torch

    if device is not None and str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_mb(device=None) -> Optional[float]:
    """Peak memory PyTorch allocated on the device since reset_peak_memory, in MB.

    CUDA reports a true peak. MPS has no peak counter, so this is the memory the Metal driver
    holds right now (a lower bound on the peak). None on the CPU.
    """
    import torch

    if device is None:
        return None
    kind = str(device)
    if kind.startswith("cuda") and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated(device) / 2**20
    if kind.startswith("mps") and hasattr(torch, "mps") and torch.backends.mps.is_available():
        return torch.mps.driver_allocated_memory() / 2**20
    return None
