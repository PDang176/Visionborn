"""Scoring for the benchmark: Top-k accuracy, confidence calibration, confidence thresholds,
accuracy per corruption, detector matching, bootstrap error bars, latency and GPU memory.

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

import functools
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from src.utils.timer import latency_stats

MATCH_IOU = 0.5  # polygon IoU for a detection to count as finding a labelled card
BOOTSTRAP_SAMPLES = 1000  # resamples behind every *_lo / *_hi error bar
CI_LEVEL = 0.95           # error bars cover the middle 95% of resampled results


# ==============================================================================
# Error bars
# ==============================================================================

def bootstrap_ci(stat: Callable[[np.ndarray], object], n: int,
                 clusters: Optional[Sequence] = None, n_boot: int = BOOTSTRAP_SAMPLES,
                 level: float = CI_LEVEL, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Percentile bootstrap: (lo, hi) of stat over n_boot resamples of the n rows.

    stat gets an array of row indices (with repeats) and returns a number or a 1-D array.
    clusters: one label per row; whole clusters are resampled together, for rows that aren't
    independent (e.g. every card of one scene). The seed is fixed, so tables are reproducible.
    """
    if n == 0:
        return np.array(np.nan), np.array(np.nan)
    rng = np.random.default_rng(seed)
    if clusters is None:
        draws = (rng.integers(0, n, n) for _ in range(n_boot))
    else:
        labels = pd.Series(np.asarray(clusters))
        groups = [np.asarray(ix) for ix in labels.groupby(labels, sort=False).indices.values()]
        k = len(groups)
        draws = (np.concatenate([groups[g] for g in rng.integers(0, k, k)]) for _ in range(n_boot))
    values = np.array([np.asarray(stat(ix), dtype=np.float64) for ix in draws])
    tail = (1 - level) / 2 * 100
    with np.errstate(invalid="ignore"):
        lo, hi = np.nanpercentile(values, [tail, 100 - tail], axis=0)
    return lo, hi


def mean_ci(values: np.ndarray, clusters: Optional[Sequence] = None) -> Tuple[float, float]:
    """Error bar of the mean of `values` (e.g. 0/1 correct flags)."""
    values = np.asarray(values, dtype=np.float64)
    lo, hi = bootstrap_ci(lambda ix: values[ix].mean(), len(values), clusters)
    return float(lo), float(hi)


def ratio_ci(num: np.ndarray, den: np.ndarray) -> Tuple[float, float]:
    """Error bar of sum(num) / sum(den) over rows (e.g. matched / labelled cards per frame)."""
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)

    def stat(ix: np.ndarray) -> float:
        d = den[ix].sum()
        return num[ix].sum() / d if d else np.nan

    lo, hi = bootstrap_ci(stat, len(num))
    return float(lo), float(hi)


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
                           latency_column: str = "identify_ms",
                           ci: bool = False, cluster: Optional[str] = None) -> pd.DataFrame:
    """One row per group: Top-k accuracy by id and by name, confidence calibration and latency.

    Rows without a true card (detections that matched no labelled card) are left out of
    accuracy; they are negatives and only feed `fp_confident`, the share of them an identifier
    wrongly calls confident. With a `shortlist_rank` column (sift / orb in shortlist mode),
    `shortlist_recall` is the share of labelled rows whose true card made the shortlist.

    ci adds bootstrap error bars: top1_lo / top1_hi, top5_lo / top5_hi (with 5 in top_k) and
    name_top1_lo / name_top1_hi. cluster
    names a column whose rows are resampled together (e.g. "sample" = the scene, for pipelines).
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
        if ci:
            groups = labelled[cluster].to_numpy() if cluster else None
            row["top1_lo"], row["top1_hi"] = mean_ci((ranks == 0).to_numpy(), groups)
            if 5 in top_k:
                row["top5_lo"], row["top5_hi"] = mean_ci(((ranks >= 0) & (ranks < 5)).to_numpy(), groups)
            row["name_top1_lo"], row["name_top1_hi"] = mean_ci((names == 0).to_numpy(), groups)
        if "shortlist_rank" in labelled and labelled["shortlist_rank"].notna().any():
            shortlisted = pd.to_numeric(labelled["shortlist_rank"], errors="coerce").fillna(-1) >= 0
            row["shortlist_recall"] = float(shortlisted.mean())
            # Wrong Top-1s, split by where the true card was lost
            row["miss_not_shortlisted"] = float(((ranks != 0) & ~shortlisted).mean())
            row["miss_after_shortlist"] = float(((ranks != 0) & shortlisted).mean())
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
# Per corruption (03c crops each carry a random mix of corruptions)
# ==============================================================================

NO_CORRUPTION = "(none)"  # corruption-table row for crops that drew no corruption at all


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def logistic_fit(X: np.ndarray, y: np.ndarray, ridge: float = 1e-3,
                 max_iter: int = 100, tol: float = 1e-8) -> np.ndarray:
    """Logistic regression coefficients by Newton's method (column 0 of X is the intercept).

    A small L2 penalty on the non-intercept coefficients keeps the fit finite when a flag
    perfectly separates right from wrong (e.g. a rare corruption whose few crops all pass).
    """
    X, y = np.asarray(X, np.float64), np.asarray(y, np.float64)
    beta = np.zeros(X.shape[1])
    penalty = np.full(X.shape[1], ridge)
    penalty[0] = 0.0
    for _ in range(max_iter):
        p = _sigmoid(X @ beta)
        grad = X.T @ (y - p) - penalty * beta
        hess = (X * (p * (1 - p))[:, None]).T @ X + np.diag(penalty)
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    return beta


def _adjusted_effects(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Average change in P(right) when each flag (X columns 1..) is switched on vs. off."""
    out = np.empty(X.shape[1] - 1)
    for j in range(1, X.shape[1]):
        on, off = X.copy(), X.copy()
        on[:, j], off[:, j] = 1.0, 0.0
        out[j - 1] = (_sigmoid(on @ beta) - _sigmoid(off @ beta)).mean()
    return out


def _refit_effects(X: np.ndarray, y: np.ndarray, ix: np.ndarray) -> np.ndarray:
    """_adjusted_effects refitted on resampled rows ix (one bootstrap draw)."""
    return _adjusted_effects(X[ix], logistic_fit(X[ix], y[ix]))


def corruption_summary(cards: pd.DataFrame, group_by: Sequence[str] = ("identifier",),
                       corruption_column: str = "corruptions") -> pd.DataFrame:
    """Top-1 (by id) per corruption, raw and adjusted for the other corruptions on the crop.

    `cards` holds labelled identifier rows plus `corruption_column`: each crop's corruptions
    joined with "+" (03c's labels.csv), empty for a clean crop. Per group and corruption:

      * n_with / top1_with, n_without / top1_without: crops that have / lack the corruption.
        raw_diff = top1_with - top1_without; confounded, since crops carry several at once.
      * adjusted_effect: one logistic regression of Top-1 on every corruption flag, so each
        corruption is held apart from the others. The average change in Top-1 probability
        across all crops when that flag is switched on vs. off (e.g. -0.12 = 12 points worse).
      * odds_ratio: exp(coefficient); below 1 means the corruption hurts.

    A NO_CORRUPTION row gives Top-1 on clean crops (n_with = how many drew nothing).
    """
    labelled = cards[cards["true_id"].notna()]
    rows: List[Dict[str, object]] = []
    for key, group in labelled.groupby(list(group_by), dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        sets = [frozenset(c for c in str(v).split("+") if c) if isinstance(v, str) else frozenset()
                for v in group[corruption_column]]
        kinds = sorted(set().union(*sets)) if sets else []
        correct = (_rank_column(group, "rank") == 0).to_numpy()
        names = (_rank_column(group, "name_rank") == 0).to_numpy()
        flags = np.array([[k in s for k in kinds] for s in sets], dtype=np.float64).reshape(len(sets), len(kinds))
        X = np.column_stack([np.ones(len(sets)), flags])
        beta = logistic_fit(X, correct) if len(sets) else np.zeros(1)

        effect_lo, effect_hi = (bootstrap_ci(functools.partial(_refit_effects, X, correct), len(sets))
                                if kinds and len(sets)
                                else (np.full(len(kinds), np.nan), np.full(len(kinds), np.nan)))

        base = dict(zip(group_by, key))
        clean = np.array([not s for s in sets], dtype=bool)
        rows.append({**base, "corruption": NO_CORRUPTION, "n_with": int(clean.sum()),
                     "top1_with": float(correct[clean].mean()) if clean.any() else float("nan"),
                     "name_top1_with": float(names[clean].mean()) if clean.any() else float("nan")})
        for j, kind in enumerate(kinds):
            has = flags[:, j].astype(bool)
            on, off = X.copy(), X.copy()
            on[:, j + 1], off[:, j + 1] = 1.0, 0.0
            top1_with = float(correct[has].mean()) if has.any() else float("nan")
            top1_without = float(correct[~has].mean()) if (~has).any() else float("nan")
            rows.append({**base, "corruption": kind,
                         "n_with": int(has.sum()), "n_without": int((~has).sum()),
                         "top1_with": top1_with, "top1_without": top1_without,
                         "raw_diff": top1_with - top1_without,
                         "adjusted_effect": float((_sigmoid(on @ beta) - _sigmoid(off @ beta)).mean()),
                         "adjusted_effect_lo": float(effect_lo[j]),
                         "adjusted_effect_hi": float(effect_hi[j]),
                         "odds_ratio": float(np.exp(beta[j + 1])),
                         "name_top1_with": float(names[has].mean()) if has.any() else float("nan"),
                         "name_top1_without": float(names[~has].mean()) if (~has).any() else float("nan")})
    cols = list(group_by) + ["corruption", "n_with", "n_without", "top1_with", "top1_without",
                             "raw_diff", "adjusted_effect", "adjusted_effect_lo",
                             "adjusted_effect_hi", "odds_ratio", "name_top1_with",
                             "name_top1_without"]
    return pd.DataFrame(rows, columns=cols).astype({"n_with": "Int64", "n_without": "Int64"})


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


def card_height_px(quad: np.ndarray) -> float:
    """A labelled card's height in the frame (px): the mean of its two long edges.

    quad is the card's outline; the long edges are taken whatever the corner order, so a card
    lying sideways still reports its printed height."""
    q = np.asarray(quad, np.float32).reshape(4, 2)
    edges = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)  # 0-1, 1-2, 2-3, 3-0
    pair_a, pair_b = (edges[0] + edges[2]) / 2, (edges[1] + edges[3]) / 2
    return float(max(pair_a, pair_b))


def crop_rotation(crop_quad: np.ndarray, printed_quad: np.ndarray) -> int:
    """How a detector's crop is turned relative to the printed card, in clockwise quarter turns.

    crop_quad: the frame corners that map to the crop's [TL, TR, BR, BL] (DetectedCard.quad_points).
    printed_quad: the labelled card's corners as printed, [TL, TR, BR, BL] (02b's scene manifest).
    0 = upright; 2 = upside down; 1 / 3 = a quarter turn. The crop's top-left corner is matched
    to the nearest printed corner.
    """
    crop_tl = np.asarray(crop_quad, np.float32).reshape(4, 2)[0]
    printed = np.asarray(printed_quad, np.float32).reshape(4, 2)
    return int(np.argmin(np.linalg.norm(printed - crop_tl, axis=1)))


def _band_label(lo: Optional[float], hi: Optional[float]) -> str:
    if lo is None:
        return f"lt{hi:g}"
    return f"ge{lo:g}" if hi is None else f"{lo:g}_{hi:g}"


def height_bands(edges: Sequence[float]) -> List[Tuple[str, Optional[float], Optional[float]]]:
    """(label, lo, hi) per card-height band from sorted edges: [150, 190, 300] gives
    lt150, 150_190, 190_300, ge300 (lo inclusive, hi exclusive)."""
    bounds = [None, *sorted(float(e) for e in edges), None]
    return [(_band_label(lo, hi), lo, hi) for lo, hi in zip(bounds[:-1], bounds[1:])]


def size_orientation_summary(cards: pd.DataFrame, edges: Sequence[float]) -> Dict[str, float]:
    """Pipeline accuracy split by card height in the frame and by crop orientation.

    cards: one pipeline's card rows, with card_height_px (every labelled card) and orientation
    (cards the detector found). Per height band: cards_<band> (labelled cards in it),
    found_<band> (of those, found and identified), e2e_top1_<band> (found and named right, over
    the band's labelled cards) and found_top1_<band> (named right, over the found ones).
    Orientation, over found cards: upright_share, and Top-1 on upright and on turned crops.
    """
    out: Dict[str, float] = {}
    labelled = cards[cards["true_id"].notna()]
    if "card_height_px" not in labelled or labelled["card_height_px"].isna().all():
        return out
    height = pd.to_numeric(labelled["card_height_px"], errors="coerce")
    right = _rank_column(labelled, "rank") == 0
    found = labelled["matched"].fillna(False).astype(bool)
    for label, lo, hi in height_bands(edges):
        band = height.notna()
        if lo is not None:
            band &= height >= lo
        if hi is not None:
            band &= height < hi
        n, n_found = int(band.sum()), int((band & found).sum())
        out[f"cards_{label}"] = n
        out[f"found_{label}"] = n_found
        out[f"e2e_top1_{label}"] = float((band & right).sum() / n) if n else float("nan")
        out[f"found_top1_{label}"] = float((band & found & right).sum() / n_found) if n_found else float("nan")
    if "orientation" in labelled and labelled["orientation"].notna().any():
        turns = pd.to_numeric(labelled["orientation"], errors="coerce")
        known = found & turns.notna()
        upright, turned = known & (turns == 0), known & (turns != 0)
        out["found_upright"] = int(upright.sum())
        out["found_turned"] = int(turned.sum())
        out["upright_share"] = float(upright.sum() / known.sum()) if known.any() else float("nan")
        out["found_top1_upright"] = float((upright & right).sum() / upright.sum()) if upright.any() else float("nan")
        out["found_top1_turned"] = float((turned & right).sum() / turned.sum()) if turned.any() else float("nan")
    return out


def detection_summary(frames: pd.DataFrame, cards: pd.DataFrame,
                      group_by: Sequence[str] = ("detector",), ci: bool = False) -> pd.DataFrame:
    """One row per group: precision, recall, mean IoU of found cards, false detections on
    card-free scenes, and detector latency per frame. ci adds bootstrap error bars on precision
    and recall, resampling whole frames."""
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
        if ci:
            row["precision_lo"], row["precision_hi"] = ratio_ci(group["n_matched"], group["n_det"])
            row["recall_lo"], row["recall_hi"] = ratio_ci(group["n_matched"], group["n_gt"])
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
