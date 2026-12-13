"""Charts from a finished scripts/04a_run_benchmark.py run (and the newest 04b run).

    python scripts/05_generate_plots.py                         # the newest 04a run
    python scripts/05_generate_plots.py --run-name full_1208
    python scripts/05_generate_plots.py --format svg --dpi 200

Reads results/summary_tables/<run>/ (and, for the distribution charts, results/raw_logs/<run>/)
and writes results/figures/<run>/. Where a summary has error bars (*_lo / *_hi, 95% bootstrap
ranges), the charts draw them.

From 04a_run_benchmark.py:
    identifier_accuracy_vs_latency   Top-1 on the corrupted crops vs warm median ms per card
                                     (log scale), GPU and CPU runs marked, 30 fps budget line
    identifier_latency_spread        per-card identify ms: box = quartiles, whiskers = p5-p95
    identifier_top1_vs_top5          Top-1 and Top-5 per identifier: how often the right card is
                                     the answer vs among the first five
    sweeps_top1                      Top-1 at every corruption level, one panel per corruption
    sweeps_top5                      the same for Top-5
    corruption_effects               heatmap: how much each 03c corruption changes each
                                     identifier's Top-1, adjusted for the crop's other ones
    exhaustive_vs_shortlist          sift / orb shortlist vs exhaustive Top-1 on the same crops
    shortlist_misses                 sift / orb: right, wrong though shortlisted, never shortlisted
    pipeline_accuracy                detector recall, Top-1 on found cards, end-to-end Top-1
    pipeline_accuracy_by_size        Top-1 on found cards per card-height band, one panel per
                                     detector, each band labelled with the cards scanned
    pipeline_accuracy_by_orientation Top-1 on found cards, upright vs turned (upside-down) crops
    pipeline_latency_breakdown       median detect + identify ms per frame, total median / p95
    pipeline_latency_vs_cards        median frame ms against the number of cards detected
    startup                          load + cold first call per model (warm process)

From 04b_measure_startup.py (this run's folder if it holds startup_cold_summary.csv, else the
newest folder that does):
    startup_cold                     process start -> first result, split into stages, per model
    memory_cold                      RAM each model adds, and its peak GPU memory

Each chart's numbers are in the summary CSV it is drawn from, which doubles as its table view.
A chart whose input is missing (e.g. a run without sweeps) is skipped with a note.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import (  # noqa: E402
    FuncFormatter,
    LogLocator,
    MaxNLocator,
    NullFormatter,
    PercentFormatter,
)

# Make `src` importable when run as a script from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import get_config  # noqa: E402

# ----------------------------------------------------------------------------------------------
# Style: categorical slots in fixed order (validated: adjacent CVD dE >= 11.8, normal >= 20.5 on
# white). Slots 2-5 sit below 3:1 contrast on white, so every chart that uses them also carries
# markers / direct labels, and the summary CSVs are the table view.
# ----------------------------------------------------------------------------------------------
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
MARKERS = ["o", "s", "D", "^", "v", "P", "X", "*"]

# Fixed identity -> slot, so an identifier keeps its colour in every chart and every run
IDENTIFIER_ORDER = ["sift", "orb", "dinov3", "radio", "ocr", "phash"]
DEVICE_COLOR = {"cuda": SERIES[0], "mps": SERIES[0], "cpu": SERIES[1]}
DEVICE_LABEL = {"cuda": "GPU", "mps": "GPU", "cpu": "CPU"}
FRAME_BUDGET_MS = 1000 / 30
# Diverging: red = hurts Top-1, blue = helps, neutral gray at zero (equal arms, symmetric scale)
DIVERGING = LinearSegmentedColormap.from_list("effect", ["#ec4647", "#efefef", "#2370cd"])

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_2,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "font.size": 9,
    "lines.linewidth": 2,
    "savefig.bbox": "tight",
    "savefig.facecolor": SURFACE,
})


def identifier_color(name: str) -> str:
    base = name.removesuffix("_cpu")
    return SERIES[IDENTIFIER_ORDER.index(base) % len(SERIES)] if base in IDENTIFIER_ORDER else TEXT_2


def identifier_marker(name: str) -> str:
    base = name.removesuffix("_cpu")
    return MARKERS[IDENTIFIER_ORDER.index(base) % len(MARKERS)] if base in IDENTIFIER_ORDER else "o"


def ms_formatter(value: float, _pos=None) -> str:
    if value >= 1000:
        return f"{value / 1000:g} s"
    return f"{value:g} ms"


def pipeline_label(detector: str, identifier) -> str:
    return f"{detector} + {identifier}" if isinstance(identifier, str) and identifier else f"{detector} alone"


def subtitle(fig: plt.Figure, text: str, y: float = -0.02) -> None:
    fig.text(0.0, y, text, ha="left", va="top", fontsize=7.5, color=TEXT_2, wrap=True)


def points(value: float) -> str:
    """A share as signed points, without a "-0" for tiny negatives."""
    rounded = round(value * 100)
    return f"{rounded:+d}" if rounded else "0"


def error_extent(df: pd.DataFrame, col: str) -> Optional[np.ndarray]:
    """[[below], [above]] distances from df[col] to its 95% range, or None without one."""
    lo, hi = f"{col}_lo", f"{col}_hi"
    if lo not in df or hi not in df or df[lo].isna().all():
        return None
    v = df[col].to_numpy(float)
    return np.vstack([np.clip(v - df[lo].to_numpy(float), 0, None),
                      np.clip(df[hi].to_numpy(float) - v, 0, None)])


def base_identifiers(names) -> List[str]:
    """Identifiers without their *_cpu / *_exhaustive twins (same model), in fixed order."""
    names = [n for n in dict.fromkeys(names) if not str(n).endswith(("_cpu", "_exhaustive"))]
    return [n for n in IDENTIFIER_ORDER if n in names] + sorted(set(names) - set(IDENTIFIER_ORDER))


# ----------------------------------------------------------------------------------------------
# Charts. Each takes (tables dir, raw logs dir, run info) and returns a figure, or None to skip.
# ----------------------------------------------------------------------------------------------

def plot_accuracy_vs_latency(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    df = read_csv(tables / "identifiers.csv")
    if df is None:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.axvline(FRAME_BUDGET_MS, color=TEXT_2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(FRAME_BUDGET_MS * 1.05, 0.02, "33 ms\n(one 30 fps frame)", transform=ax.get_xaxis_transform(),
            fontsize=7.5, color=TEXT_2, va="bottom")

    yerr = error_extent(df, "top1")
    if yerr is not None:
        ax.errorbar(df["median_ms"], df["top1"], yerr=yerr, fmt="none", ecolor=TEXT_2,
                    elinewidth=1, capsize=0, zorder=2)
    for _, r in df.iterrows():
        dev = str(r["device"])
        ax.scatter(r["median_ms"], r["top1"], s=64, color=DEVICE_COLOR.get(dev, TEXT_2),
                   edgecolor=SURFACE, linewidth=2, zorder=3)
    # Direct labels; GPU/CPU twins share Top-1, so place the CPU label below
    for _, r in df.iterrows():
        below = str(r["identifier"]).endswith("_cpu")
        ax.annotate(r["identifier"], (r["median_ms"], r["top1"]), xytext=(0, -12 if below else 8),
                    textcoords="offset points", ha="center", fontsize=8, color=TEXT)

    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(ms_formatter))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    lo = max(0.0, np.floor(df["top1"].min() * 10) / 10 - 0.05)
    ax.set_ylim(lo, 1.0)
    ax.set_xlim(df["median_ms"].min() / 2, df["median_ms"].max() * 2)
    ax.set_xlabel("Warm median identify time per card (log scale)")
    ax.set_ylabel("Top-1 accuracy (exact printing)")
    ax.set_title("Identifiers: accuracy vs latency on the corrupted crops")
    devices = sorted({DEVICE_LABEL.get(str(d), str(d)) for d in df["device"]})
    handles = [Line2D([], [], ls="", marker="o", ms=8, color=DEVICE_COLOR["cuda" if d == "GPU" else "cpu"],
                      label=d) for d in devices]
    ax.legend(handles=handles, loc="lower right")
    n = int(df["n"].max())
    bars = " Vertical lines: 95% range of Top-1." if yerr is not None else ""
    subtitle(fig, f"Up to {n:,} crops per identifier (the *_exhaustive baselines get fewer). "
                  f"Up and to the left is better.{bars} {hardware_note(info)}")
    return fig


def plot_latency_spread(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    files = sorted(raw.glob("corrupted_cards__*.cards.csv"))
    data: Dict[str, np.ndarray] = {}
    for f in files:
        name = f.name.split("__", 1)[1].removesuffix(".cards.csv")
        ms = pd.read_csv(f, usecols=["identify_ms"])["identify_ms"].dropna().to_numpy()
        if len(ms):
            data[name] = ms
    if not data:
        print("  (no raw corrupted_cards logs; skipping identifier_latency_spread)")
        return None
    names = sorted(data, key=lambda k: np.median(data[k]))
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(names) + 1.2))
    ax.axvline(FRAME_BUDGET_MS, color=TEXT_2, lw=1, ls=(0, (4, 3)), zorder=1)
    bp = ax.boxplot([data[n] for n in names], orientation="horizontal", whis=(5, 95), showfliers=False, widths=0.55,
                    patch_artist=True, medianprops=dict(color=TEXT, lw=2),
                    whiskerprops=dict(color=TEXT_2, lw=1), capprops=dict(color=TEXT_2, lw=1))
    for patch, n in zip(bp["boxes"], names):
        patch.set_facecolor(identifier_color(n))
        patch.set_edgecolor(SURFACE)
        patch.set_alpha(0.9)
    for i, n in enumerate(names, start=1):
        med, p95 = np.median(data[n]), np.percentile(data[n], 95)
        ax.text(p95 * 1.12, i, f"{ms_formatter(round(med, 1 if med < 10 else 0))} median",
                va="center", fontsize=7.5, color=TEXT_2,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1), zorder=4)
    ax.set_yticks(range(1, len(names) + 1), names, color=TEXT)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(ms_formatter))
    ax.set_xlim(right=max(np.percentile(v, 95) for v in data.values()) * 4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Identify time per card (log scale)")
    ax.set_title("Identifiers: per-card latency spread")
    subtitle(fig, "Box = 25th-75th percentile, line = median, whiskers = 5th-95th percentile. "
                  f"Dashed line = 33 ms (30 fps). {hardware_note(info)}")
    return fig


def plot_sweeps(tables: Path, raw: Path, info: dict, metric: str = "top1") -> Optional[plt.Figure]:
    df = read_csv(tables / "sweeps.csv")
    if df is None or df.empty:
        return None
    if metric not in df:
        print(f"  (sweeps.csv has no {metric}; skipping sweeps_{metric})")
        return None
    label = "Top-1" if metric == "top1" else "Top-5"
    corruptions = [c for c in ["blur", "tilt", "glare", "occlusion"] if c in set(df["corruption"])]
    corruptions += sorted(set(df["corruption"]) - set(corruptions))
    idents = [i for i in IDENTIFIER_ORDER if i in set(df["identifier"])]
    idents += sorted(set(df["identifier"]) - set(idents))
    x_labels = {"blur": "Gaussian blur kernel (px)", "tilt": "Perspective tilt (degrees)",
                "glare": "Glare opacity", "occlusion": "Share of card covered"}

    cols = 2 if len(corruptions) > 1 else 1
    rows = int(np.ceil(len(corruptions) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(8.5, 3.1 * rows + 0.4), sharey=True, squeeze=False)
    for ax, corr in zip(axes.flat, corruptions):
        sub = df[df["corruption"] == corr]
        for ident in idents:
            s = sub[sub["identifier"] == ident].sort_values("level")
            if s.empty:
                continue
            if f"{metric}_lo" in s and s[f"{metric}_lo"].notna().any():
                ax.fill_between(s["level"], s[f"{metric}_lo"], s[f"{metric}_hi"],
                                color=identifier_color(ident), alpha=0.15, lw=0)
            ax.plot(s["level"], s[metric], color=identifier_color(ident), marker=identifier_marker(ident),
                    ms=6, mec=SURFACE, mew=1.5, label=ident)
        ax.set_title(corr.capitalize())
        ax.set_xlabel(x_labels.get(corr, "Level"))
        levels = sorted(sub["level"].unique())
        ax.set_xticks(levels)
        if corr == "occlusion":
            ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        else:
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    for ax in axes.flat[len(corruptions):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(f"{label} accuracy")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[0, 0].set_ylim(0, 1.0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(f"Identifiers: {label} as each corruption gets stronger", x=0.0, ha="left", y=1.0,
                 fontsize=12, fontweight="bold", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.legend(handles, labels, loc="upper left", ncol=len(labels), bbox_to_anchor=(0.0, 0.97))
    n = int(df["n"].max())
    bands = " Shaded bands: 95% range." if f"{metric}_lo" in df else ""
    top5 = " Top-5: the right card is among the first five answers." if metric == "top5" else ""
    subtitle(fig, f"{n:,} crops per point; level 0 is the plain corrupted-crop run.{bands}{top5} "
                  f"Exact numbers: sweeps_{metric}.csv.")
    return fig


def plot_sweeps_top5(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    return plot_sweeps(tables, raw, info, metric="top5")


def plot_top1_vs_top5(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    df = read_csv(tables / "identifiers.csv")
    if df is None or "top5" not in df:
        return None
    # One row per model: the *_cpu twins score the same, the *_exhaustive ones saw fewer crops
    df = df[df["identifier"].isin(base_identifiers(df["identifier"]))]
    df = df.sort_values("top1", ascending=False).reset_index(drop=True)
    y = np.arange(len(df))
    h = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(df) + 1.4))
    for k, (col, lab) in enumerate([("top1", "Top-1 (the answer is right)"),
                                    ("top5", "Top-5 (right card among the first five)")]):
        offs = (k - 0.5) * (h + 0.04)
        ax.barh(y + offs, df[col], height=h, color=SERIES[k], edgecolor=SURFACE, linewidth=2, label=lab)
        xerr = error_extent(df, col)
        if xerr is not None:
            ax.errorbar(df[col], y + offs, xerr=xerr, fmt="none", ecolor=TEXT, elinewidth=1, capsize=0)
        ends = df[col].to_numpy(float) + (xerr[1] if xerr is not None else 0)
        for yi, v, end in zip(y + offs, df[col], ends):
            ax.text(end + 0.01, yi, f"{v:.1%}", va="center", fontsize=7, color=TEXT_2)
    ax.set_yticks(y, df["identifier"], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.2)
    ax.set_title("Identifiers: Top-1 vs Top-5 on the corrupted crops", pad=22)
    bars = " Black lines: 95% range." if error_extent(df, "top5") is not None else ""
    subtitle(fig, f"{int(df['n'].max()):,} crops per identifier, exact printing. The gap is how often the "
                  f"right card was a close runner-up, e.g. a pick list could recover it.{bars} "
                  "Numbers: identifiers.csv.")
    return fig


def plot_corruption_effects(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    df = read_csv(tables / "corruptions.csv")
    if df is None or df.empty:
        return None
    df = df[df["corruption"] != "(none)"]
    idents = base_identifiers(df["identifier"])
    df = df[df["identifier"].isin(idents)]
    grid = df.pivot(index="identifier", columns="corruption", values="adjusted_effect").reindex(idents)
    grid = grid[grid.mean().sort_values().index]  # most damaging corruption first
    has_ci = "adjusted_effect_lo" in df and df["adjusted_effect_lo"].notna().any()
    if has_ci:
        lo = df.pivot(index="identifier", columns="corruption", values="adjusted_effect_lo").reindex(
            index=grid.index, columns=grid.columns)
        hi = df.pivot(index="identifier", columns="corruption", values="adjusted_effect_hi").reindex(
            index=grid.index, columns=grid.columns)
    limit = float(np.nanmax(np.abs(grid.to_numpy()))) or 0.01

    fig, ax = plt.subplots(figsize=(0.75 * grid.shape[1] + 2.4, 0.5 * grid.shape[0] + 1.6))
    mesh = ax.pcolormesh(grid.to_numpy(), cmap=DIVERGING, vmin=-limit, vmax=limit,
                         edgecolors=SURFACE, linewidth=2)
    for i, ident in enumerate(grid.index):
        for j, corr in enumerate(grid.columns):
            v = grid.loc[ident, corr]
            if pd.isna(v):
                continue
            clear = has_ci and (lo.loc[ident, corr] > 0 or hi.loc[ident, corr] < 0)
            ax.text(j + 0.5, i + 0.5, points(v), ha="center", va="center", fontsize=7.5,
                    color=TEXT if clear or not has_ci else TEXT_2,
                    fontweight="bold" if clear else "normal")
    ax.set_xticks(np.arange(grid.shape[1]) + 0.5, [c.replace("_", " ") for c in grid.columns],
                  rotation=35, ha="right")
    ax.set_yticks(np.arange(grid.shape[0]) + 0.5, grid.index, color=TEXT)
    ax.invert_yaxis()
    ax.grid(False)
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    bar = fig.colorbar(mesh, ax=ax, fraction=0.04, pad=0.02)
    bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: points(v)))
    bar.set_label("Change in Top-1 (points)", color=TEXT_2)
    bar.outline.set_visible(False)
    ax.set_title("Identifiers: what each corruption costs, on the mixed 03c crops")
    note = " Bold = the 95% range excludes zero (a real effect); gray = could be noise." if has_ci else ""
    subtitle(fig, "Each crop carries several corruptions at once; a logistic regression holds the others "
                  f"apart. Red hurts, blue helps.{note} Numbers: corruptions.csv.", y=-0.12)
    return fig


def plot_exhaustive(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    df = read_csv(tables / "exhaustive.csv", quiet=True)
    if df is None or df.empty:
        print("  (exhaustive.csv not found; skipping exhaustive_vs_shortlist)")
        return None
    df = df.reset_index(drop=True)
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(7.5, 0.8 * len(df) + 1.4))
    for yi, r in df.iterrows():
        ax.plot([r["shortlist_top1"], r["exhaustive_top1"]], [yi, yi], color=GRID, lw=3, zorder=1)
    ax.scatter(df["shortlist_top1"], y, s=80, color=SERIES[0], edgecolor=SURFACE, linewidth=2,
               zorder=3, label="Shortlist (10 cards checked)")
    ax.scatter(df["exhaustive_top1"], y, s=80, color=SERIES[1], marker="s", edgecolor=SURFACE,
               linewidth=2, zorder=3, label="Exhaustive (every card checked)")
    for yi, r in df.iterrows():
        diff = f"{r['top1_diff'] * 100:+.0f} pts"
        if "top1_diff_lo" in r and pd.notna(r.get("top1_diff_lo")):
            diff += f" [{r['top1_diff_lo'] * 100:+.0f}, {r['top1_diff_hi'] * 100:+.0f}]"
        ax.text(1.01, yi, f"{diff} · shortlist {r['speedup']:.0f}x faster", va="center",
                fontsize=7.5, color=TEXT_2, transform=ax.get_yaxis_transform())
    ax.set_yticks(y, df["identifier"], color=TEXT)
    ax.invert_yaxis()
    ax.set_ylim(len(df) - 0.4, -0.6)
    low = float(min(df["shortlist_top1"].min(), df["exhaustive_top1"].min()))
    ax.set_xlim(max(0.0, np.floor(low * 10) / 10 - 0.05), 1.0)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.2)
    ax.set_xlabel("Top-1 accuracy (exact printing), same crops for both")
    ax.set_title("sift / orb: what the shortlist costs in accuracy", pad=22)
    subtitle(fig, f"{int(df['n'].max()):,} crops each. Brackets: 95% range of the difference (paired, "
                  "same crops). A range that includes 0 means no measurable loss. Numbers: exhaustive.csv.")
    return fig


def plot_shortlist_misses(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    df = read_csv(tables / "identifiers.csv")
    if df is None or "shortlist_recall" not in df or df["shortlist_recall"].isna().all():
        print("  (no shortlist_recall in identifiers.csv; skipping shortlist_misses)")
        return None
    df = df[df["shortlist_recall"].notna()].reset_index(drop=True)
    parts = [("top1", "Top-1 right"),
             ("miss_after_shortlist", "Wrong: true card shortlisted, RANSAC picked another"),
             ("miss_not_shortlisted", "Wrong: true card never shortlisted")]
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(df) + 1.6))
    left = np.zeros(len(df))
    for k, (col, lab) in enumerate(parts):
        vals = df[col].to_numpy(float)
        ax.barh(y, vals, left=left, height=0.55, color=SERIES[k], edgecolor=SURFACE, linewidth=2, label=lab)
        for yi, (l, v) in enumerate(zip(left, vals)):
            if v >= 0.04:
                ax.text(l + v / 2, yi, f"{v:.0%}", ha="center", va="center", fontsize=7.5, color=TEXT)
        left += vals
    ax.set_yticks(y, df["identifier"], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=1, borderaxespad=0.2)
    ax.set_title("sift / orb: where the misses happen", pad=52)
    subtitle(fig, "Plain 03c crops. A miss the shortlist caused needs a bigger shortlist "
                  "(shortlist_size, index_nprobe); one RANSAC caused needs a better match check. "
                  "Numbers: identifiers.csv.")
    return fig


def _pipelines(tables: Path) -> Optional[pd.DataFrame]:
    df = read_csv(tables / "pipelines.csv")
    if df is None:
        return None
    det = read_csv(tables / "detectors.csv", quiet=True)
    if det is not None:  # detector-alone rows, so the breakdown shows the detector's own cost
        alone = pd.DataFrame({"detector": det["detector"], "identifier": None, "recall": det["recall"],
                              "detect_median_ms": det["median_ms"], "identify_median_ms_frame": 0.0,
                              "total_median_ms": det["median_ms"], "total_p95_ms": det["p95_ms"]})
        df = pd.concat([alone, df], ignore_index=True)
    df["label"] = [pipeline_label(d, i) for d, i in zip(df["detector"], df["identifier"])]
    return df


def _height_bands(df: pd.DataFrame) -> List[Tuple[str, str]]:
    """(column suffix, axis label) for every card-height band pipelines.csv has, smallest first."""
    out = []
    for col in df.columns:
        if not col.startswith("cards_"):
            continue
        band = col[len("cards_"):]
        if band.startswith("lt"):
            label, key = f"<{band[2:]}", float(band[2:]) - 1e6
        elif band.startswith("ge"):
            label, key = f"{band[2:]}+", float(band[2:]) + 1e6
        else:
            lo, hi = band.split("_")
            label, key = f"{lo}\u2013{hi}", float(lo)
        out.append((key, band, label))
    return [(b, lab) for _, b, lab in sorted(out)]


def _bar_labels(ax, xs, vals, fontsize=6.5):
    for x, v in zip(xs, vals):
        if v == v:
            ax.text(x, v + 0.015, f"{v:.0%}", ha="center", va="bottom", fontsize=fontsize, color=TEXT_2)


def plot_pipeline_accuracy(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    df = read_csv(tables / "pipelines.csv")
    if df is None:
        return None
    df = df.assign(label=[pipeline_label(d, i) for d, i in zip(df["detector"], df["identifier"])])
    df = df.sort_values(["detector", "e2e_top1"], ascending=[False, False]).reset_index(drop=True)
    metrics = [("recall", "Detector recall"), ("found_top1", "Top-1 on found cards"),
               ("e2e_top1", "End-to-end Top-1 (found and named)")]
    y = np.arange(len(df))
    h = 0.26
    fig, ax = plt.subplots(figsize=(7.5, 0.75 * len(df) + 1.3))
    for k, (col, lab) in enumerate(metrics):
        offs = (k - 1) * (h + 0.02)
        ax.barh(y + offs, df[col], height=h, color=SERIES[k], edgecolor=SURFACE, linewidth=1, label=lab)
        xerr = error_extent(df, col)
        if xerr is not None:
            ax.errorbar(df[col], y + offs, xerr=xerr, fmt="none", ecolor=TEXT, elinewidth=1, capsize=0)
        ends = df[col].to_numpy(float) + (xerr[1] if xerr is not None else 0)
        for yi, v, end in zip(y + offs, df[col], ends):
            ax.text(end + 0.01, yi, f"{v:.0%}", va="center", fontsize=7, color=TEXT_2)
    ax.set_yticks(y, df["label"], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, borderaxespad=0.2)
    ax.set_title("Detector + identifier: accuracy on the test scenes", pad=24)
    frames = int(df["frames"].max())
    cards = int(df["cards"].max())
    bars = (" Black lines: 95% range (resampling whole scenes)."
            if error_extent(df, "e2e_top1") is not None else "")
    subtitle(fig, f"{frames:,} scenes, {cards:,} labelled cards. End-to-end Top-1 counts a missed card "
                  f"as wrong.{bars}")
    return fig


def _pipelines_with(tables: Path, col: str) -> Optional[pd.DataFrame]:
    """pipelines.csv with display labels, or None (with a note) if it lacks `col`."""
    df = read_csv(tables / "pipelines.csv")
    if df is None:
        return None
    if col not in df or df[col].isna().all():
        print(f"  (no {col} in pipelines.csv: a run from before these columns; skipping)")
        return None
    df = df.assign(label=[pipeline_label(d, i) for d, i in zip(df["detector"], df["identifier"])])
    return df.sort_values(["detector", "e2e_top1"], ascending=[False, False]).reset_index(drop=True)


def plot_pipeline_by_size(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    df = _pipelines_with(tables, "found_top1_lt150")
    if df is None:
        return None
    bands = _height_bands(df)
    detectors = list(dict.fromkeys(df["detector"]))
    idents = list(dict.fromkeys(df["identifier"]))
    palette = [SERIES[1], SERIES[0], SERIES[3], SERIES[4], SERIES[6]]
    color = {i: palette[k % len(palette)] for k, i in enumerate(idents)}
    fig, axes = plt.subplots(1, len(detectors), figsize=(5.2 * len(detectors), 4.6), sharey=True,
                             squeeze=False)
    for ax, det in zip(axes[0], detectors):
        sub = df[df["detector"] == det].reset_index(drop=True)
        x = np.arange(len(bands))
        w = 0.8 / max(len(sub), 1)
        for k, (_, r) in enumerate(sub.iterrows()):
            vals = [r[f"found_top1_{b}"] for b, _ in bands]
            xs = x + (k - (len(sub) - 1) / 2) * w
            ax.bar(xs, vals, width=w * 0.92, color=color[r["identifier"]], label=str(r["identifier"]))
            _bar_labels(ax, xs, vals, fontsize=6.5)
        scanned = [int(sub[f"found_{b}"].max()) for b, _ in bands]
        ax.set_xticks(x, [f"{lab}\nn = {n:,}" for (_, lab), n in zip(bands, scanned)], fontsize=8, color=TEXT)
        ax.set_xlabel("Card height in the frame (px)")
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.grid(axis="x", visible=False)
        ax.set_title(det, fontsize=10)
    axes[0][0].set_ylabel("Top-1 on found cards")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, 0.94), ncol=len(labels),
               frameon=False)
    fig.suptitle("Detector + identifier: Top-1 on found cards by card height", x=0.0, ha="left",
                 fontsize=11, fontweight="bold", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    subtitle(fig, "Card height: the labelled card's height in the frame. n = cards scanned (found and "
                  "identified) in each band; Top-1 is over those. Bands: benchmark.yaml "
                  "evaluation.card_height_bands_px. Numbers: pipelines.csv (found_top1_<band>, found_<band>).")
    return fig


def plot_pipeline_by_orientation(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    df = _pipelines_with(tables, "found_top1_turned")
    if df is None:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 0.62 * len(df) + 1.4))
    y = np.arange(len(df))
    h = 0.38
    for k, (c, n_col, lab, colr) in enumerate([
            ("found_top1_upright", "found_upright", "Upright crop", SERIES[2]),
            ("found_top1_turned", "found_turned", "Turned crop (almost all 180\u00b0)", SERIES[7])]):
        ys = y + (k - 0.5) * h
        ax.barh(ys, df[c], height=h * 0.92, color=colr, label=lab)
        for yi, v, n in zip(ys, df[c], df[n_col]):
            ax.text((v if v == v else 0) + 0.012, yi, f"{v:.0%}   n = {int(n):,}", va="center",
                    fontsize=7, color=TEXT_2)
    ax.set_yticks(y, df["label"], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.2)
    ax.set_title("Detector + identifier: Top-1 on found cards by crop orientation", pad=24)
    share = df.groupby("detector")["upright_share"].first()
    subtitle(fig, "How the detector's crop is turned against the printed card ("
                  + ", ".join(f"{d}: {v:.0%} upright" for d, v in share.items())
                  + "). n = found cards in each group. Numbers: pipelines.csv "
                    "(found_top1_upright / _turned, found_upright / _turned).")
    return fig


def plot_pipeline_latency(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    df = _pipelines(tables)
    if df is None:
        return None
    df = df.sort_values(["detector", "total_median_ms"], ascending=[False, True]).reset_index(drop=True)
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(df) + 1.3))
    ax.axvline(FRAME_BUDGET_MS, color=TEXT_2, lw=1, ls=(0, (4, 3)), zorder=1)
    det = df["detect_median_ms"].to_numpy(float)
    ide = df["identify_median_ms_frame"].fillna(0).to_numpy(float)
    ax.barh(y, det, height=0.6, color=SERIES[0], edgecolor=SURFACE, linewidth=2, label="Detect")
    ax.barh(y, ide, left=det, height=0.6, color=SERIES[1], edgecolor=SURFACE, linewidth=2,
            label="Identify (all cards in the frame)")
    for yi, (stack, tot, p95) in enumerate(zip(det + ide, df["total_median_ms"], df["total_p95_ms"])):
        ax.text(stack + 4, yi, f"{tot:.0f} ms median · {p95:.0f} ms p95", va="center", fontsize=7.5, color=TEXT_2,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1), zorder=4)
    ax.set_yticks(y, df["label"], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, (det + ide).max() * 1.55)
    ax.xaxis.set_major_formatter(FuncFormatter(ms_formatter))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_xlabel("Median time per frame")
    ax.set_title("Detector + identifier: where the frame time goes")
    subtitle(fig, "Bars are the median of each stage, so they need not add up to the median total printed "
                  f"beside them. Dashed line = 33 ms (30 fps). {hardware_note(info)}")
    return fig


def plot_latency_vs_cards(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    files = sorted(raw.glob("scenes_*__*.frames.csv"))
    if not files:
        print("  (no raw scene frame logs; skipping pipeline_latency_vs_cards)")
        return None
    frames = pd.concat([pd.read_csv(f, usecols=["detector", "identifier", "n_det", "total_ms"]) for f in files],
                       ignore_index=True)
    detectors = [d for d in ["yolo_obb", "classical"] if d in set(frames["detector"])]
    detectors += sorted(set(frames["detector"]) - set(detectors))
    fig, axes = plt.subplots(1, len(detectors), figsize=(4.4 * len(detectors), 3.6), squeeze=False)
    order = [None, "phash", "dinov3", "orb", "radio", "sift", "ocr"]
    for ax, det in zip(axes[0], detectors):
        sub = frames[frames["detector"] == det]
        idents = list(dict.fromkeys(i if isinstance(i, str) else None for i in sub["identifier"]))
        idents.sort(key=lambda i: order.index(i) if i in order else len(order))
        for ident in idents:
            s = sub[sub["identifier"].isna()] if ident is None else sub[sub["identifier"] == ident]
            g = s.groupby("n_det")["total_ms"].agg(["median", "size"])
            g = g[g["size"] >= 5]  # a median over fewer frames is noise
            if g.empty:
                continue
            color = TEXT_2 if ident is None else identifier_color(ident)
            ax.plot(g.index, g["median"], color=color, marker="o" if ident is None else identifier_marker(ident),
                    ms=5, mec=SURFACE, mew=1, label=ident or "detector alone",
                    ls=(0, (3, 2)) if ident is None else "-")
        ax.axhline(FRAME_BUDGET_MS, color=TEXT_2, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(ms_formatter))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(det)
        ax.set_xlabel("Cards detected in the frame")
        ax.legend(loc="upper left")
    axes[0, 0].set_ylabel("Median frame time (log scale)")
    fig.suptitle("Detector + identifier: frame time vs cards on the table", x=0.0, ha="left", y=1.03,
                 fontsize=12, fontweight="bold", color=TEXT)
    fig.tight_layout()
    subtitle(fig, "Points with fewer than 5 frames are left out. Dashed horizontal line = 33 ms (30 fps). "
                  f"{hardware_note(info)}")
    return fig


def plot_startup(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    df = read_csv(tables / "startup.csv")
    if df is None:
        return None
    df = df.sort_values("startup_ms").reset_index(drop=True)
    df["label"] = [f"{m} ({k})" if k == "detector" else str(m) for m, k in zip(df["model"], df["kind"])]
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(7.5, 0.4 * len(df) + 1.3))
    load = df["load_ms"].to_numpy(float)
    first = df["first_call_ms"].to_numpy(float)
    ax.barh(y, load, height=0.6, color=SERIES[0], edgecolor=SURFACE, linewidth=2, label="Load (weights, index)")
    ax.barh(y, first, left=load, height=0.6, color=SERIES[1], edgecolor=SURFACE, linewidth=2,
            label="Cold first call")
    for yi, (tot, warm) in enumerate(zip(df["startup_ms"], df["warm_median_ms"])):
        ax.text(tot + 15, yi, f"{tot / 1000:.2f} s  (warm call {warm:.0f} ms)" if warm >= 1
                else f"{tot / 1000:.2f} s  (warm call {warm:.1f} ms)", va="center", fontsize=7.5, color=TEXT_2)
    ax.set_yticks(y, df["label"], color=TEXT)
    ax.set_xlim(0, df["startup_ms"].max() * 1.45)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v / 1000:g} s"))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_xlabel("Time from build to first result")
    ax.set_title("Start-up cost per model")
    subtitle(fig, "Process-wide costs (imports, CUDA context) are paid before timing, so these are each model's own. "
                  f"{hardware_note(info)}")
    return fig


STAGES = [("interpreter_ms", "Python start"), ("import_ms", "Shared imports (torch, OpenCV)"),
          ("device_init_ms", "GPU setup"), ("db_ms", "Card catalog"),
          ("load_ms", "Model load (own imports, weights, index)"), ("first_call_ms", "Cold first call")]


def cold_summary(tables: Path) -> Optional[tuple]:
    """(04b's startup_cold_summary.csv, its run info): this run's folder, else the newest one."""
    found = [tables] if (tables / "startup_cold_summary.csv").exists() else sorted(
        (p for p in tables.parent.glob("*") if (p / "startup_cold_summary.csv").exists()),
        key=lambda p: p.stat().st_mtime)[-1:]
    if not found:
        print("  (no 04b run (startup_cold_summary.csv) found; skipping)")
        return None
    folder = found[0]
    meta_path = folder / "startup_cold.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta.setdefault("run_name", folder.name)
    return pd.read_csv(folder / "startup_cold_summary.csv"), meta


def model_label(model: str, kind: str, device: str) -> str:
    where = DEVICE_LABEL.get(str(device).split(":")[0], str(device))
    return f"{model} ({'detector, ' if kind == 'detector' else ''}{where})"


def plot_startup_cold(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    found = cold_summary(tables)
    if found is None:
        return None
    df, meta = found
    df = df.sort_values("process_ms").reset_index(drop=True)
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(df) + 1.9))
    left = np.zeros(len(df))
    for k, (col, lab) in enumerate(STAGES):
        vals = df[col].fillna(0).to_numpy(float) if col in df else np.zeros(len(df))
        ax.barh(y, vals, left=left, height=0.6, color=SERIES[k], edgecolor=SURFACE, linewidth=2, label=lab)
        left += vals
    for yi, r in df.iterrows():
        note = f"{r['process_ms'] / 1000:.1f} s"
        if pd.notna(r.get("breakeven_cards")):
            note += f" · GPU pays off after {r['breakeven_cards']:.0f} cards"
        ax.text(left[yi] + left.max() * 0.01, yi, note, va="center", fontsize=7.5, color=TEXT_2)
    ax.set_yticks(y, [model_label(m, k, d) for m, k, d in zip(df["model"], df["kind"], df["device"])],
                  color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, left.max() * 1.45)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v / 1000:g} s"))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, borderaxespad=0.2)
    ax.set_xlabel("Median time from process start to first result")
    ax.set_title("Cold start-up: what a user waits for, per model", pad=36)
    hw = meta.get("hardware", {})
    note = ", ".join(p for p in (hw.get("gpu_name"), hw.get("os")) if p)
    subtitle(fig, f"Each model in its own fresh process, median of {int(df['n'].max())} runs, "
                  f"disk cache: {meta.get('cache', 'unknown')}. Pays-off = cards after which the GPU's "
                  f"slower start is won back. {meta['run_name']}: {note}. Numbers: startup_cold_summary.csv.")
    return fig


def plot_memory_cold(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    found = cold_summary(tables)
    if found is None:
        return None
    df, meta = found
    df = df.sort_values("ram_model_mb").reset_index(drop=True)
    series = [("ram_model_mb", "RAM the model adds"), ("gpu_peak_mb", "Peak GPU memory")]
    series = [(c, lab) for c, lab in series if c in df and df[c].notna().any()]
    y = np.arange(len(df))
    h = 0.36 if len(series) > 1 else 0.6
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(df) + 1.6))
    for k, (col, lab) in enumerate(series):
        offs = (k - (len(series) - 1) / 2) * (h + 0.04)
        vals = df[col].to_numpy(float)
        ax.barh(y + offs, np.nan_to_num(vals), height=h, color=SERIES[k], edgecolor=SURFACE,
                linewidth=2, label=lab)
        for yi, v in zip(y + offs, vals):
            if pd.notna(v):
                ax.text(v + np.nanmax(df[[c for c, _ in series]].to_numpy()) * 0.01, yi, f"{v:,.0f} MiB",
                        va="center", fontsize=7, color=TEXT_2)
    ax.set_yticks(y, [model_label(m, k, d) for m, k, d in zip(df["model"], df["kind"], df["device"])],
                  color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, np.nanmax(df[[c for c, _ in series]].to_numpy()) * 1.25)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:,.0f} MiB"))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("Memory per model")
    subtitle(fig, "RAM the model adds = resident memory after its warm calls minus before it loaded (shared "
                  "imports excluded). GPU memory only for models on the GPU. "
                  f"{meta['run_name']}. Numbers: startup_cold_summary.csv.")
    return fig


CHARTS: Dict[str, Callable[[Path, Path, dict], Optional[plt.Figure]]] = {
    "identifier_accuracy_vs_latency": plot_accuracy_vs_latency,
    "identifier_latency_spread": plot_latency_spread,
    "identifier_top1_vs_top5": plot_top1_vs_top5,
    "sweeps_top1": plot_sweeps,
    "sweeps_top5": plot_sweeps_top5,
    "corruption_effects": plot_corruption_effects,
    "exhaustive_vs_shortlist": plot_exhaustive,
    "shortlist_misses": plot_shortlist_misses,
    "pipeline_accuracy": plot_pipeline_accuracy,
    "pipeline_accuracy_by_size": plot_pipeline_by_size,
    "pipeline_accuracy_by_orientation": plot_pipeline_by_orientation,
    "pipeline_latency_breakdown": plot_pipeline_latency,
    "pipeline_latency_vs_cards": plot_latency_vs_cards,
    "startup": plot_startup,
    "startup_cold": plot_startup_cold,
    "memory_cold": plot_memory_cold,
}


# ----------------------------------------------------------------------------------------------
# Plumbing
# ----------------------------------------------------------------------------------------------

def read_csv(path: Path, quiet: bool = False) -> Optional[pd.DataFrame]:
    if not path.exists():
        if not quiet:
            print(f"  ({path.name} not found; skipping)")
        return None
    return pd.read_csv(path)


def hardware_note(info: dict) -> str:
    hw = info.get("hardware", {})
    parts = [hw.get("gpu_name"), hw.get("os")]
    note = ", ".join(p for p in parts if p)
    return f"{info.get('run_name', '')}: {note}." if note else ""


def latest_run(tables_root: Path) -> str:
    """The newest 04a run (it writes run.json); a 04b-only folder only if there is no 04a run."""
    folders = [p for p in tables_root.iterdir() if p.is_dir()] if tables_root.exists() else []
    runs = [p for p in folders if (p / "run.json").exists()] or [p for p in folders if any(p.glob("*.csv"))]
    if not runs:
        raise SystemExit(f"No summarized runs in {tables_root}. Run scripts/04a_run_benchmark.py first.")
    return max(runs, key=lambda p: p.stat().st_mtime).name


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", help="Folder under results/summary_tables (default: the newest)")
    p.add_argument("--format", default="png", choices=["png", "svg", "pdf"], help="Image format (default png)")
    p.add_argument("--dpi", type=int, default=160, help="Raster resolution (default 160)")
    p.add_argument("--only", help=f"Comma list of charts to draw (default all): {', '.join(CHARTS)}")
    p.add_argument("--out-dir", type=Path, help="Override results/figures/<run>")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    cfg = get_config()
    tables_root = cfg.path("evaluation", "summary_tables_dir")
    run = args.run_name or latest_run(tables_root)
    tables = tables_root / run
    raw = cfg.path("evaluation", "raw_logs_dir") / run
    if not tables.is_dir():
        raise SystemExit(f"{tables} does not exist. Summarize the run with "
                         f"`python scripts/04a_run_benchmark.py --run-name {run} --summarize-only`.")
    out = args.out_dir or cfg.path("evaluation", "figures_dir") / run
    out.mkdir(parents=True, exist_ok=True)
    info_path = tables / "run.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {"run_name": run}

    wanted = [c.strip() for c in args.only.split(",")] if args.only else list(CHARTS)
    unknown = set(wanted) - set(CHARTS)
    if unknown:
        raise SystemExit(f"Unknown chart(s): {', '.join(sorted(unknown))}. Choose from {', '.join(CHARTS)}.")

    print(f"Run {run}  ->  {out}")
    written = 0
    for name in wanted:
        fig = CHARTS[name](tables, raw, info)
        if fig is None:
            continue
        path = out / f"{name}.{args.format}"
        fig.savefig(path, dpi=args.dpi)
        plt.close(fig)
        written += 1
        print(f"  {path.name}")
    print(f"{written} chart(s) written.")


if __name__ == "__main__":
    main()
