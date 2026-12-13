"""Charts from a finished scripts/04_run_benchmark.py run.

    python scripts/05_generate_plots.py                         # the newest run
    python scripts/05_generate_plots.py --run-name full_1208
    python scripts/05_generate_plots.py --format svg --dpi 200

Reads results/summary_tables/<run>/ (and, for the distribution charts, results/raw_logs/<run>/)
and writes results/figures/<run>/:

    identifier_accuracy_vs_latency   Top-1 on the corrupted crops vs warm median ms per card
                                     (log scale), GPU and CPU runs marked, 30 fps budget line
    identifier_latency_spread        per-card identify ms: box = quartiles, whiskers = p5-p95
    sweeps_top1                      Top-1 at every corruption level, one panel per corruption
    pipeline_accuracy                detector recall, Top-1 on found cards, end-to-end Top-1
    pipeline_latency_breakdown       median detect + identify ms per frame, total median / p95
    pipeline_latency_vs_cards        median frame ms against the number of cards detected
    startup                          load + cold first call per model

Each chart's numbers are in the summary CSV it is drawn from, which doubles as its table view.
A chart whose input is missing (e.g. a run without sweeps) is skipped with a note.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter, PercentFormatter  # noqa: E402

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


def subtitle(fig: plt.Figure, text: str) -> None:
    fig.text(0.0, -0.02, text, ha="left", va="top", fontsize=7.5, color=TEXT_2, wrap=True)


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
    subtitle(fig, f"{n:,} crops per identifier. Up and to the left is better. {hardware_note(info)}")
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


def plot_sweeps(tables: Path, raw: Path, info: dict) -> Optional[plt.Figure]:
    df = read_csv(tables / "sweeps.csv")
    if df is None or df.empty:
        return None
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
            ax.plot(s["level"], s["top1"], color=identifier_color(ident), marker=identifier_marker(ident),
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
        ax.set_ylabel("Top-1 accuracy")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[0, 0].set_ylim(0, 1.0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Identifiers: Top-1 as each corruption gets stronger", x=0.0, ha="left", y=1.0,
                 fontsize=12, fontweight="bold", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.legend(handles, labels, loc="upper left", ncol=len(labels), bbox_to_anchor=(0.0, 0.97))
    n = int(df["n"].max())
    subtitle(fig, f"{n:,} crops per point; level 0 is the plain corrupted-crop run. "
                  "Exact numbers: sweeps_top1.csv.")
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
        for yi, v in zip(y + offs, df[col]):
            ax.text(v + 0.01, yi, f"{v:.0%}", va="center", fontsize=7, color=TEXT_2)
    ax.set_yticks(y, df["label"], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, borderaxespad=0.2)
    ax.set_title("Detector + identifier: accuracy on the test scenes", pad=24)
    frames = int(df["frames"].max())
    cards = int(df["cards"].max())
    subtitle(fig, f"{frames:,} scenes, {cards:,} labelled cards. End-to-end Top-1 counts a missed card as wrong.")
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


CHARTS: Dict[str, Callable[[Path, Path, dict], Optional[plt.Figure]]] = {
    "identifier_accuracy_vs_latency": plot_accuracy_vs_latency,
    "identifier_latency_spread": plot_latency_spread,
    "sweeps_top1": plot_sweeps,
    "pipeline_accuracy": plot_pipeline_accuracy,
    "pipeline_latency_breakdown": plot_pipeline_latency,
    "pipeline_latency_vs_cards": plot_latency_vs_cards,
    "startup": plot_startup,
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
    runs = [p for p in tables_root.iterdir() if p.is_dir() and any(p.glob("*.csv"))] if tables_root.exists() else []
    if not runs:
        raise SystemExit(f"No summarized runs in {tables_root}. Run scripts/04_run_benchmark.py first.")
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
                         f"`python scripts/04_run_benchmark.py --run-name {run} --summarize-only`.")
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
