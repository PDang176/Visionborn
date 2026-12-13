"""Benchmark every identifier and detector + identifier pipeline on identical inputs.

    python scripts/04a_run_benchmark.py                                  # the full run
    python scripts/04a_run_benchmark.py --limit 200 --scene-limit 100    # quick smoke run
    python scripts/04a_run_benchmark.py --source corrupted_cards --identifiers phash,dinov3 --sweep blur
    python scripts/04a_run_benchmark.py --source scenes --detectors yolo_obb --pipeline-identifiers none,dinov3
    python scripts/04a_run_benchmark.py --run-name full_1208 --resume    # carry on after a crash / Ctrl-C
    python scripts/04a_run_benchmark.py --run-name full_1208 --summarize-only
    python scripts/04a_run_benchmark.py --dry-run                        # print the plan, run nothing

What runs (src/evaluation/harness.py does the work, one model in memory at a time):

  1. Identifiers on scripts/03c's corrupted crops (--source corrupted_cards).
     --identifiers: "all" (default), "live" (only those fast enough for live use: drops
     orb_exhaustive / sift_exhaustive), or a comma list. The *_exhaustive baselines take seconds
     per card, so they get only the first --exhaustive-limit crops (default 100) and
     --exhaustive-warmup warm-up calls; exhaustive.csv compares each with its shortlist version
     on exactly those crops.
  2. The same crops at every benchmark.yaml corruption_sweeps level (--sweep, default all four:
     blur, tilt, glare, occlusion; level 0 is the plain run). Each model is loaded once for
     its plain run and all its sweep levels. --sweep-identifiers defaults to the identifiers
     above minus the *_cpu baselines (same model and accuracy as the GPU run, ~10x the time) and
     the *_exhaustive ones.
  3. Detector + identifier pipelines on scripts/02b's held-out scenes (--source scenes):
     every --detectors x --pipeline-identifiers pair ("none" = the detector alone).

Every run measures, per model:
  * startup:        load_ms (build: weights, index, sessions) and first_call_ms (the cold
                    first inference, before warm-up). torch, faiss, transformers and scipy's FFT are imported
                    and the GPU context is created before any timing, so these are the model's
                    own costs, not one-off process costs charged to whichever model runs first.
  * warm latency:   median / p95 / mean ms after benchmark.yaml runtime.warmup_frames
                    untimed passes, with GPU syncs around every stage (detect, identify and,
                    for pipelines, the whole frame).
  * accuracy:       Top-1 / Top-5 by exact printing and by card name, the `confident` flag's
                    coverage / precision / recall, and confident calls on non-cards.
  * per corruption: Top-1 on the plain crops split by the corruptions 03c drew for each one
                    (its labels.csv), raw and adjusted for the other corruptions on the crop.
  * detection:      precision, recall, mean IoU, false detections on card-free scenes.
  * peak GPU memory.

Output (paths.yaml evaluation.*, one folder per --run-name, default the start time):
    results/raw_logs/<run>/<source>__<pipeline>.{cards,frames}.csv, .meta.json   (raw rows)
    results/summary_tables/<run>/
        identifiers.csv     identifier only, plain crops: accuracy, warm latency, startup, memory
        sweeps.csv          accuracy and latency per identifier, corruption and level (long)
        sweeps_top1.csv     Top-1 per identifier (rows) x corruption level (columns)
        sweeps_top5.csv     the same for Top-5
        exhaustive.csv      sift / orb shortlist vs. their *_exhaustive baseline on the same
                            crops: Top-1, agreement, who got which card right, speed-up
        corruptions.csv     Top-1 per identifier and 03c corruption: with / without, raw
                            difference, effect adjusted for the crop's other corruptions
        detectors.csv       detector alone: precision, recall, IoU, detect latency, startup
        pipelines.csv       detector + identifier: end-to-end and found-card accuracy, detect /
                            identify / total ms per frame, end-to-end fps, startup, memory,
                            and accuracy by card height in the frame (benchmark.yaml
                            evaluation.card_height_bands_px) and by crop orientation
        startup.csv         every model: load, cold first call, warm median, cold / warm ratio
        latency.csv         every run and stage: count, mean, median, p95, min, max, fps
        run.json            arguments, hardware, git commit

Each run's raw logs are saved as soon as it finishes, so an interrupted benchmark loses at most
the run in progress: start it again with the same --run-name and --resume. Plots of these tables
are scripts/05_generate_plots.py's job.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import importlib
import json
import logging
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from tqdm import tqdm

# Make `src` importable when run as a script from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.harness import (  # noqa: E402
    DETECTORS,
    IDENTIFIERS,
    CropSample,
    Harness,
    RunResult,
    load_corrupted_cards,
    load_scenes,
    sweep,
)
from src.evaluation.metrics import (  # noqa: E402
    corruption_summary,
    detection_summary,
    identification_summary,
    mean_ci,
    ratio_ci,
    size_orientation_summary,
)
from src.utils.config import get_config  # noqa: E402
from src.utils.corruptions import sweep_levels  # noqa: E402
from src.utils.db import CardDatabase  # noqa: E402
from src.utils.device import get_device, sync_device  # noqa: E402
from src.utils.timer import latency_stats  # noqa: E402

LIVE_IDENTIFIERS = [n for n in IDENTIFIERS if not n.endswith("_exhaustive")]
DEFAULT_PIPELINE_IDENTIFIERS = ["none", "phash", "orb", "dinov3"]
PLAIN_SOURCE = "corrupted_cards"


# ==============================================================================
# Arguments
# ==============================================================================

def _names(value: str, known: Sequence[str], what: str,
           presets: Optional[Dict[str, List[str]]] = None) -> List[str]:
    """A comma list (or a preset name) checked against the known names, in the order given."""
    presets = presets or {}
    if value in presets:
        return list(presets[value])
    names = [v.strip() for v in value.split(",") if v.strip()]
    unknown = [n for n in names if n not in known]
    if unknown:
        raise SystemExit(f"Unknown {what}: {', '.join(unknown)}. Choose from: {', '.join(known)}"
                         + (f" (or {', '.join(presets)})" if presets else ""))
    return list(dict.fromkeys(names))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["all", "corrupted_cards", "scenes"], default="all",
                   help="crops for identifiers alone, scenes for detector + identifier, or both")
    p.add_argument("--identifiers", default="all",
                   help="identifiers on the crops: all (default), live (drops *_exhaustive), or "
                        "a comma list")
    p.add_argument("--sweep", default="all",
                   help="corruption sweeps: all (default), none, or a comma list of "
                        "blur,tilt,glare,occlusion")
    p.add_argument("--sweep-identifiers", default="auto",
                   help="identifiers to sweep: auto (default: --identifiers minus *_cpu and "
                        "*_exhaustive), same, or a comma list")
    p.add_argument("--detectors", default=",".join(DETECTORS),
                   help=f"detectors on the scenes (default {','.join(DETECTORS)}), or none")
    p.add_argument("--pipeline-identifiers", default=",".join(DEFAULT_PIPELINE_IDENTIFIERS),
                   help="identifiers after each detector; none = detector alone "
                        f"(default {','.join(DEFAULT_PIPELINE_IDENTIFIERS)})")
    p.add_argument("--split", default="test", help="02b scene split (default test)")
    p.add_argument("--limit", type=int, default=None, help="use only the first N crops")
    p.add_argument("--scene-limit", type=int, default=None, help="use only the first N scenes")
    p.add_argument("--warmup", type=int, default=None,
                   help="untimed passes before timing (default benchmark.yaml warmup_frames)")
    p.add_argument("--exhaustive-limit", type=int, default=100,
                   help="crops for *_exhaustive identifiers (default 100; they take seconds each)")
    p.add_argument("--exhaustive-warmup", type=int, default=1,
                   help="warm-up calls for *_exhaustive identifiers (default 1)")
    p.add_argument("--seed", type=int, default=0, help="sweep corruption seed (default 0)")
    p.add_argument("--run-name", default=None,
                   help="output folder name under raw_logs / summary_tables (default: start time)")
    p.add_argument("--resume", action="store_true",
                   help="skip runs already saved under --run-name")
    p.add_argument("--summarize-only", action="store_true",
                   help="rebuild the summary tables of --run-name from its raw logs, run nothing")
    p.add_argument("--dry-run", action="store_true", help="print the planned runs and exit")
    args = p.parse_args()

    if (args.resume or args.summarize_only) and not args.run_name:
        p.error("--resume and --summarize-only need --run-name")
    args.run_name = args.run_name or _dt.datetime.now().strftime("%Y%m%d_%H%M%S")

    args.identifiers = _names(args.identifiers, IDENTIFIERS, "identifier",
                              {"live": LIVE_IDENTIFIERS, "all": IDENTIFIERS})
    kinds = list(sweep_levels(get_config().benchmark))
    args.sweep = _names(args.sweep, kinds, "sweep", {"all": kinds, "none": []})
    gpu_like = [n for n in args.identifiers if not n.endswith(("_cpu", "_exhaustive"))]
    args.sweep_identifiers = _names(args.sweep_identifiers, IDENTIFIERS, "sweep identifier",
                                    {"auto": gpu_like, "same": args.identifiers})
    args.sweep_identifiers = [n for n in args.sweep_identifiers if not n.endswith("_exhaustive")]
    args.detectors = _names(args.detectors, DETECTORS, "detector", {"none": []})
    pipeline_ids = _names(args.pipeline_identifiers, IDENTIFIERS + ["none"], "identifier")
    args.pipeline_identifiers = [None if n == "none" else n for n in pipeline_ids]
    return args


# ==============================================================================
# Running
# ==============================================================================

def run_name(source: str, detector: Optional[str], identifier: Optional[str]) -> str:
    """The harness's file name for a run (Harness.run_identifier / run_pipeline defaults)."""
    if detector is None:
        return f"{source}__{identifier}"
    return f"{source}__{detector}+{identifier}" if identifier else f"{source}__{detector}"


def sweep_sources(crops: Sequence[CropSample], kinds: Sequence[str],
                  seed: int) -> Dict[str, List[CropSample]]:
    """{source name: swept crops} for every non-zero level of each sweep kind (lazy images)."""
    levels = sweep_levels(get_config().benchmark)
    return {f"sweep_{kind}_{level:g}": list(sweep(crops, kind, level, seed))
            for kind in kinds for level in levels[kind] if level != 0}


class Progress:
    """Harness progress callback: one tqdm bar per run, closed by `done`."""

    def __init__(self) -> None:
        self.bar: Optional[tqdm] = None

    def __call__(self, done: int, total: int) -> None:
        if self.bar is None:
            self.bar = tqdm(total=total, unit="sample", leave=False, dynamic_ncols=True)
        self.bar.update(done - self.bar.n)

    def done(self) -> None:
        if self.bar is not None:
            self.bar.close()
            self.bar = None


def _fmt_ms(value: Any) -> str:
    return "-" if value is None or value != value else f"{value:,.1f} ms"


def make_saver(out_dir: Path, progress: Progress):
    """on_result callback: save the run's raw logs at once and print a one-line result."""
    def save(result: RunResult) -> None:
        progress.done()
        result.save(out_dir)
        meta, startup = result.meta, result.meta.get("startup", {})
        cards = result.cards_df()
        parts = [result.name]
        if "rank" in cards:
            labelled = cards[cards["true_id"].notna()]
            ranks = pd.to_numeric(labelled["rank"], errors="coerce").fillna(-1)
            parts.append(f"top1 {(ranks == 0).mean():.1%}")
        if result.frames:
            frames = result.frames_df()
            parts.append(f"recall {frames['n_matched'].sum() / max(frames['n_gt'].sum(), 1):.1%}")
            parts.append(f"frame {_fmt_ms(frames['total_ms'].median())}")
        stage = "identify" if meta["kind"] == "identifier" else "detect"
        parts.append(f"{stage} {_fmt_ms(meta['latency'].get(stage, {}).get('median_ms'))}")
        load = sum(v for k, v in startup.items() if k.endswith("load_ms") and v is not None)
        parts.append(f"load {_fmt_ms(load)}")
        tqdm.write("  done: " + " | ".join(parts))
    return save


def prepare_process() -> None:
    """Pay the one-off process costs before any timing, so no model is charged for them.

    Imports the heavy libraries models load lazily (torch, faiss, transformers' model code, and
    scipy's FFT, which imagehash imports on pHash's first call), then creates the CUDA / MPS
    context and runs a matmul and a conv in FP32 and FP16 so cuBLAS / cuDNN are set up. Left
    alone, all of this lands in the first GPU model's startup (~15 s on CUDA), whichever it is.
    """
    for module in ("torch", "faiss", "transformers", "transformers.modeling_utils",
                   "scipy.fftpack"):
        try:
            importlib.import_module(module)
        except ImportError:
            pass
    try:
        import torch
    except ImportError:
        return
    device = get_device(str(get_config().benchmark["runtime"]["device"]))
    if not str(device).startswith("cpu"):
        dtypes = [torch.float32] + ([torch.float16] if str(device).startswith("cuda") else [])
        with torch.inference_mode():
            for dtype in dtypes:
                x = torch.randn(1, 3, 64, 64, device=device, dtype=dtype)
                w = torch.randn(8, 3, 3, 3, device=device, dtype=dtype)
                torch.nn.functional.conv2d(x, w)
                m = torch.randn(64, 64, device=device, dtype=dtype)
                torch.nn.functional.softmax(m @ m, dim=-1)
        sync_device(device)
    # RapidOCR logs a warning for every crop with no text found: thousands in a full run
    logging.getLogger("RapidOCR").addFilter(lambda record: record.levelno >= logging.ERROR)


def run(args: argparse.Namespace, db: CardDatabase, raw_dir: Path) -> None:
    cfg = get_config()
    done = {p.name[:-len(".meta.json")] for p in raw_dir.glob("*.meta.json")}
    if done and not args.resume and not args.dry_run:
        raise SystemExit(f"{raw_dir} already holds {len(done)} runs: add --resume to carry on, "
                         "or pick a new --run-name")

    def skip_identifier(identifier: str, source: str) -> bool:
        return run_name(source, None, identifier) in done

    def skip_pipeline(detector: str, identifier: Optional[str]) -> bool:
        return run_name(f"scenes_{args.split}", detector, identifier) in done

    # ---- plan ----------------------------------------------------------------------
    plan: List[str] = []
    crops: List[CropSample] = []
    swept: Dict[str, List[CropSample]] = {}
    scenes: list = []
    fast = [n for n in args.identifiers if not n.endswith("_exhaustive")]
    slow = [n for n in args.identifiers if n.endswith("_exhaustive")]
    if args.source in ("all", "corrupted_cards"):
        crops = load_corrupted_cards(db, limit=args.limit)
        swept = sweep_sources(crops, args.sweep, args.seed)
        sources = {PLAIN_SOURCE: crops, **swept}
        for name in dict.fromkeys(fast + args.sweep_identifiers):
            for src in sources:
                if (src == PLAIN_SOURCE and name in fast) or \
                        (src != PLAIN_SOURCE and name in args.sweep_identifiers):
                    if not skip_identifier(name, src):
                        plan.append(f"{run_name(src, None, name)}  ({len(crops)} crops)")
        n_slow = min(len(crops), args.exhaustive_limit)
        plan += [f"{run_name(PLAIN_SOURCE, None, n)}  ({n_slow} crops)"
                 for n in slow if not skip_identifier(n, PLAIN_SOURCE)]
    if args.source in ("all", "scenes") and args.detectors:
        scenes = load_scenes(db, args.split, limit=args.scene_limit)
        plan += [f"{run_name(f'scenes_{args.split}', d, i)}  ({len(scenes)} scenes)"
                 for d in args.detectors for i in args.pipeline_identifiers
                 if not skip_pipeline(d, i)]

    print(f"Run '{args.run_name}': {len(plan)} runs to do"
          + (f", {len(done)} already saved" if done else ""))
    for line in plan:
        print("  " + line)
    if args.dry_run or not plan:
        return

    prepare_process()
    progress = Progress()
    save = make_saver(raw_dir, progress)
    harness = Harness(db, cfg, warmup=args.warmup, progress=progress)
    print(f"Warm-up: {harness.warmup} untimed passes per run")

    # ---- 1 + 2: identifiers on the crops, plain and swept ------------------------------
    if crops:
        for name in dict.fromkeys(fast + args.sweep_identifiers):
            todo: Dict[str, List[CropSample]] = {}
            if name in fast:
                todo[PLAIN_SOURCE] = crops
            if name in args.sweep_identifiers:
                todo.update(swept)
            tqdm.write(f"\n[{name}] {len(todo)} sources")
            harness.run_identifiers([name], todo, on_result=save, skip=skip_identifier)
        if slow:
            slow_harness = Harness(db, cfg, warmup=args.exhaustive_warmup, progress=progress)
            subset = crops[:args.exhaustive_limit]
            for name in slow:
                tqdm.write(f"\n[{name}] {len(subset)} crops (exhaustive search)")
                slow_harness.run_identifiers([name], subset, PLAIN_SOURCE, on_result=save,
                                             skip=skip_identifier)

    # ---- 3: detector + identifier on the scenes ---------------------------------------
    if scenes:
        for detector in args.detectors:
            tqdm.write(f"\n[{detector}] {len(scenes)} scenes x "
                       f"{', '.join(i or 'none' for i in args.pipeline_identifiers)}")
            harness.run_pipelines([detector], args.pipeline_identifiers, scenes,
                                  f"scenes_{args.split}", on_result=save, skip=skip_pipeline)


# ==============================================================================
# Summary tables
# ==============================================================================

def load_runs(raw_dir: Path) -> List[Dict[str, Any]]:
    """Every saved run in raw_dir: its meta plus cards / frames DataFrames."""
    runs = []
    for meta_path in sorted(raw_dir.glob("*.meta.json")):
        name = meta_path.name[:-len(".meta.json")]
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cards_path, frames_path = raw_dir / f"{name}.cards.csv", raw_dir / f"{name}.frames.csv"
        cards = pd.read_csv(cards_path) if cards_path.is_file() and cards_path.stat().st_size else pd.DataFrame()
        frames = pd.read_csv(frames_path) if frames_path.is_file() else pd.DataFrame()
        runs.append({"name": name, "meta": meta, "cards": cards, "frames": frames})
    return runs


def _startup(meta: Dict[str, Any], key: str) -> float:
    value = meta.get("startup", {}).get(key)
    return float(value) if value is not None else float("nan")


def _device(meta: Dict[str, Any]) -> str:
    return ",".join(dict.fromkeys(meta.get("devices") or ["cpu"]))


def _stat(meta: Dict[str, Any], stage: str, field: str) -> float:
    value = meta.get("latency", {}).get(stage, {}).get(field)
    return float(value) if value is not None else float("nan")


def identifier_table(runs: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in runs:
        m = r["meta"]
        if m["kind"] != "identifier" or m["source"] != PLAIN_SOURCE or r["cards"].empty:
            continue
        row = identification_summary(r["cards"], group_by=("identifier",), ci=True).iloc[0].to_dict()
        row.update({
            "device": _device(m),
            "mean_ms": _stat(m, "identify", "mean_ms"),
            "load_ms": _startup(m, "load_ms"),
            "first_call_ms": _startup(m, "first_call_ms"),
            "peak_gpu_mb": m.get("peak_gpu_memory_mb"),
            "errors": int(r["cards"]["error"].notna().sum()) if "error" in r["cards"] else 0,
        })
        row["startup_ms"] = row["load_ms"] + row["first_call_ms"]
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    cols = ["identifier", "device", "n", "top1", "top1_lo", "top1_hi", "top5", "top5_lo",
            "top5_hi", "name_top1",
            "name_top1_lo", "name_top1_hi", "name_top5", "coverage", "conf_precision",
            "conf_recall", "shortlist_recall",
            "miss_not_shortlisted", "miss_after_shortlist", "median_ms", "p95_ms", "mean_ms",
            "fps", "load_ms", "first_call_ms", "startup_ms", "peak_gpu_mb", "errors"]
    df = pd.DataFrame(rows)
    return df[[c for c in cols if c in df]].sort_values(["top1", "median_ms"],
                                                        ascending=[False, True])


def sweep_tables(runs: List[Dict[str, Any]]) -> tuple:
    swept = [r for r in runs if r["meta"]["kind"] == "identifier"
             and r["meta"]["source"].startswith("sweep_") and not r["cards"].empty]
    if not swept:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    cards = pd.concat([r["cards"] for r in swept], ignore_index=True)
    # Level 0 of every sweep is the plain run of the same crops
    plain = [r["cards"] for r in runs if r["meta"]["kind"] == "identifier"
             and r["meta"]["source"] == PLAIN_SOURCE
             and r["meta"]["identifier"] in set(cards["identifier"]) and not r["cards"].empty]
    for kind in cards["corruption"].dropna().unique():
        for df in plain:
            cards = pd.concat([cards, df.assign(corruption=kind, level=0.0)], ignore_index=True)
    long = identification_summary(cards, group_by=("identifier", "corruption", "level"), ci=True)
    long = long[[c for c in ["identifier", "corruption", "level", "n", "top1", "top1_lo",
                             "top1_hi", "top5", "top5_lo", "top5_hi", "name_top1",
                             "shortlist_recall", "coverage",
                             "conf_precision", "median_ms", "p95_ms"] if c in long]]
    labelled = long.assign(column=long["corruption"] + "_" + long["level"].map("{:g}".format))
    order = list(dict.fromkeys(labelled.sort_values(["corruption", "level"])["column"]))
    wide = {metric: labelled.pivot(index="identifier", columns="column", values=metric)[order]
            .reset_index() for metric in ("top1", "top5")}
    return long, wide["top1"], wide["top5"]


def exhaustive_table(runs: List[Dict[str, Any]]) -> pd.DataFrame:
    """Each *_exhaustive baseline vs. its shortlist identifier, on the same plain crops.

    The baseline only runs on the first --exhaustive-limit crops, so the shortlist run's rows are
    cut down to exactly those crops (matched by file name) before anything is compared.
    """
    plain = {r["meta"]["identifier"]: r["cards"] for r in runs
             if r["meta"]["kind"] == "identifier" and r["meta"]["source"] == PLAIN_SOURCE
             and not r["cards"].empty}
    rows = []
    for name, slow in plain.items():
        fast_name = name.removesuffix("_exhaustive")
        if fast_name == name or fast_name not in plain:
            continue
        slow = slow[slow["true_id"].notna()].astype({"sample": str})
        fast = plain[fast_name]
        fast = fast[fast["true_id"].notna()].astype({"sample": str})
        fast = fast[fast["sample"].isin(set(slow["sample"]))]
        both = slow.merge(fast, on="sample", suffixes=("_ex", "_sl"))
        if both.empty:
            continue
        ex_right = pd.to_numeric(both["rank_ex"], errors="coerce").fillna(-1) == 0
        sl_right = pd.to_numeric(both["rank_sl"], errors="coerce").fillna(-1) == 0
        s = identification_summary(fast[fast["sample"].isin(both["sample"])], ("identifier",)).iloc[0]
        e = identification_summary(slow[slow["sample"].isin(both["sample"])], ("identifier",)).iloc[0]
        rows.append({
            "identifier": fast_name, "baseline": name, "n": len(both),
            "shortlist_top1": s["top1"], "exhaustive_top1": e["top1"],
            "top1_diff": e["top1"] - s["top1"],
            # paired: both versions on the same crops, so resample crops, not each run alone
            **dict(zip(("top1_diff_lo", "top1_diff_hi"),
                       mean_ci(ex_right.to_numpy(float) - sl_right.to_numpy(float)))),
            "shortlist_name_top1": s["name_top1"], "exhaustive_name_top1": e["name_top1"],
            # numeric: a blank id read back from CSV makes the column float (128.0 vs 128)
            "same_top1": float((pd.to_numeric(both["top1_id_ex"], errors="coerce").astype(float)
                                == pd.to_numeric(both["top1_id_sl"], errors="coerce").astype(float)).mean()),
            "only_exhaustive_right": int((ex_right & ~sl_right).sum()),
            "only_shortlist_right": int((sl_right & ~ex_right).sum()),
            "shortlist_median_ms": s["median_ms"], "exhaustive_median_ms": e["median_ms"],
            "speedup": e["median_ms"] / s["median_ms"] if s["median_ms"] else float("nan"),
        })
    return pd.DataFrame(rows)


def corruption_labels_path() -> Path:
    """scripts/03c's labels.csv: the file name, card id and corruptions of every plain crop."""
    return get_config().path("identification_testing", "corrupted_cards_dir") / "labels.csv"


def corruption_table(runs: List[Dict[str, Any]], labels_path: Optional[Path] = None) -> pd.DataFrame:
    """Top-1 per identifier and 03c corruption on the plain crops (metrics.corruption_summary).

    Each identifier run's card rows are joined to labels.csv on the crop file name. If a joined
    row's card id disagrees with labels.csv, the crops were regenerated after the run: the table
    is skipped rather than pairing results with the wrong corruptions.
    """
    plain = [r["cards"] for r in runs if r["meta"]["kind"] == "identifier"
             and r["meta"]["source"] == PLAIN_SOURCE and not r["cards"].empty]
    labels_path = Path(labels_path) if labels_path else corruption_labels_path()
    if not plain or not labels_path.is_file():
        return pd.DataFrame()
    labels = pd.read_csv(labels_path, dtype={"file": str, "corruptions": str})
    cards = pd.concat(plain, ignore_index=True)
    cards = cards[cards["true_id"].notna()].astype({"sample": str})
    joined = cards.merge(labels[["file", "card_id", "corruptions"]], how="left",
                         left_on="sample", right_on="file", validate="many_to_one")
    unmatched = int(joined["file"].isna().sum())
    mismatched = int((joined["file"].notna()
                      & (pd.to_numeric(joined["card_id"], errors="coerce")
                         != pd.to_numeric(joined["true_id"], errors="coerce"))).sum())
    if unmatched or mismatched:
        print(f"Skipping corruptions.csv: {unmatched} crops missing from {labels_path} and "
              f"{mismatched} with a different card id (were the 03c crops regenerated after "
              "this run?)")
        return pd.DataFrame()
    return corruption_summary(joined, group_by=("identifier",))


def _detector_runs(runs: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Per detector, the run that best describes it alone (identifier none, else any)."""
    by_det: Dict[str, Dict[str, Any]] = {}
    for r in runs:
        m = r["meta"]
        if m["kind"] != "pipeline" or r["frames"].empty:
            continue
        current = by_det.get(m["detector"])
        if current is None or (m["identifier"] is None and current["meta"]["identifier"]):
            by_det[m["detector"]] = r
    return by_det


def detector_table(runs: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in _detector_runs(runs).values():
        m = r["meta"]
        row = detection_summary(r["frames"], r["cards"], group_by=("detector",), ci=True).iloc[0].to_dict()
        row.update({
            "device": _device(m),
            "load_ms": _startup(m, "detector_load_ms"),
            "first_call_ms": _startup(m, "detector_first_call_ms"),
            "peak_gpu_mb": m.get("peak_gpu_memory_mb") if m["identifier"] is None else None,
        })
        row["startup_ms"] = row["load_ms"] + row["first_call_ms"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("recall", ascending=False) if rows else pd.DataFrame()


def card_height_edges() -> List[float]:
    """benchmark.yaml evaluation.card_height_bands_px: the card-height band edges for pipelines.csv."""
    return list(get_config().benchmark.get("evaluation", {}).get("card_height_bands_px", [150, 190, 300]))


def pipeline_table(runs: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    edges = card_height_edges()
    for r in runs:
        m, cards, frames = r["meta"], r["cards"], r["frames"]
        if m["kind"] != "pipeline" or m["identifier"] is None or frames.empty:
            continue
        e2e = identification_summary(cards, group_by=("pipeline",), ci=True, cluster="sample").iloc[0]
        found = cards[cards["matched"].fillna(False).astype(bool)]
        found_top1 = (identification_summary(found, group_by=("pipeline",)).iloc[0]["top1"]
                      if not found.empty else float("nan"))
        n_gt = int(frames["n_gt"].sum())
        total = frames["total_ms"].dropna()
        startup = {k: _startup(m, k) for k in ("detector_load_ms", "detector_first_call_ms",
                                               "identifier_load_ms", "identifier_first_call_ms")}
        rows.append({
            "detector": m["detector"],
            "identifier": m["identifier"],
            "frames": len(frames),
            "cards": n_gt,
            "recall": frames["n_matched"].sum() / n_gt if n_gt else float("nan"),
            **dict(zip(("recall_lo", "recall_hi"), ratio_ci(frames["n_matched"], frames["n_gt"]))),
            "e2e_top1": e2e["top1"],          # labelled cards found AND named right
            "e2e_top1_lo": e2e["top1_lo"],    # error bars resample whole scenes
            "e2e_top1_hi": e2e["top1_hi"],
            "e2e_top5": e2e["top5"],
            "e2e_top5_lo": e2e.get("top5_lo"),
            "e2e_top5_hi": e2e.get("top5_hi"),
            "e2e_name_top1": e2e["name_top1"],
            "found_top1": found_top1,         # of the cards the detector found
            "conf_precision": e2e["conf_precision"],
            "fp_confident": e2e["fp_confident"],
            "detect_median_ms": float(frames["detect_ms"].median()),
            "identify_median_ms_card": _stat(m, "identify", "median_ms"),
            "identify_median_ms_frame": float(frames["identify_ms"].median()),
            "total_median_ms": float(total.median()) if len(total) else float("nan"),
            "total_p95_ms": float(np.percentile(total, 95)) if len(total) else float("nan"),
            "fps": 1000.0 / float(total.median()) if len(total) and total.median() > 0 else float("nan"),
            **startup,
            "startup_ms": float(np.nansum(list(startup.values()))),
            "peak_gpu_mb": m.get("peak_gpu_memory_mb"),
            "device": _device(m),
            # by card height in the frame and by crop orientation (runs logged before these
            # columns existed leave them out)
            **size_orientation_summary(cards, edges),
        })
    return (pd.DataFrame(rows).sort_values(["e2e_top1", "total_median_ms"], ascending=[False, True])
            if rows else pd.DataFrame())


def startup_table(runs: List[Dict[str, Any]]) -> pd.DataFrame:
    """One row per model: load, cold first call, warm median and how much slower cold is."""
    seen: Dict[tuple, Dict[str, Any]] = {}

    def add(kind: str, name: str, device: str, load: float, first: float, warm: float) -> None:
        if (kind, name) in seen or (load != load and first != first):
            return
        seen[(kind, name)] = {"kind": kind, "model": name, "device": device, "load_ms": load,
                              "first_call_ms": first, "startup_ms": load + first,
                              "warm_median_ms": warm,
                              "cold_vs_warm": first / warm if warm and warm == warm else float("nan")}

    for r in runs:  # identifier-only runs on plain crops first: the cleanest measurement
        m = r["meta"]
        if m["kind"] == "identifier" and m["source"] == PLAIN_SOURCE:
            add("identifier", m["identifier"], _device(m), _startup(m, "load_ms"),
                _startup(m, "first_call_ms"), _stat(m, "identify", "median_ms"))
    for r in _detector_runs(runs).values():  # the detector-alone run: its device is its own
        m = r["meta"]
        add("detector", m["detector"], _device(m), _startup(m, "detector_load_ms"),
            _startup(m, "detector_first_call_ms"), _stat(m, "detect", "median_ms"))
    for r in runs:
        m = r["meta"]
        if m["kind"] == "identifier":
            add("identifier", m["identifier"], _device(m), _startup(m, "load_ms"),
                _startup(m, "first_call_ms"), _stat(m, "identify", "median_ms"))
        elif m["kind"] == "pipeline":
            if m["identifier"]:
                add("identifier", m["identifier"], _device(m), _startup(m, "identifier_load_ms"),
                    _startup(m, "identifier_first_call_ms"), _stat(m, "identify", "median_ms"))
    df = pd.DataFrame(seen.values())
    return df.sort_values(["kind", "startup_ms"]) if not df.empty else df


def latency_table(runs: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in runs:
        m = r["meta"]
        stages = dict(m.get("latency", {}))
        if not r["frames"].empty and "total_ms" in r["frames"]:
            stages["frame_total"] = latency_stats(r["frames"]["total_ms"])
        for stage, stats in stages.items():
            rows.append({"run": r["name"], "kind": m["kind"], "source": m["source"],
                         "detector": m.get("detector"), "identifier": m.get("identifier"),
                         "device": _device(m), "stage": stage, **stats})
    return pd.DataFrame(rows)


def summarize(raw_dir: Path, out_dir: Path, args: argparse.Namespace) -> None:
    runs = load_runs(raw_dir)
    if not runs:
        print(f"No runs saved in {raw_dir}: nothing to summarize")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "identifiers": identifier_table(runs),
        "detectors": detector_table(runs),
        "pipelines": pipeline_table(runs),
        "startup": startup_table(runs),
        "latency": latency_table(runs),
        "corruptions": corruption_table(runs),
        "exhaustive": exhaustive_table(runs),
    }
    tables["sweeps"], tables["sweeps_top1"], tables["sweeps_top5"] = sweep_tables(runs)
    for name, df in tables.items():
        if not df.empty:
            df.to_csv(out_dir / f"{name}.csv", index=False)

    first = runs[0]["meta"]
    (out_dir / "run.json").write_text(json.dumps({
        "run_name": args.run_name,
        "summarized": _dt.datetime.now().isoformat(timespec="seconds"),
        "runs": len(runs),
        "git_commit": first.get("git_commit"),
        "hardware": first.get("hardware"),
        "arguments": {k: v for k, v in vars(args).items()},
    }, indent=2, default=str), encoding="utf-8")

    show = {
        "identifiers": ["identifier", "device", "n", "top1", "top1_lo", "top1_hi", "name_top1",
                        "conf_precision", "shortlist_recall", "median_ms", "p95_ms", "load_ms", "peak_gpu_mb"],
        "detectors": ["detector", "device", "frames", "precision", "recall", "mean_iou",
                      "empty_with_detections", "median_ms", "p95_ms", "fps", "load_ms",
                      "first_call_ms"],
        "pipelines": ["detector", "identifier", "recall", "e2e_top1", "found_top1",
                      "detect_median_ms", "identify_median_ms_frame", "total_median_ms",
                      "total_p95_ms", "fps", "startup_ms"],
        "startup": ["kind", "model", "device", "load_ms", "first_call_ms", "warm_median_ms",
                    "cold_vs_warm"],
        "sweeps_top1": None,
        "sweeps_top5": None,
        "exhaustive": ["identifier", "n", "shortlist_top1", "exhaustive_top1", "same_top1",
                       "only_exhaustive_right", "only_shortlist_right", "shortlist_median_ms",
                       "exhaustive_median_ms", "speedup"],
        "corruptions": ["identifier", "corruption", "n_with", "top1_with", "top1_without",
                        "raw_diff", "adjusted_effect"],
    }
    with pd.option_context("display.width", 200, "display.max_columns", 30,
                           "display.float_format", "{:,.3f}".format):
        for name, cols in show.items():
            df = tables[name]
            if df.empty:
                continue
            print(f"\n== {name} ==")
            print((df[[c for c in cols if c in df]] if cols else df).to_string(index=False))
    print(f"\nSummary tables -> {out_dir}")


# ==============================================================================
# Main
# ==============================================================================

def main() -> None:
    args = parse_args()
    cfg = get_config()
    raw_dir = cfg.path("evaluation", "raw_logs_dir") / args.run_name
    out_dir = cfg.path("evaluation", "summary_tables_dir") / args.run_name

    if not args.summarize_only:
        raw_dir.mkdir(parents=True, exist_ok=True)
        db = CardDatabase()
        try:
            run(args, db, raw_dir)
        except KeyboardInterrupt:
            print(f"\nInterrupted. Finished runs are saved; carry on with:\n"
                  f"  python scripts/04a_run_benchmark.py --run-name {args.run_name} --resume")
            sys.exit(130)
        if args.dry_run:
            if not any(raw_dir.iterdir()):
                raw_dir.rmdir()
            return
    elif not raw_dir.is_dir():
        raise SystemExit(f"No raw logs at {raw_dir}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # empty slices in partial runs
        summarize(raw_dir, out_dir, args)


if __name__ == "__main__":
    main()
