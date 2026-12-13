"""Cold startup and RAM of every detector / identifier, each in its own fresh process.

    python scripts/04b_measure_startup.py                                   # live models, 5 repeats
    python scripts/04b_measure_startup.py --models dinov3,dinov3_cpu --repeats 10
    python scripts/04b_measure_startup.py --between-runs "<command that empties the file cache>"
    python scripts/04b_measure_startup.py --run-name startup_1212 --resume    # carry on after Ctrl-C
    python scripts/04b_measure_startup.py --run-name startup_1212 --summarize-only
    python scripts/04b_measure_startup.py --dry-run                           # print the plan

Why a separate script: 04a_run_benchmark.py measures steady-state speed in one long process.
It pays the one-off costs (imports, CUDA context, cuBLAS / cuDNN) before timing anything, warms
every model up, and loads models one after another, so later ones start on a warm disk cache.
That's right for comparing models, but it hides what a user waits for when an app starts. Here
every measurement is a new Python process that loads exactly one model, with nothing paid ahead.

Each child process times, in order (time.perf_counter, GPU synced where a GPU is involved):
  * interpreter_ms:  process creation (psutil) -> this script's first line: Python itself
  * import_ms:       src + the harness (torch, OpenCV, pandas), shared by every model
  * device_init_ms:  GPU models only: CUDA / MPS context and a first tiny kernel (0 on the CPU)
  * db_ms:           identifiers only: the SQLite catalog (detectors don't need it)
  * load_ms:         building the model: its own library imports, weights, index, ONNX sessions
  * first_call_ms:   the cold first inference (cuBLAS / cuDNN and lazy CUDA modules land here)
  * warm_median_ms:  median of --warm-calls more calls, for comparison
  startup_ms = import + device_init + db + load + first_call   (script start -> first result)
  process_ms = interpreter + startup                           (process start -> first result)

and RAM (psutil resident memory, MiB) before / after each stage plus the process peak
(Windows peak working set; ru_maxrss elsewhere), and GPU memory resident after load / peak.
Test inputs (one 03c crop or one 02b test scene) are read before the model loads, untimed.

Disk cache: by default every model is first run once and thrown away ("prime"), so all repeats
see the same warm file cache. To measure true cold reads, clear the OS file cache before each
child with --between-runs (Windows: RAMMap -Ew, needs admin; Linux: drop_caches; macOS: purge);
priming is then skipped. Repeats run in a fresh shuffled order each round (--seed).

Output (paths.yaml evaluation.*):
    results/raw_logs/<run>/startup/<model>__r<k>.json   one child each (r0 = prime, not counted)
    results/summary_tables/<run>/
        startup_cold.csv          one row per counted child
        startup_cold_summary.csv  per model: median (min-max) stages, RAM, GPU memory; for
                                  dinov3 / radio, the extra GPU startup vs. the *_cpu twin, the
                                  time saved per card and the cards until the GPU pays off
        startup_cold.json         arguments, hardware, git commit
"""
from __future__ import annotations

import time

T0 = time.perf_counter()  # as early as possible: interpreter_ms ends here
T0_WALL = time.time()

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import psutil  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# Kept in step with src/evaluation/harness.py (checked by tests/test_evaluation.py), but not
# imported from it: importing the harness pulls in torch, which is one of the things timed here.
DETECTORS = ["classical", "yolo_obb"]
IDENTIFIERS = ["ocr", "phash", "sift", "orb", "sift_exhaustive", "orb_exhaustive",
               "dinov3", "radio", "dinov3_cpu", "radio_cpu"]
LIVE_MODELS = [n for n in IDENTIFIERS if not n.endswith("_exhaustive")] + DETECTORS
GPU_MODELS = {"dinov3", "radio", "yolo_obb"}  # run on benchmark.yaml's runtime device
CPU_TWINS = {"dinov3": "dinov3_cpu", "radio": "radio_cpu"}  # same model forced onto the CPU
EXHAUSTIVE_WARM_CALLS = 2  # *_exhaustive take seconds per call


# ==============================================================================
# Memory helpers
# ==============================================================================

def rss_mb(proc: psutil.Process) -> float:
    """Resident memory of the process right now, in MiB."""
    return proc.memory_info().rss / 2**20


def peak_rss_mb(proc: psutil.Process) -> float:
    """Most resident memory the process has held since it started, in MiB."""
    info = proc.memory_info()
    if hasattr(info, "peak_wset"):  # Windows
        return info.peak_wset / 2**20
    import resource  # macOS / Linux

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 1024  # bytes on macOS, KiB on Linux


# ==============================================================================
# Child: one model, one fresh process
# ==============================================================================

def measure(model: str, warm_calls: int) -> dict[str, Any]:
    """Load `model` in this (fresh) process and time every startup stage."""
    proc = psutil.Process()
    out: dict[str, Any] = {"model": model,
                           "kind": "detector" if model in DETECTORS else "identifier",
                           "interpreter_ms": (T0_WALL - proc.create_time()) * 1000,
                           "ram_start_mb": rss_mb(proc)}

    def since(t: float) -> float:
        return (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    import src  # noqa: F401  (sets the MPS fallback before torch loads)
    from src.evaluation.harness import (
        _git_commit,
        build_detector,
        build_identifier,
        load_corrupted_cards,
        load_scenes,
    )
    from src.evaluation.metrics import peak_memory_mb, reset_peak_memory
    from src.utils.config import get_config
    from src.utils.db import CardDatabase
    from src.utils.device import get_device, get_hardware_info, sync_device
    out["import_ms"] = since(t)
    out["ram_after_import_mb"] = rss_mb(proc)
    logging.getLogger("RapidOCR").addFilter(lambda record: record.levelno >= logging.ERROR)

    import torch

    cfg = get_config()
    device = (get_device(str(cfg.benchmark["runtime"]["device"])) if model in GPU_MODELS
              else torch.device("cpu"))
    out["device"] = str(device)
    t = time.perf_counter()
    if device.type != "cpu":
        torch.zeros(1, device=device).add_(1)
        sync_device(device)
    out["device_init_ms"] = since(t)

    t = time.perf_counter()
    db = CardDatabase()
    db_ms = since(t)
    out["db_ms"] = db_ms if out["kind"] == "identifier" else 0.0

    # Inputs, untimed: one 03c crop for identifiers, one 02b test scene for detectors
    if out["kind"] == "identifier":
        sample = load_corrupted_cards(db, limit=1)[0].load()
    else:
        sample = load_scenes(db, "test", limit=1)[0].load()
    out["ram_before_load_mb"] = rss_mb(proc)

    gpu = device if device.type != "cpu" else None
    reset_peak_memory(gpu)
    t = time.perf_counter()
    if out["kind"] == "identifier":
        built = build_identifier(model, db, cfg)
        call = built.identify
    else:
        built = build_detector(model, cfg)
        call = built.detect_and_rectify
    if gpu is not None:
        sync_device(gpu)
    out["load_ms"] = since(t)
    out["ram_after_load_mb"] = rss_mb(proc)
    if gpu is not None and gpu.type == "cuda":
        out["gpu_resident_mb"] = torch.cuda.memory_allocated(gpu) / 2**20

    def timed_call() -> float:
        t = time.perf_counter()
        call(sample)
        if gpu is not None:
            sync_device(gpu)
        return since(t)

    out["first_call_ms"] = timed_call()
    out["ram_after_first_mb"] = rss_mb(proc)

    n = min(warm_calls, EXHAUSTIVE_WARM_CALLS) if model.endswith("_exhaustive") else warm_calls
    warm = sorted(timed_call() for _ in range(n))
    out["warm_calls"] = n
    out["warm_median_ms"] = (warm[(n - 1) // 2] + warm[n // 2]) / 2 if n else math.nan
    out["ram_after_warm_mb"] = rss_mb(proc)
    out["ram_peak_mb"] = peak_rss_mb(proc)
    out["gpu_peak_mb"] = peak_memory_mb(gpu)

    out["startup_ms"] = sum(out[k] for k in ("import_ms", "device_init_ms", "db_ms", "load_ms",
                                             "first_call_ms"))
    out["process_ms"] = out["interpreter_ms"] + out["startup_ms"]
    out["ram_load_mb"] = out["ram_after_load_mb"] - out["ram_before_load_mb"]
    out["ram_model_mb"] = out["ram_after_warm_mb"] - out["ram_before_load_mb"]
    out["hardware"] = get_hardware_info(gpu or torch.device("cpu"))
    out["git_commit"] = _git_commit()
    return out


def child_main(model: str, out_path: Path, warm_calls: int) -> None:
    warnings.simplefilter("ignore")
    try:
        result = measure(model, warm_calls)
        code = 0
    except Exception as exc:  # report it to the parent instead of a bare traceback
        result = {"model": model, "error": f"{type(exc).__name__}: {exc}",
                  "traceback": traceback.format_exc()}
        code = 1
    out_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    sys.exit(code)


# ==============================================================================
# Parent: plan, launch children, summarize
# ==============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default="live",
                   help="live (default: every live identifier + both detectors), all (adds "
                        "*_exhaustive), or a comma list")
    p.add_argument("--repeats", type=int, default=5, help="counted runs per model (default 5)")
    p.add_argument("--warm-calls", type=int, default=20,
                   help="warm calls after the first, for warm_median_ms (default 20)")
    p.add_argument("--between-runs", default=None,
                   help="shell command run before every child, e.g. one that empties the OS "
                        "file cache; turns off priming")
    p.add_argument("--no-prime", action="store_true",
                   help="skip the thrown-away first run of each model")
    p.add_argument("--seed", type=int, default=0, help="shuffle seed for the run order")
    p.add_argument("--timeout", type=float, default=900, help="seconds per child (default 900)")
    p.add_argument("--run-name", default=None, help="default: startup_<start time>")
    p.add_argument("--resume", action="store_true", help="keep finished children, run the rest")
    p.add_argument("--summarize-only", action="store_true", help="rebuild the tables only")
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    p.add_argument("--child", default=None, help=argparse.SUPPRESS)
    p.add_argument("--out", default=None, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.child:
        return args

    if (args.resume or args.summarize_only) and not args.run_name:
        p.error("--resume and --summarize-only need --run-name")
    args.run_name = args.run_name or _dt.datetime.now().strftime("startup_%Y%m%d_%H%M%S")
    presets = {"live": LIVE_MODELS, "all": IDENTIFIERS + DETECTORS}
    names = presets.get(args.models) or [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in names if m not in IDENTIFIERS + DETECTORS]
    if unknown:
        p.error(f"unknown models: {', '.join(unknown)}")
    args.models = list(dict.fromkeys(names))
    args.prime = not args.no_prime and not args.between_runs
    return args


def cache_label(args: argparse.Namespace) -> str:
    if args.between_runs:
        return "after --between-runs"
    return "warm (primed)" if args.prime else "unprimed"


def plan_jobs(args: argparse.Namespace) -> list[tuple[str, int]]:
    """(model, repeat) in run order: primes first (repeat 0), then each round shuffled."""
    rng = random.Random(args.seed)
    jobs = [(m, 0) for m in args.models] if args.prime else []
    for r in range(1, args.repeats + 1):
        order = list(args.models)
        rng.shuffle(order)
        jobs += [(m, r) for m in order]
    return jobs


def run_children(args: argparse.Namespace, raw_dir: Path) -> None:
    jobs = plan_jobs(args)
    done = {p.stem for p in raw_dir.glob("*.json")} if raw_dir.is_dir() else set()
    if done and not args.resume and not args.dry_run:
        raise SystemExit(f"{raw_dir} already holds {len(done)} runs: add --resume to carry on, "
                         "or pick a new --run-name")
    todo = [(m, r) for m, r in jobs if f"{m}__r{r}" not in done]
    print(f"Run '{args.run_name}': {len(todo)} child processes to do"
          + (f", {len(jobs) - len(todo)} already saved" if len(todo) < len(jobs) else "")
          + f" | cache: {cache_label(args)}")
    if args.dry_run:
        for m, r in todo:
            print(f"  {m}  r{r}" + ("  (prime, not counted)" if r == 0 else ""))
        return
    raw_dir.mkdir(parents=True, exist_ok=True)
    for i, (model, rep) in enumerate(todo, 1):
        if args.between_runs:
            subprocess.run(args.between_runs, shell=True, check=False)
        out = raw_dir / f"{model}__r{rep}.json"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--child", model, "--out", str(out),
               "--warm-calls", str(args.warm_calls)]
        label = f"[{i}/{len(todo)}] {model} r{rep}" + (" (prime)" if rep == 0 else "")
        try:
            done_proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout,
                                       cwd=REPO, check=False)
        except subprocess.TimeoutExpired:
            out.write_text(json.dumps({"model": model, "error": f"timeout after {args.timeout} s"}),
                           encoding="utf-8")
            print(f"{label}: timed out")
            continue
        if not out.is_file():
            out.write_text(json.dumps({"model": model, "error": "child wrote no result",
                                       "stderr": done_proc.stderr[-2000:]}), encoding="utf-8")
        result = json.loads(out.read_text(encoding="utf-8"))
        result.update({"repeat": rep, "order": i, "cache": cache_label(args)})
        out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        if "error" in result:
            print(f"{label}: FAILED {result['error']}")
        else:
            print(f"{label}: startup {result['startup_ms']:,.0f} ms "
                  f"(load {result['load_ms']:,.0f}, first call {result['first_call_ms']:,.0f}) | "
                  f"RAM +{result['ram_model_mb']:,.0f} MiB, peak {result['ram_peak_mb']:,.0f} MiB")


STAGES = ["interpreter_ms", "import_ms", "device_init_ms", "db_ms", "load_ms", "first_call_ms",
          "startup_ms", "process_ms", "warm_median_ms"]
MEMORY = ["ram_after_import_mb", "ram_load_mb", "ram_model_mb", "ram_peak_mb", "gpu_resident_mb",
          "gpu_peak_mb"]


def summarize(raw_dir: Path, out_dir: Path, args: argparse.Namespace) -> None:
    import pandas as pd

    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(raw_dir.glob("*.json"))]
    if not rows:
        print(f"No runs saved in {raw_dir}: nothing to summarize")
        return
    failed = [r for r in rows if "error" in r]
    for r in failed:
        print(f"  failed: {r['model']} r{r.get('repeat')}: {r['error']}")
    counted = [r for r in rows if "error" not in r and r.get("repeat", 1) > 0]
    if not counted:
        print("No successful counted runs to summarize")
        return
    hardware, commit = counted[0].get("hardware"), counted[0].get("git_commit")
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("hardware", "git_commit")}
                       for r in counted])
    for col in STAGES + MEMORY:
        if col not in df:
            df[col] = float("nan")
    df = df.sort_values(["kind", "model", "repeat"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["model", "kind", "device", "repeat", "order", "cache"] + STAGES + \
        ["ram_start_mb", "ram_after_import_mb", "ram_before_load_mb", "ram_after_load_mb",
         "ram_after_first_mb", "ram_after_warm_mb"] + MEMORY[1:] + ["warm_calls"]
    df[[c for c in cols if c in df]].to_csv(out_dir / "startup_cold.csv", index=False)

    grouped = df.groupby(["kind", "model", "device"], sort=False)
    summary = grouped[STAGES + MEMORY].median()
    summary["startup_min_ms"] = grouped["startup_ms"].min()
    summary["startup_max_ms"] = grouped["startup_ms"].max()
    summary["n"] = grouped.size()
    summary = summary.reset_index()

    # When does the GPU pay off? Extra startup over the CPU twin / time saved per card.
    for gpu_name, cpu_name in CPU_TWINS.items():
        g, c = summary[summary["model"] == gpu_name], summary[summary["model"] == cpu_name]
        if g.empty or c.empty or str(g["device"].iloc[0]) == "cpu":
            continue
        extra = float(g["startup_ms"].iloc[0] - c["startup_ms"].iloc[0])
        saving = float(c["warm_median_ms"].iloc[0] - g["warm_median_ms"].iloc[0])
        cards = 0 if extra <= 0 else (math.ceil(extra / saving) if saving > 0 else float("nan"))
        summary.loc[g.index, ["cpu_twin", "gpu_extra_startup_ms", "saving_per_card_ms",
                              "breakeven_cards"]] = [cpu_name, extra, saving, cards]
    summary = summary.sort_values(["kind", "startup_ms"])
    summary.to_csv(out_dir / "startup_cold_summary.csv", index=False)

    (out_dir / "startup_cold.json").write_text(json.dumps({
        "run_name": args.run_name,
        "summarized": _dt.datetime.now().isoformat(timespec="seconds"),
        "children": len(rows), "counted": len(counted), "failed": len(failed),
        "cache": counted[0].get("cache"),
        "git_commit": commit, "hardware": hardware,
        "arguments": {k: v for k, v in vars(args).items() if k not in ("child", "out")},
    }, indent=2, default=str), encoding="utf-8")

    show = ["model", "device", "n", "import_ms", "device_init_ms", "load_ms", "first_call_ms",
            "startup_ms", "warm_median_ms", "ram_model_mb", "ram_peak_mb", "gpu_peak_mb",
            "breakeven_cards"]
    with pd.option_context("display.width", 220, "display.max_columns", 30,
                           "display.float_format", "{:,.1f}".format):
        print("\n== startup_cold_summary (medians) ==")
        print(summary[[c for c in show if c in summary]].to_string(index=False))
    print(f"\nSummary tables -> {out_dir}")


def main() -> None:
    args = parse_args()
    if args.child:
        child_main(args.child, Path(args.out), args.warm_calls)
        return
    from src.utils.config import get_config

    cfg = get_config()
    raw_dir = cfg.path("evaluation", "raw_logs_dir") / args.run_name / "startup"
    out_dir = cfg.path("evaluation", "summary_tables_dir") / args.run_name
    if not args.summarize_only:
        try:
            run_children(args, raw_dir)
        except KeyboardInterrupt:
            print(f"\nInterrupted. Finished runs are saved; carry on with:\n"
                  f"  python scripts/04b_measure_startup.py --run-name {args.run_name} --resume")
            sys.exit(130)
        if args.dry_run:
            return
    elif not raw_dir.is_dir():
        raise SystemExit(f"No raw logs at {raw_dir}")
    summarize(raw_dir, out_dir, args)


if __name__ == "__main__":
    main()
