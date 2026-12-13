"""Benchmark harness: feeds identical inputs to every pipeline and logs one row per card.

Two kinds of run, both returning a RunResult (raw rows plus run metadata):

  * Identifier only: `run_identifier` on CropSamples, rectified card crops with a known card.
    Sources: scripts/03c's corrupted crops (`load_corrupted_cards`), optionally pushed through
    one benchmark.yaml corruption sweep level (`sweep`).
  * Detector + identifier: `run_pipeline` on Scenes, whole frames with every card's corners and
    id. Source: scripts/02b's held-out test split (`load_scenes`). Each detection is matched to
    a labelled card (polygon IoU >= metrics.MATCH_IOU); matched crops are identified and scored
    against that card, unmatched labelled cards count as misses, and unmatched detections are
    logged as negatives (true_id empty) to check each identifier's `confident` flag.

Each run first spends `warmup` untimed passes (benchmark.yaml runtime.warmup_frames) so GPU
kernels, caches and lazy loads don't land in the first timings. Startup is measured too:
`load_ms` (building the model: weights, index, session) and `first_call_ms` (the cold first
inference, before any warm-up), both in meta["startup"]. Times come from StageTimer,
which syncs the models' GPUs around every stage. `run_identifiers` / `run_pipelines` build one
model at a time and free its GPU memory (clear_memory) before the next one loads.

RunResult.save() writes, under paths.yaml evaluation.raw_logs_dir:
    <name>.cards.csv    one row per card: true card, ranked predictions, rank, confident, ms
    <name>.frames.csv   detector runs only: one row per frame (cards found, detect / total ms)
    <name>.meta.json    pipeline, source, hardware (get_hardware_info), peak GPU memory,
                        latency summary, git commit and the benchmark.yaml it ran with
"""
from __future__ import annotations

if __name__ == "__main__":  # library module: import it, don't run it
    raise SystemExit("src/evaluation/harness.py is a library module and can't be run on its own. "
                     "Import it (from src.evaluation.harness import ...) or run a script in scripts/.")

import csv
import datetime as _dt
import functools
import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import cv2
import numpy as np
import pandas as pd

from src.detection.base import BaseDetector, DetectedCard
from src.evaluation.metrics import (
    MATCH_IOU,
    card_height_px,
    crop_rotation,
    match_detections,
    name_rank,
    peak_memory_mb,
    rank_of,
    reset_peak_memory,
)
from src.identification.base import BaseIdentifier, IdentificationResult
from src.utils.config import ProjectConfig, get_config
from src.utils.corruptions import Corruptor
from src.utils.db import CardDatabase
from src.utils.device import clear_memory, get_device, get_hardware_info, sync_device
from src.utils.timer import StageTimer

DETECTORS = ["classical", "yolo_obb"]
IDENTIFIERS = ["ocr", "phash", "sift", "orb", "sift_exhaustive", "orb_exhaustive",
               "dinov3", "radio", "dinov3_cpu", "radio_cpu"]
DETECT_WIDTH = 960  # classical detector searches a copy this wide; cards are still cut at full res


# ==============================================================================
# Building detectors and identifiers by name
# ==============================================================================

def build_detector(name: str, cfg: Optional[ProjectConfig] = None,
                   detect_width: int = DETECT_WIDTH) -> BaseDetector:
    """Lazy-load the requested Stage 1 detector."""
    cfg = cfg or get_config()
    if name == "classical":
        from src.detection.classical import ClassicalDetector
        return ClassicalDetector(cfg.camera, cfg.benchmark, detect_width=detect_width)
    if name == "yolo_obb":
        from src.detection.yolo_obb import YOLOOBBDetector
        return YOLOOBBDetector(cfg.paths, cfg.camera, cfg.benchmark)
    raise ValueError(f"Unknown detector: {name}")


def build_identifier(name: str, db: CardDatabase, cfg: Optional[ProjectConfig] = None,
                     threads: int = -1) -> BaseIdentifier:
    """Lazy-load the requested Stage 2 identifier (threads caps OCR's CPU cores; -1 = all)."""
    cfg = cfg or get_config()
    if name == "ocr":
        from src.identification.ocr import OCRIdentifier
        return OCRIdentifier(db, cfg.paths, cfg.camera, cfg.benchmark, threads=threads)
    if name == "phash":
        from src.identification.phash import PHashIdentifier
        return PHashIdentifier(db, cfg.paths, cfg.benchmark)
    if name in ("sift", "orb", "sift_exhaustive", "orb_exhaustive"):
        # <algorithm>_exhaustive matches every card instead of using the FAISS shortlist
        from src.identification.features import FeatureIdentifier
        algorithm, _, exhaustive = name.partition("_")
        return FeatureIdentifier(db, cfg.paths, cfg.benchmark, algorithm=algorithm,
                                 search="exhaustive" if exhaustive else "shortlist")
    if name in ("dinov3", "radio", "dinov3_cpu", "radio_cpu"):
        # <model> runs on benchmark.yaml's device (auto: CUDA / Apple GPU / CPU);
        # <model>_cpu forces the CPU, to compare against the GPU side by side
        from src.identification.foundation import FoundationIdentifier
        model, _, cpu = name.partition("_")
        return FoundationIdentifier(db, cfg.paths, cfg.benchmark, model_name=model,
                                    device="cpu" if cpu else None)
    raise ValueError(f"Unknown identifier: {name}")


def model_device(model: Any) -> Optional[Any]:
    """The PyTorch device a detector / identifier runs on, or None for CPU-only ones."""
    device = getattr(model, "device", None)
    return None if device is None or str(device).startswith("cpu") else device


def build_timed(build: Callable[[], Any]) -> Tuple[Any, float]:
    """Call build() and return (model, ms it took), waiting for any GPU copy to finish."""
    start = time.perf_counter_ns()
    model = build()
    device = model_device(model)
    if device is not None:
        sync_device(device)
    return model, (time.perf_counter_ns() - start) / 1e6


# ==============================================================================
# Inputs
# ==============================================================================

def _read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image '{path}'")
    return image


@dataclass
class CropSample:
    """A rectified card crop with the card it shows (true_id None: a card the catalog lacks).

    The pixels come from `image`, else `make()` (built on every load, e.g. a sweep level), else
    the file at `path`.
    """

    sample_id: str
    true_id: Optional[int]
    path: Optional[Path] = None
    image: Optional[np.ndarray] = field(default=None, repr=False)
    meta: Dict[str, Any] = field(default_factory=dict)
    make: Optional[Callable[[], np.ndarray]] = field(default=None, repr=False)

    def load(self) -> np.ndarray:
        if self.image is not None:
            return self.image
        if self.make is not None:
            return self.make()
        return _read_image(self.path)


@dataclass
class SceneCard:
    """One labelled card in a scene: its full outline (even where covered) and id."""

    quad: np.ndarray
    true_id: Optional[int]


@dataclass
class Scene:
    """A whole frame with every card in it labelled."""

    sample_id: str
    path: Path
    cards: List[SceneCard]
    meta: Dict[str, Any] = field(default_factory=dict)

    def load(self) -> np.ndarray:
        return _read_image(self.path)


def load_corrupted_cards(db: CardDatabase, directory: Optional[Path] = None,
                         limit: Optional[int] = None) -> List[CropSample]:
    """scripts/03c's crops (paths.yaml identification_testing.corrupted_cards_dir/labels.csv)."""
    cfg = get_config()
    directory = Path(directory) if directory else cfg.path("identification_testing",
                                                           "corrupted_cards_dir")
    labels = directory / "labels.csv"
    if not labels.is_file():
        raise FileNotFoundError(f"No {labels}: run `python scripts/03c_generate_corrupted_cards.py`")
    samples = []
    with labels.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            card_id = int(row["card_id"]) if row["card_id"] else None
            if card_id is not None and db.get_by_id(card_id) is None:
                card_id = None  # catalog was rebuilt without this card: treat it as unknown
            samples.append(CropSample(sample_id=row["file"], true_id=card_id,
                                      path=directory / row["file"],
                                      meta={"corruptions": row.get("corruptions", "")}))
            if limit and len(samples) >= limit:
                break
    return samples


def load_scenes(db: CardDatabase, split: str = "test", dataset_dir: Optional[Path] = None,
                limit: Optional[int] = None) -> List[Scene]:
    """scripts/02b's scenes of one split, from <dataset_dir>/<split>_scenes.jsonl.

    Card ids come from each card's reference scan, matched to the catalog by file name (the
    manifest stores the scan's absolute path at generation time).
    """
    cfg = get_config()
    dataset_dir = Path(dataset_dir) if dataset_dir else cfg.path("detector_training", "dataset_dir")
    manifest = dataset_dir / f"{split}_scenes.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(f"No {manifest}: run `python scripts/02b_generate_detector_scenes.py`")
    id_by_file = {Path(r.image_path).name: r.id for r in db.all_records()}
    images_dir = dataset_dir / split / "images"

    scenes = []
    with manifest.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            matches = list(images_dir.glob(f"{record['scene']}.*"))
            if not matches:
                raise FileNotFoundError(f"Scene image {record['scene']} missing from {images_dir}")
            cards = [SceneCard(quad=np.asarray(c["quad"], np.float32).reshape(4, 2),
                               true_id=id_by_file.get(Path(c["scan"]).name))
                     for c in record["cards"]]
            scenes.append(Scene(sample_id=record["scene"], path=matches[0], cards=cards,
                                meta={"layout": record.get("layout"),
                                      "tilted": record.get("tilted"),
                                      "occluders": len(record.get("occluders", []))}))
            if limit and len(scenes) >= limit:
                break
    return scenes


def sweep(samples: Iterable[CropSample], kind: str, level: float,
          seed: int = 0) -> Iterator[CropSample]:
    """The crops with one corruption at one strength (Corruptor.apply_sweep).

    Each crop's random draws (tilt axis, glare position, occluder shape) are seeded from
    (seed, kind, sample), not the level, so a sweep changes only the strength from level to level.
    The corruption is applied on load, so a long sweep list holds no images in memory, and every
    load of a sample gives the same pixels.
    """
    for sample in samples:
        yield CropSample(sample_id=sample.sample_id, true_id=sample.true_id,
                         make=functools.partial(_swept, sample, kind, level, seed),
                         meta={**sample.meta, "corruption": kind, "level": level})


def _swept(sample: CropSample, kind: str, level: float, seed: int) -> np.ndarray:
    return Corruptor(f"{seed}:{kind}:{sample.sample_id}").apply_sweep(sample.load(), kind, level)


# ==============================================================================
# Results
# ==============================================================================

def _git_commit() -> Optional[str]:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=get_config().root_dir,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


@dataclass
class RunResult:
    """Raw rows of one run, ready for metrics.identification_summary / detection_summary."""

    name: str
    cards: List[Dict[str, Any]]
    frames: List[Dict[str, Any]]
    meta: Dict[str, Any]

    def cards_df(self) -> pd.DataFrame:
        df = pd.DataFrame(self.cards)
        # Nullable ints: an empty id would otherwise turn the column to floats (2071.0)
        for col in ("true_id", "top1_id", "gt_index", "orientation"):
            if col in df:
                df[col] = df[col].astype("Int64")
        return df

    def frames_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.frames)

    def save(self, out_dir: Optional[Path] = None) -> Path:
        """Write <name>.cards.csv, <name>.frames.csv (if any) and <name>.meta.json; returns out_dir."""
        out_dir = Path(out_dir) if out_dir else get_config().path("evaluation", "raw_logs_dir")
        out_dir.mkdir(parents=True, exist_ok=True)
        self.cards_df().to_csv(out_dir / f"{self.name}.cards.csv", index=False)
        if self.frames:
            self.frames_df().to_csv(out_dir / f"{self.name}.frames.csv", index=False)
        (out_dir / f"{self.name}.meta.json").write_text(
            json.dumps(self.meta, indent=2, default=str), encoding="utf-8")
        return out_dir


# ==============================================================================
# Harness
# ==============================================================================

class Harness:
    """Runs pipelines over identical inputs and logs what each one predicted and how fast.

    Args:
        db: the card catalog (ids -> names, for name-level accuracy).
        cfg: project configs; benchmark.yaml supplies warmup_frames, top_k and the device.
        warmup: untimed passes before timing; default benchmark.yaml runtime.warmup_frames.
        progress: called as progress(done, total) after each timed sample (e.g. a tqdm update).
    """

    def __init__(self, db: CardDatabase, cfg: Optional[ProjectConfig] = None,
                 warmup: Optional[int] = None,
                 progress: Optional[Callable[[int, int], None]] = None) -> None:
        self.db = db
        self.cfg = cfg or get_config()
        runtime = self.cfg.benchmark["runtime"]
        self.warmup = int(runtime["warmup_frames"]) if warmup is None else int(warmup)
        self.top_k = max(int(k) for k in runtime["top_k"])
        self.progress = progress

    # ---- helpers ----------------------------------------------------------------

    def _name(self, card_id: Optional[int]) -> Optional[str]:
        record = self.db.get_by_id(card_id) if card_id is not None else None
        return record.simple_name if record else None

    def _identify_row(self, identifier: BaseIdentifier, crop: np.ndarray,
                      true_id: Optional[int], timer: StageTimer) -> Dict[str, Any]:
        """Identify one crop; the prediction and score columns of its row."""
        error = None
        with timer.stage("identify") as t:
            try:
                result = identifier.identify(crop, top_k=self.top_k)
            except Exception as exc:  # one bad crop must not end a long run
                result, error = IdentificationResult(), f"{type(exc).__name__}: {exc}"
        predicted = [int(p) for p in result.predicted_ids]
        true_name = self._name(true_id)
        shortlist = result.metadata.get("shortlist")  # sift / orb in shortlist mode only
        return {
            "true_id": true_id,
            "true_name": true_name,
            "pred_ids": " ".join(map(str, predicted)),
            "scores": " ".join(f"{float(s):.4f}" for s in result.scores),
            "top1_id": predicted[0] if predicted else None,
            "top1_name": self._name(predicted[0]) if predicted else None,
            "top1_score": result.top1_score,
            "confident": bool(result.metadata.get("confident", False)),
            "rank": rank_of(predicted, true_id),
            "name_rank": name_rank([self._name(p) for p in predicted], true_name),
            "shortlist_rank": rank_of(shortlist, true_id) if shortlist is not None else None,
            "identify_ms": t.ms,
            "error": error,
        }

    def _meta(self, name: str, kind: str, devices: Sequence[Any], timer: StageTimer,
              **extra: Any) -> Dict[str, Any]:
        device = next((d for d in devices if d is not None), None)
        hardware_device = device or get_device(str(self.cfg.benchmark["runtime"]["device"]))
        return {
            "name": name,
            "kind": kind,
            "created": _dt.datetime.now().isoformat(timespec="seconds"),
            "git_commit": _git_commit(),
            "warmup": self.warmup,
            "top_k": self.top_k,
            "devices": [str(d) for d in devices if d is not None] or ["cpu"],
            "peak_gpu_memory_mb": peak_memory_mb(device),
            "hardware": get_hardware_info(hardware_device),
            "latency": timer.summary(),
            "benchmark_config": self.cfg.benchmark,
            **extra,
        }

    def _tick(self, done: int, total: int) -> None:
        if self.progress:
            self.progress(done, total)

    # ---- identifier only --------------------------------------------------------

    def run_identifier(self, identifier_name: str, identifier: BaseIdentifier,
                       samples: Sequence[CropSample], source: str = "corrupted_cards",
                       run_name: Optional[str] = None,
                       startup: Optional[Dict[str, float]] = None) -> RunResult:
        """Identify every crop; one row per crop.

        startup: known startup times (load_ms; first_call_ms if the model already ran). A
        missing first_call_ms is measured here: the first warm-up call, before any other.
        """
        samples = list(samples)
        device = model_device(identifier)
        name = run_name or f"{source}__{identifier_name}"
        startup = dict(startup or {})

        # Warm-up, cycling the samples if there are fewer than `warmup`. Only the first call
        # is timed, as the cold-start latency.
        idle = StageTimer(enabled=False)
        for i in range(self.warmup if samples else 0):
            crop = samples[i % len(samples)].load()
            if i == 0 and "first_call_ms" not in startup:
                cold = StageTimer(devices=[device])
                self._identify_row(identifier, crop, None, cold)
                startup["first_call_ms"] = cold.last("identify")
            else:
                self._identify_row(identifier, crop, None, idle)

        reset_peak_memory(device)
        timer = StageTimer(devices=[device])
        rows = []
        for i, sample in enumerate(samples):
            row = {"pipeline": identifier_name, "detector": None, "identifier": identifier_name,
                   "source": source, "sample": sample.sample_id,
                   "corruption": sample.meta.get("corruption"), "level": sample.meta.get("level")}
            row.update(self._identify_row(identifier, sample.load(), sample.true_id, timer))
            rows.append(row)
            self._tick(i + 1, len(samples))
        if "first_call_ms" not in startup and rows:  # no warm-up: the first timed call was cold
            startup["first_call_ms"] = rows[0]["identify_ms"]
        meta = self._meta(name, "identifier", [device], timer, identifier=identifier_name,
                          detector=None, source=source, samples=len(samples), startup=startup)
        return RunResult(name=name, cards=rows, frames=[], meta=meta)

    # ---- detector + identifier --------------------------------------------------

    def run_pipeline(self, detector_name: str, detector: BaseDetector,
                     identifier_name: Optional[str], identifier: Optional[BaseIdentifier],
                     scenes: Sequence[Scene], source: str = "scenes_test",
                     min_iou: float = MATCH_IOU, run_name: Optional[str] = None,
                     startup: Optional[Dict[str, float]] = None) -> RunResult:
        """Detect every card in every scene, then identify each crop matched to a labelled card.

        With identifier None, only the detector is scored (frames rows plus matched / IoU per
        labelled card). Card rows: one per labelled card (found or missed) and one per detection
        that matched none (true_id empty).

        startup: known startup times (detector_load_ms, identifier_load_ms and, for a model that
        already ran, its *_first_call_ms). Missing first-call times are measured on the first
        warm-up frame.
        """
        scenes = list(scenes)
        devices = [model_device(detector), model_device(identifier) if identifier else None]
        pipeline = f"{detector_name}+{identifier_name}" if identifier_name else detector_name
        name = run_name or f"{source}__{pipeline}"
        startup = dict(startup or {})

        # Warm-up; the first detect and identify calls are timed as the cold-start latency
        idle = StageTimer(enabled=False)
        for i in range(self.warmup if scenes else 0):
            frame = scenes[i % len(scenes)].load()
            if "detector_first_call_ms" not in startup:
                cold = StageTimer(devices=devices[:1])
                with cold.stage("detect"):
                    cards = detector.detect_and_rectify(frame)
                startup["detector_first_call_ms"] = cold.last("detect")
            else:
                cards = detector.detect_and_rectify(frame)
            if identifier is not None:
                for card in cards[:3]:
                    if "identifier_first_call_ms" not in startup:
                        cold = StageTimer(devices=devices[1:])
                        self._identify_row(identifier, card.rectified_crop, None, cold)
                        startup["identifier_first_call_ms"] = cold.last("identify")
                    else:
                        self._identify_row(identifier, card.rectified_crop, None, idle)

        for d in devices:
            reset_peak_memory(d)
        timer = StageTimer(devices=devices)
        card_rows, frame_rows = [], []
        for n, scene in enumerate(scenes):
            frame = scene.load()
            with timer.stage("detect") as det_t:
                detections: List[DetectedCard] = detector.detect_and_rectify(frame)
            pairs = match_detections([d.quad_points for d in detections],
                                     [c.quad for c in scene.cards], min_iou)
            gt_of = {p: (g, iou) for p, g, iou in pairs}

            base = {"pipeline": pipeline, "detector": detector_name, "identifier": identifier_name,
                    "source": source, "sample": scene.sample_id, "corruption": None, "level": None}
            identify_total = 0.0
            found = {}
            for p, det in enumerate(detections):
                g, iou = gt_of.get(p, (None, float("nan")))
                true_id = scene.cards[g].true_id if g is not None else None
                row = {**base, "gt_index": g, "matched": g is not None, "iou": iou,
                       "det_confidence": det.confidence,
                       "visible_fraction": (float((det.visible_mask > 0).mean())
                                            if det.visible_mask is not None else 1.0),
                       # the labelled card's height in the frame, and how the crop is turned
                       # against the printed card (0 upright, 2 upside down; 02b's quads are
                       # stored as printed)
                       "card_height_px": (card_height_px(scene.cards[g].quad)
                                          if g is not None else None),
                       "orientation": (crop_rotation(det.quad_points, scene.cards[g].quad)
                                       if g is not None else None)}
                if identifier is not None:
                    row.update(self._identify_row(identifier, det.rectified_crop, true_id, timer))
                    identify_total += row["identify_ms"]
                else:
                    row.update({"true_id": true_id, "true_name": self._name(true_id)})
                if g is not None:
                    found[g] = row
                else:
                    card_rows.append(row)
            # Labelled cards in order; a missed one is a miss end to end (rank -1)
            for g, card in enumerate(scene.cards):
                if g in found:
                    card_rows.append(found[g])
                    continue
                card_rows.append({**base, "gt_index": g, "matched": False, "iou": float("nan"),
                                  "det_confidence": None, "visible_fraction": None,
                                  "card_height_px": card_height_px(card.quad), "orientation": None,
                                  "true_id": card.true_id, "true_name": self._name(card.true_id),
                                  "pred_ids": "", "scores": "", "top1_id": None,
                                  "top1_name": None, "top1_score": None, "confident": False,
                                  "rank": -1, "name_rank": -1, "identify_ms": None,
                                  "error": "not detected"})
            frame_rows.append({**base, "n_gt": len(scene.cards), "n_det": len(detections),
                               "n_matched": len(pairs), "detect_ms": det_t.ms,
                               "identify_ms": identify_total,
                               "total_ms": det_t.ms + identify_total, **scene.meta})
            self._tick(n + 1, len(scenes))

        # No warm-up (or no card found in it): the first timed calls were the cold ones
        if "detector_first_call_ms" not in startup and frame_rows:
            startup["detector_first_call_ms"] = frame_rows[0]["detect_ms"]
        if identifier is not None and "identifier_first_call_ms" not in startup:
            timed = [r["identify_ms"] for r in card_rows if r.get("identify_ms") is not None]
            if timed:
                startup["identifier_first_call_ms"] = timed[0]
        meta = self._meta(name, "pipeline", devices, timer, identifier=identifier_name,
                          detector=detector_name, source=source, samples=len(scenes),
                          match_iou=min_iou, startup=startup)
        return RunResult(name=name, cards=card_rows, frames=frame_rows, meta=meta)

    # ---- many models, one at a time ------------------------------------------

    def run_identifiers(self, names: Sequence[str],
                        samples: Union[Sequence[CropSample], Mapping[str, Sequence[CropSample]]],
                        source: str = "corrupted_cards",
                        on_result: Optional[Callable[[RunResult], None]] = None,
                        skip: Optional[Callable[[str, str], bool]] = None) -> List[RunResult]:
        """Build, run and free each identifier in turn, so only one model holds GPU memory.

        samples: one list of crops (named `source`), or {source: crops} to run each identifier
            over several sources (e.g. every sweep level) while it is loaded once.
        on_result: called with each RunResult as soon as it finishes (e.g. to save it).
        skip: skip(identifier, source) True leaves that run out (e.g. it is already saved). An
            identifier with every run skipped is never built.
        """
        sources = dict(samples) if isinstance(samples, Mapping) else {source: samples}
        results = []
        for name in names:
            todo = [src for src in sources if not (skip and skip(name, src))]
            if not todo:
                continue
            identifier, load_ms = build_timed(functools.partial(build_identifier, name, self.db, self.cfg))
            device = model_device(identifier)
            startup: Dict[str, float] = {"load_ms": load_ms}
            try:
                for src in todo:
                    result = self.run_identifier(name, identifier, sources[src], src,
                                                 startup=startup)
                    startup = dict(result.meta["startup"])  # later runs reuse the cold call
                    results.append(result)
                    if on_result:
                        on_result(result)
            finally:
                del identifier
                clear_memory(device)
        return results

    def run_pipelines(self, detector_names: Sequence[str],
                      identifier_names: Sequence[Optional[str]], scenes: Sequence[Scene],
                      source: str = "scenes_test",
                      on_result: Optional[Callable[[RunResult], None]] = None,
                      skip: Optional[Callable[[str, Optional[str]], bool]] = None
                      ) -> List[RunResult]:
        """Every detector with every identifier (None in identifier_names: detector alone).

        on_result: called with each RunResult as soon as it finishes.
        skip: skip(detector, identifier) True leaves that pair out; a detector with every pair
            skipped is never built.
        """
        results = []
        for det_name in detector_names:
            todo = [i for i in identifier_names if not (skip and skip(det_name, i))]
            if not todo:
                continue
            detector, det_load_ms = build_timed(functools.partial(build_detector, det_name, self.cfg))
            det_startup: Dict[str, float] = {"detector_load_ms": det_load_ms}
            for id_name in todo:
                identifier, id_load_ms = (build_timed(
                    functools.partial(build_identifier, id_name, self.db, self.cfg))
                    if id_name else (None, None))
                device = model_device(identifier) if identifier else None
                startup = dict(det_startup)
                if id_name:
                    startup["identifier_load_ms"] = id_load_ms
                try:
                    result = self.run_pipeline(det_name, detector, id_name, identifier,
                                               scenes, source, startup=startup)
                    # The detector is cold only on its first run
                    det_startup = {k: v for k, v in result.meta["startup"].items()
                                   if k.startswith("detector_")}
                    results.append(result)
                    if on_result:
                        on_result(result)
                finally:
                    del identifier
                    clear_memory(device)
            det_device = model_device(detector)
            del detector
            clear_memory(det_device)
        return results
