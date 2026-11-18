"""Live (or still-image) debugger for the Stage 1 detectors and Stage 2 identifiers.

    # Auto-detects usb_webcam_1080p on Windows / iphone_16 on macOS
    python scripts/03b_live_sandbox.py --mode detector --detector classical
    python scripts/03b_live_sandbox.py --mode identifier --identifier ocr
    python scripts/03b_live_sandbox.py --mode full --detector classical --identifier ocr

    # Run on photos instead of a camera (a file or a folder of them)
    python scripts/03b_live_sandbox.py --mode full --image tests/images

Modes:
    detector   outlines every detected card and shows the rectified crops
    identifier  identifies the card held inside the on-screen guide (or a whole card image)
    full        detects every card, then identifies each rectified crop

Keys: q / Esc quits. With --image, any other key moves to the next image.
"""
from __future__ import annotations

import argparse
import math
import os
import platform
import sys
import threading
import time
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

# Make `src` importable when run as a script from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.identification.base import BaseIdentifier, IdentificationResult
from src.detection.base import BaseDetector, DetectedCard
from src.utils.config import ProjectConfig, load_project_config
from src.utils.db import CardDatabase

DETECTORS = ["classical", "yolo_obb"]
IDENTIFIERS = ["ocr", "phash", "sift", "orb", "sift_exhaustive", "orb_exhaustive",
               "dinov3", "radio", "dinov3_cpu", "radio_cpu"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}

DETECT_WIDTH = 960  # classical detector searches a copy this wide; cards are still cut at full res
DISPLAY_WIDTH = 960  # width of the main window
THUMB_W, THUMB_H = 120, 168  # rectified-crop thumbnails in detector mode
# Min seconds between identification passes on a live camera. Passes run in the background
# process, so slow identifiers (OCR) simply run back to back; fast ones (pHash) update 5x/s.
IDENTIFY_INTERVAL = 0.2
# CPU cores the identification process may use, leaving the rest for the video loop
IDENTIFY_THREADS = max(1, (os.cpu_count() or 2) // 2)
MATCH_RADIUS = 150  # px a card may move between passes and keep its label (full resolution)
GREEN, YELLOW, ORANGE, WHITE = (80, 220, 80), (0, 255, 255), (0, 160, 255), (255, 255, 255)


def open_camera(
    index: int, width: int, height: int, fps: float = 30.0
) -> cv2.VideoCapture:
    """Open webcam at requested resolution (uses DirectShow + MJPG on Windows)."""
    windows = platform.system() == "Windows"
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if windows else cv2.VideoCapture(index)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    if windows:
        # Uncompressed 1080p (YUY2) only manages ~2 fps over USB; MJPG allows 30. DirectShow
        # resets the codec whenever the resolution changes, so MJPG must be requested last.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {index}.")
    return cap


def build_detector(name: str, cfg: ProjectConfig) -> BaseDetector:
    """Lazy-load the requested Stage 1 detector."""
    if name == "classical":
        from src.detection.classical import ClassicalDetector
        return ClassicalDetector(cfg.camera, cfg.benchmark, detect_width=DETECT_WIDTH)
    if name == "yolo_obb":
        from src.detection.yolo_obb import YOLOOBBDetector
        return YOLOOBBDetector(cfg.paths, cfg.camera, cfg.benchmark)
    raise ValueError(f"Unknown detector: {name}")


def build_identifier(
    name: str, db: CardDatabase, cfg: ProjectConfig, threads: int = -1
) -> BaseIdentifier:
    """Lazy-load the requested Stage 2 identifier (threads caps OCR's CPU cores; -1 = all)."""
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


def build_or_exit(kind: str, name: str, builder, *args):
    """Build a module, turning an unwritten one into a clear message instead of a traceback."""
    try:
        return builder(name, *args)
    except ImportError as exc:
        sys.exit(f"The '{name}' {kind} isn't implemented yet ({exc}).")


def draw_title_box_preview(crop: np.ndarray, title_box: list[float]) -> np.ndarray:
    """Overlay the normalized OCR title_box onto a copy of the rectified crop."""
    vis = crop.copy()
    h, w = vis.shape[:2]
    x1, y1 = int(title_box[0] * w), int(title_box[1] * h)
    x2, y2 = int(title_box[2] * w), int(title_box[3] * h)
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
    return vis


def resolve_device_config(
    cfg: ProjectConfig, device_arg: str | None, camera_override: int | None
) -> tuple[str, int, int, int, float]:
    """Resolve active camera profile from camera.yaml with OS auto-detection."""
    devices = cfg.camera["devices"]
    name = device_arg or ("iphone_16" if platform.system() == "Darwin" else "usb_webcam_1080p")
    if name not in devices:
        raise ValueError(f"Unknown device '{name}'; camera.yaml defines {list(devices)}")
    device = devices[name]
    index = camera_override if camera_override is not None else int(device.get("device_index", 0))
    width, height = device["resolution"]
    return name, index, int(width), int(height), float(device.get("target_fps", 30))


# ── Drawing helpers ──────────────────────────────────────────────────────────

def put_lines(img: np.ndarray, lines: List[Tuple[str, Tuple[int, int, int]]], x: int = 10,
              y: int = 24, scale: float = 0.6) -> None:
    """Draw text lines with a dark outline so they stay readable on any background."""
    for i, (text, color) in enumerate(lines):
        # OpenCV's fonts are ASCII-only
        text = text.encode("ascii", "replace").decode()
        org = (x, y + i * int(28 * scale / 0.6))
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def fit_width(img: np.ndarray, width: int) -> Tuple[np.ndarray, float]:
    scale = width / img.shape[1]
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), scale


def crop_strip(crops: List[np.ndarray], width: int) -> Optional[np.ndarray]:
    """Rectified crops as thumbnails, wrapped onto as many rows as needed."""
    if not crops:
        return None
    cols = max(1, width // THUMB_W)
    thumbs = [cv2.resize(c, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA) for c in crops]
    for i, t in enumerate(thumbs, 1):
        put_lines(t, [(f"#{i}", YELLOW)], x=4, y=16, scale=0.5)
    while len(thumbs) % cols:
        thumbs.append(np.zeros_like(thumbs[0]))
    rows = [np.hstack(thumbs[i:i + cols]) for i in range(0, len(thumbs), cols)]
    strip = np.vstack(rows)
    return cv2.copyMakeBorder(strip, 0, 0, 0, width - strip.shape[1], cv2.BORDER_CONSTANT)


def draw_detections(img: np.ndarray, cards: List[DetectedCard], scale: float,
                    labels: Optional[List[str]] = None) -> None:
    for i, card in enumerate(cards, 1):
        quad = (card.quad_points * scale).astype(np.int32)
        cv2.polylines(img, [quad], True, GREEN, 2)
        x, y = quad.min(axis=0)
        text = f"#{i}" + (f" {labels[i - 1]}" if labels else "")
        put_lines(img, [(text, YELLOW)], x=int(x), y=max(16, int(y) - 6), scale=0.5)


def describe(result: IdentificationResult, db: CardDatabase) -> Tuple[str, Tuple[int, int, int]]:
    """One-line label for a result: Top-1 name and score, flagged when not confident."""
    if result.top1_id is None:
        return "no match", ORANGE
    record = db.get_by_id(result.top1_id)
    name = record.simple_name if record else f"id {result.top1_id}"
    confident = result.metadata.get("confident", True)
    return f"{name} ({result.top1_score:.2f}){'' if confident else ' ?'}", GREEN if confident else ORANGE


def raw_suffix(result: IdentificationResult) -> str:
    """'  raw=...' for identifiers that read text (OCR), else nothing."""
    return f"  raw={result.metadata['raw_text']!r}" if "raw_text" in result.metadata else ""


def result_lines(result: IdentificationResult, db: CardDatabase, ms: float):
    lines = [(f"identify: {ms:.0f} ms", WHITE)]
    if "raw_text" in result.metadata:
        lines.append((f"OCR: {result.metadata['raw_text'] or '<no text>'}", WHITE))
    for rank, (card_id, score) in enumerate(zip(result.predicted_ids, result.scores), 1):
        record = db.get_by_id(card_id)
        name = record.simple_name if record else f"id {card_id}"
        color = describe(result, db)[1] if rank == 1 else WHITE
        lines.append((f"{rank}. {name}  #{card_id}  {score:.2f}", color))
    if not result.predicted_ids:
        lines.append(("no match", ORANGE))
    return lines


# ── Background identification ────────────────────────────────────────────
# Identification runs in its own process: on the video loop (or a thread, which would hold
# Python's GIL) every pass would freeze the picture for ~100-400 ms per card.
_worker: dict = {}


def _init_worker(identifier_name: str) -> None:
    cfg = load_project_config()
    db = CardDatabase(cfg.path("database", "sqlite_path"), cfg.root_dir)
    try:
        _worker["identifier"] = build_identifier(identifier_name, db, cfg, threads=IDENTIFY_THREADS)
    except ImportError as exc:
        _worker["error"] = f"The '{identifier_name}' identifier isn't implemented yet ({exc})."


def _identify_batch(crops: List[np.ndarray], top_k: int) -> List[IdentificationResult]:
    if "error" in _worker:
        raise RuntimeError(_worker["error"])
    return [_worker["identifier"].identify(crop, top_k=top_k) for crop in crops]


class BackgroundIdentifier:
    """Identifies crops in a worker process; the video loop polls for finished passes."""

    def __init__(self, identifier_name: str, top_k: int) -> None:
        self.top_k = top_k
        # The worker loads its models while the video starts
        self.pool = ProcessPoolExecutor(max_workers=1, initializer=_init_worker,
                                        initargs=(identifier_name,))
        self.pending: Optional[Tuple[Future, Any, float]] = None
        self.last_submit = 0.0

    def poll(self) -> Optional[Tuple[List[IdentificationResult], Any, float]]:
        """(results, payload, ms) of a pass that just finished, else None. Never blocks."""
        if not self.pending or not self.pending[0].done():
            return None
        future, payload, start = self.pending
        self.pending = None
        try:
            results = future.result()
        except RuntimeError as exc:
            sys.exit(str(exc))
        return results, payload, (time.perf_counter() - start) * 1000

    def submit(self, crops: List[np.ndarray], payload: Any) -> None:
        """Start a pass unless one is running or the last started under IDENTIFY_INTERVAL ago."""
        if self.pending or time.time() - self.last_submit < IDENTIFY_INTERVAL:
            return
        self.last_submit = time.time()
        self.pending = (self.pool.submit(_identify_batch, crops, self.top_k), payload,
                        time.perf_counter())

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)


# ── Modes ────────────────────────────────────────────────────────────────────

class Debugger:
    def __init__(self, args: argparse.Namespace, cfg: ProjectConfig, live: bool) -> None:
        self.args, self.cfg = args, cfg
        rect = cfg.camera["rectification"]
        self.target_size = (int(rect["target_width"]), int(rect["target_height"]))
        self.aspect = float(rect["card_aspect_ratio"])

        self.detector = self.identifier = self.background = self.db = None
        if args.mode in ("detector", "full"):
            self.detector = build_or_exit("detector", args.detector, build_detector, cfg)
        if args.mode in ("identifier", "full"):
            self.db = CardDatabase(cfg.path("database", "sqlite_path"), cfg.root_dir)
            if live:
                self.background = BackgroundIdentifier(args.identifier, args.top_k)
            else:
                # Stills wait for each result, so identify in this process
                self.identifier = build_or_exit("identifier", args.identifier, build_identifier,
                                                self.db, cfg)

        # Live: the latest finished pass, reused until the next one finishes
        self.labels: List[Tuple[float, float, str]] = []  # full mode: (x, y, label) per card
        self.last_read: Optional[Tuple[IdentificationResult, float]] = None  # (result, ms)
        self.id_ms: Optional[float] = None

    def close(self) -> None:
        if self.background:
            self.background.close()

    def process(self, frame: np.ndarray, still: bool) -> List[np.ndarray]:
        """Run the selected mode on one frame; returns the image(s) to show."""
        return getattr(self, f"_{self.args.mode}")(frame, still)

    def _identify_now(self, crops: List[np.ndarray]) -> Tuple[List[IdentificationResult], float]:
        start = time.perf_counter()
        results = [self.identifier.identify(c, top_k=self.args.top_k) for c in crops]
        return results, (time.perf_counter() - start) * 1000

    def _detector(self, frame: np.ndarray, still: bool) -> List[np.ndarray]:
        start = time.perf_counter()
        cards = self.detector.detect_and_rectify(frame)
        ms = (time.perf_counter() - start) * 1000

        view, scale = fit_width(frame, DISPLAY_WIDTH)
        draw_detections(view, cards, scale)
        put_lines(view, [(f"{self.args.detector}: {len(cards)} card(s), {ms:.0f} ms", WHITE)])
        strip = crop_strip([c.rectified_crop for c in cards], view.shape[1])
        return [view if strip is None else np.vstack([view, strip])]

    def _identifier(self, frame: np.ndarray, still: bool) -> List[np.ndarray]:
        if still and frame.shape[0] > frame.shape[1]:
            # A portrait still is taken to be a whole card (e.g. a reference image)
            crop = cv2.resize(frame, self.target_size, interpolation=cv2.INTER_AREA)
            view = None
        else:
            # Live: the card goes inside a card-shaped guide in the middle of the frame
            h, w = frame.shape[:2]
            gh = int(h * 0.8)
            gw = int(gh * self.aspect)
            x0, y0 = (w - gw) // 2, (h - gh) // 2
            crop = cv2.resize(frame[y0:y0 + gh, x0:x0 + gw], self.target_size,
                              interpolation=cv2.INTER_AREA)
            view, scale = fit_width(frame, DISPLAY_WIDTH)
            cv2.rectangle(view, (int(x0 * scale), int(y0 * scale)),
                          (int((x0 + gw) * scale), int((y0 + gh) * scale)), YELLOW, 2)
            put_lines(view, [("Fill the yellow guide with the card", YELLOW)])

        if self.background:
            finished = self.background.poll()
            if finished:
                (result,), _, ms = finished
                self.last_read = (result, ms)
            self.background.submit([crop], None)
        else:
            (result,), ms = self._identify_now([crop])
            self.last_read = (result, ms)
            print(f"  {describe(result, self.db)[0]}{raw_suffix(result)}  ({ms:.0f} ms)")

        if self.last_read is None:
            # Live, before the first pass finishes (the worker is still loading its models)
            lines = [("Reading...", YELLOW)]
        else:
            result, ms = self.last_read
            lines = result_lines(result, self.db, ms)
        # Always show the live crop, so the panel moves with the camera; the text is the
        # latest finished identification pass
        card_view = crop
        if self.args.identifier == "ocr":
            card_view = draw_title_box_preview(card_view, self.cfg.camera["ocr_regions"]["title_box"])
        panel = np.zeros((card_view.shape[0], 520, 3), np.uint8)
        put_lines(panel, lines, scale=0.5)
        side = np.hstack([card_view, panel])
        return [side] if view is None else [view, side]

    def _full(self, frame: np.ndarray, still: bool) -> List[np.ndarray]:
        start = time.perf_counter()
        cards = self.detector.detect_and_rectify(frame)
        det_ms = (time.perf_counter() - start) * 1000
        centers = [tuple(card.quad_points.mean(axis=0)) for card in cards]

        if self.background:
            finished = self.background.poll()
            if finished:
                results, read_centers, self.id_ms = finished
                self.labels = [(cx, cy, describe(r, self.db)[0])
                               for (cx, cy), r in zip(read_centers, results)]
            if cards:
                self.background.submit([c.rectified_crop for c in cards], centers)
        else:
            results, self.id_ms = self._identify_now([c.rectified_crop for c in cards])
            self.labels = [(cx, cy, describe(r, self.db)[0]) for (cx, cy), r in zip(centers, results)]
            for i, r in enumerate(results, 1):
                print(f"  #{i}: {describe(r, self.db)[0]}{raw_suffix(r)}")

        labels = [self._label_near(cx, cy) for cx, cy in centers]
        view, scale = fit_width(frame, DISPLAY_WIDTH)
        draw_detections(view, cards, scale, labels)
        timing = f"{self.args.detector}: {det_ms:.0f} ms"
        if self.id_ms is not None:
            timing += f" | last {self.args.identifier} pass: {self.id_ms:.0f} ms"
        put_lines(view, [(timing, WHITE)])
        return [view]

    def _label_near(self, x: float, y: float) -> str:
        # Cards move between identification passes, so reuse the label read nearest this card
        nearby = [(math.hypot(x - lx, y - ly), label) for lx, ly, label in self.labels]
        nearby = [n for n in nearby if n[0] < MATCH_RADIUS]
        return min(nearby)[1] if nearby else "..."


def show(images: List[np.ndarray]) -> None:
    for i, img in enumerate(images):
        cv2.imshow(f"Visionborn debug {i + 1}" if i else "Visionborn debug", img)


def quit_key(key: int) -> bool:
    return key in (ord("q"), 27)


def run_images(debugger: Debugger, path: Path) -> None:
    paths = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES) \
        if path.is_dir() else [path]
    if not paths:
        sys.exit(f"No images found at {path}")
    for p in paths:
        frame = cv2.imread(str(p))
        if frame is None:
            print(f"{p}: could not read image")
            continue
        print(f"{p.name}")
        show(debugger.process(frame, still=True))
        if quit_key(cv2.waitKey(0) & 0xFF):
            break


class FrameGrabber:
    """Reads the camera on its own thread and keeps only the newest frame.

    Without it, frames queue up in the camera's buffer whenever a loop iteration runs long,
    and the window shows the table as it was seconds ago.
    """

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self.cap = cap
        self.frame: Optional[np.ndarray] = None
        self.count = 0  # frames read so far
        self.running = True
        self.new_frame = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                self.running = False
                break
            self.frame, self.count = frame, self.count + 1
            self.new_frame.set()
        self.new_frame.set()

    def stop(self) -> None:
        self.running = False
        self.thread.join(timeout=1.0)


def run_camera(debugger: Debugger, cfg: ProjectConfig, args: argparse.Namespace) -> None:
    name, index, width, height, fps = resolve_device_config(cfg, args.device, args.camera)
    cap = open_camera(index, width, height, fps)
    print(f"Device profile: {name} (camera {index}), "
          f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
          f" @ {cap.get(cv2.CAP_PROP_FPS):.0f} fps. Press q to quit.")
    grabber = FrameGrabber(cap)
    handled = 0
    try:
        while grabber.running or grabber.count > handled:
            if grabber.count == handled:  # no new frame yet: wait for one, keeping windows responsive
                grabber.new_frame.wait(timeout=0.05)
                grabber.new_frame.clear()
                if quit_key(cv2.waitKey(1) & 0xFF):
                    break
                continue
            handled, frame = grabber.count, grabber.frame
            show(debugger.process(frame, still=False))
            if quit_key(cv2.waitKey(1) & 0xFF):
                break
        else:
            print("Camera stopped returning frames.")
    finally:
        grabber.stop()
        cap.release()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Debug the detectors and identifiers on a live camera or still images.")
    parser.add_argument("--mode", choices=["detector", "identifier", "full"], required=True)
    parser.add_argument("--detector", choices=DETECTORS, default="classical")
    parser.add_argument("--identifier", choices=IDENTIFIERS, default="ocr")
    parser.add_argument("--device", help="camera.yaml device profile (default: auto by OS)")
    parser.add_argument("--camera", type=int, help="override the profile's camera index")
    parser.add_argument("--image", type=Path, help="image file or folder to use instead of a camera")
    parser.add_argument("--top-k", type=int, default=5, help="candidates to show per card")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_project_config()
    debugger = Debugger(args, cfg, live=args.image is None)
    try:
        if args.image:
            run_images(debugger, args.image)
        else:
            run_camera(debugger, cfg, args)
    finally:
        debugger.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
