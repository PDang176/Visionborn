"""Generate a synthetic YOLO-OBB dataset of Lorcana cards on tabletops, for scripts/02c_train_yolo_obb.py.

    python scripts/02b_generate_detector_scenes.py                       # generate.yaml: 7000 train / 1500 val / 1500 test
    python scripts/02b_generate_detector_scenes.py --train-count 16000 --val-count 2000 --test-count 2000
    python scripts/02b_generate_detector_scenes.py --train-count 70 --val-count 15 --test-count 15 --preview 10   # quick look

Every scene pastes reference scans (paths.yaml database.reference_images_dir) onto a table at
known corners, so labels are exact and nothing is annotated by hand:

  1. Background: with card-free photos in detector_training.backgrounds_dir (your table,
     playmats), half the scenes (--photo-background-probability) use a photo as is. The rest
     are synthetic, drawn evenly from: playmat gradient, wood grain, textured solid, cluttered
     mat (dice / counter shapes as hard negatives), a recoloured photo (hue rotation,
     desaturated or oversaturated, tint, posterized) and a collage of photo panels. Without
     photos, every scene uses one of the first four.
  2. Cards: the scans are full-bleed rectangles, so each gets an anti-aliased rounded-corner
     alpha mask (die-cut corners), brightness / contrast shifts, optional sleeve or foil glare
     and an optional coloured sleeve rim.
  3. Placement: half the scenes (--overlap-layout-probability) are laid out like a real game,
     with most cards pushed against an earlier one: rows of cards in play, exerted cards turned
     90 degrees, stacks / piles, and fanned hands. The rest scatter cards at a random centre,
     size and rotation. Either way, a card is only kept if no card ends up more than 55%
     covered (--max-covered) by the cards and objects on top of it.
     Occluders: some scenes (--occluder-probability) also get hands, dice or lore tokens lying
     over cards, inside the same coverage limit.
  4. Camera: most scenes get one shared tilt (perspective + rotation), as a webcam over a table.
  5. Degradation (corruption.yaml): cast shadow, uneven lighting, white balance, low
     resolution, blur, noise and JPEG.

Settings: configs/generate.yaml detector_scenes (scenes per split, split seeds, file format,
scene size and composition) and configs/corruption.yaml (covering, sleeves, glare, shadow,
lighting and camera damage, shared with 03c). Command-line flags override some for one run.

Output (paths.yaml detector_training.dataset_dir):
    train/images/train_00000.jpg   train/labels/train_00000.txt   # class x1 y1 ... x4 y4, in [0, 1]
    val/images/...                 val/labels/...                 # 02c picks best.pt on this
    test/images/...                test/labels/...                # held out: tests/test_yolo_detector.py scores on it
    lorcana_obb.yaml               # Ultralytics dataset config (train / val / test)
    {train,val,test}_scenes.jsonl  # per-scene provenance: scans, corners, layout, occluders
    preview/                       # --preview N: first N train scenes with labels drawn

Label corners are [TL, TR, BR, BL] of the card as printed, and always the whole card, even where
other cards or objects hide part of it: the detector learns a partly covered card's full outline,
which the perspective warp needs. Every scene is seeded from (split seed, index), with the
split seeds in generate.yaml detector_scenes.split_seeds, so scenes render in parallel and any
one can be reproduced alone.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

# Make `src` importable when run as a script from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import CONFIG_DIR, load_project_config, load_yaml
from src.utils.corruptions import SLEEVE_COLORS, CorruptionSettings, Corruptor, DegradeProfile

CLASS_NAMES = ["card"]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
NOMINAL_SCAN_HEIGHT = 2048  # LorcanaJSON scans are 1468x2048; only picks the JPEG decode scale
SPLITS = ("train", "val", "test")
CANVAS_ASPECTS = ((1, 1), (16, 9), (9, 16))  # square, landscape webcam, portrait phone
MIN_PHOTO_SIDE = 300  # smaller "photos" are icons or thumbnails, not usable backgrounds


@dataclass(frozen=True)
class SceneSettings:
    imgsz: int = 1024                      # long side of each scene; the short side follows the aspect
    max_cards: int = 20
    max_covered_fraction: float = 0.55     # no card may be hidden more than this by later cards / objects
    overlap_layout_probability: float = 0.5  # game-like stacks / rows / fans instead of a scatter
    occluder_probability: float = 0.3      # hands, dice or tokens lying over cards
    card_aspect: float = 63.0 / 88.0       # width / height (camera.yaml card_aspect_ratio)
    corner_radius_ratio: float = 0.042     # of card width: Lorcana's die-cut corner
    glare_probability: float = 0.45
    sleeve_probability: float = 0.40
    camera_view_probability: float = 0.60  # shared tilted-camera projection
    empty_scene_probability: float = 0.05  # card-free scenes, to learn what is not a card
    photo_background_probability: float = 0.5  # real photo as is; the rest are synthetic
    glare_opacity: Tuple[float, float] = (0.25, 0.65)
    card_contrast: Tuple[float, float] = (0.82, 1.18)
    card_brightness: Tuple[float, float] = (-22.0, 22.0)
    sleeve_scale: Tuple[float, float] = (1.025, 1.05)
    sleeve_opacity: Tuple[float, float] = (0.6, 1.0)
    # Whole-scene lighting / camera damage (CorruptionSettings.scene_profile from corruption.yaml)
    degrade: DegradeProfile = DegradeProfile()

    def validate(self) -> None:
        if self.imgsz < 64 or self.max_cards < 1:
            raise ValueError("imgsz must be >= 64 and max_cards >= 1")
        for name in ("max_covered_fraction", "overlap_layout_probability", "occluder_probability",
                     "glare_probability", "sleeve_probability",
                     "camera_view_probability", "empty_scene_probability",
                     "photo_background_probability"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")


# ==============================================================================
# Card templates
# ==============================================================================
def load_card_paths(images_dir: Path) -> List[Path]:
    """Every reference scan under images_dir (one folder per set)."""
    return sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def load_card(path: Path, target_height: float) -> np.ndarray:
    """Read a scan as BGR at the smallest JPEG decode scale (1/8, 1/4, 1/2) still sharp enough.

    Cards in a scene are a few hundred pixels tall, so this is several times faster than
    decoding the full 2048-px scan, with no visible difference.
    """
    flag = cv2.IMREAD_COLOR
    for factor, reduced in ((8, cv2.IMREAD_REDUCED_COLOR_8), (4, cv2.IMREAD_REDUCED_COLOR_4),
                            (2, cv2.IMREAD_REDUCED_COLOR_2)):
        if NOMINAL_SCAN_HEIGHT / factor >= 1.25 * target_height:
            flag = reduced
            break
    image = cv2.imread(str(path), flag)
    if image is None:
        raise ValueError(f"Could not load card scan: {path}")
    return image


def create_rounded_card_rgba(bgr: np.ndarray, corner_radius_ratio: float = 0.042) -> np.ndarray:
    """Add an anti-aliased rounded-corner alpha mask to a sharp-cornered scan (BGRA out)."""
    h, w = bgr.shape[:2]
    radius = max(2, int(round(min(w, h) * corner_radius_ratio)))
    # Drawn at 4x and averaged down, for a clean die-cut edge
    scale = 4
    sh, sw, sr = h * scale, w * scale, radius * scale
    mask = np.zeros((sh, sw), np.uint8)
    cv2.rectangle(mask, (sr, 0), (sw - 1 - sr, sh - 1), 255, -1)
    cv2.rectangle(mask, (0, sr), (sw - 1, sh - 1 - sr), 255, -1)
    for cx, cy in ((sr, sr), (sw - 1 - sr, sr), (sr, sh - 1 - sr), (sw - 1 - sr, sh - 1 - sr)):
        cv2.circle(mask, (cx, cy), sr, 255, -1)
    rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)
    return rgba


def apply_card_lighting_and_glare(card_rgba: np.ndarray, settings: SceneSettings,
                                  rng: random.Random) -> np.ndarray:
    """Brightness / contrast shift, plus an optional soft sleeve or foil glare streak."""
    corrupt = Corruptor(rng)
    out = corrupt.brightness_contrast(card_rgba, settings.card_contrast, settings.card_brightness)
    if rng.random() < settings.glare_probability:
        out = corrupt.glare(out, opacity=settings.glare_opacity)
    return out


# ==============================================================================
# Backgrounds
# ==============================================================================
def canvas_size(imgsz: int, rng: random.Random) -> Tuple[int, int]:
    """(width, height): long side imgsz, short side by a random aspect, multiples of 32."""
    aw, ah = rng.choice(CANVAS_ASPECTS)
    long, short = imgsz, max(32, int(round(imgsz * min(aw, ah) / max(aw, ah) / 32)) * 32)
    return (long, short) if aw >= ah else (short, long)


def usable_photos(paths: Sequence[Path]) -> Tuple[List[Path], List[Tuple[Path, str]]]:
    """Split background files into usable photos and (path, reason) for skipped ones.

    Checks each file once, up front, so a bad file is reported instead of crashing a worker
    halfway through the dataset. Only the image header is read, so this is quick.
    """
    usable, skipped = [], []
    for path in paths:
        try:
            with Image.open(path) as image:
                width, height = image.size
        except Exception:  # not an image Pillow can read (truncated, unsupported, misnamed)
            skipped.append((path, "unreadable"))
            continue
        if max(width, height) < MIN_PHOTO_SIDE:
            skipped.append((path, f"too small ({width}x{height})"))
        else:
            usable.append(path)
    return usable, skipped


@lru_cache(maxsize=8)
def load_photo(path: Path) -> np.ndarray:
    """A background photo as BGR, cached per worker (scenes reuse the same few photos).

    OpenCV first; Pillow for formats OpenCV can't decode, e.g. AVIF files that web pages save
    with a .jpg name.
    """
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        try:
            with Image.open(path) as pil:
                image = cv2.cvtColor(np.asarray(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
        except Exception as exc:
            raise ValueError(f"Could not load background photo: {path}") from exc
    return image


def photo_crop(image: np.ndarray, width: int, height: int, rng: random.Random) -> np.ndarray:
    """A random crop of a photo at the canvas aspect ratio, resized to width x height."""
    h, w = image.shape[:2]
    target = width / height
    crop_w, crop_h = (round(h * target), h) if w / h > target else (w, round(w / target))
    # Zoom in sometimes, so one photo yields many different views
    zoom = rng.uniform(0.6, 1.0) if rng.random() < 0.5 else 1.0
    crop_w, crop_h = max(8, round(crop_w * zoom)), max(8, round(crop_h * zoom))
    top, left = rng.randint(0, h - crop_h), rng.randint(0, w - crop_w)
    crop = image[top:top + crop_h, left:left + crop_w]
    if rng.random() < 0.5:
        crop = crop[:, ::-1]  # a mirrored table is still a table
    interp = cv2.INTER_AREA if crop_w >= width else cv2.INTER_CUBIC
    return cv2.resize(crop, (width, height), interpolation=interp)


def recolor_photo(image: np.ndarray, rng: random.Random) -> np.ndarray:
    """Turn a real photo into a new surface: hue rotation, washed-out or vivid saturation,
    brightness, and sometimes a channel swap, colour tint or posterized print look."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(0, 180)) % 180  # OpenCV hue runs 0-179
    saturation = rng.choice((rng.uniform(0.0, 0.4), rng.uniform(0.6, 1.0), rng.uniform(1.2, 1.8)))
    hsv[..., 1] *= saturation  # desaturated / natural / oversaturated
    hsv[..., 2] *= rng.uniform(0.7, 1.2)
    hsv = np.clip(hsv, 0, (179, 255, 255)).astype(np.uint8)
    out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    if rng.random() < 0.3:
        out = np.ascontiguousarray(out[:, :, rng.sample([0, 1, 2], 3)])
    if rng.random() < 0.3:
        tint = np.array([rng.randint(0, 255) for _ in range(3)], np.float32)
        strength = rng.uniform(0.1, 0.35)
        out = (out.astype(np.float32) * (1 - strength) + tint * strength).astype(np.uint8)
    if rng.random() < 0.2:
        step = 256 // rng.choice((4, 6, 8))
        out = np.clip((out // step) * step + step // 2, 0, 255).astype(np.uint8)
    return out


def photo_collage(photos: Sequence[Path], width: int, height: int, rng: random.Random) -> np.ndarray:
    """Panels cut from random photos (half of them recoloured), like a patchwork playmat."""
    layout = rng.choice(("columns", "rows", "grid"))

    def cuts(length: int, n: int) -> List[int]:
        inner = [round(length * i / n + rng.uniform(-0.15, 0.15) * length / n) for i in range(1, n)]
        return [0, *inner, length]

    xs = cuts(width, rng.randint(2, 4)) if layout == "columns" else \
        cuts(width, 2) if layout == "grid" else [0, width]
    ys = cuts(height, rng.randint(2, 4)) if layout == "rows" else \
        cuts(height, 2) if layout == "grid" else [0, height]
    canvas = np.empty((height, width, 3), np.uint8)
    for y0, y1 in zip(ys, ys[1:]):
        for x0, x1 in zip(xs, xs[1:]):
            panel = photo_crop(load_photo(rng.choice(photos)), x1 - x0, y1 - y0, rng)
            canvas[y0:y1, x0:x1] = recolor_photo(panel, rng) if rng.random() < 0.5 else panel
    return canvas


SYNTHETIC_STYLES = ("playmat_gradient", "wood_grain", "textured_solid", "cluttered_mat")
PHOTO_STYLES = ("photo_recolor", "photo_collage")  # synthetic, but built from your photos


def make_background(photos: Sequence[Path], width: int, height: int, photo_probability: float,
                    rng: random.Random) -> Tuple[np.ndarray, str]:
    """(background, source). With photos, `photo_probability` of scenes use a real photo as is;
    the rest are synthetic, drawn evenly from the four generated styles plus recoloured
    photos and photo collages. Without photos every scene uses a generated style."""
    if photos and rng.random() < photo_probability:
        path = rng.choice(photos)
        return photo_crop(load_photo(path), width, height, rng), f"photo:{path.name}"
    style = rng.choice(SYNTHETIC_STYLES + (PHOTO_STYLES if photos else ()))
    if style == "photo_recolor":
        path = rng.choice(photos)
        return recolor_photo(photo_crop(load_photo(path), width, height, rng), rng), \
            f"photo_recolor:{path.name}"
    if style == "photo_collage":
        return photo_collage(photos, width, height, rng), "photo_collage"
    return generate_synthetic_background(width, height, rng, style), f"synthetic:{style}"


def generate_synthetic_background(width: int, height: int, rng: random.Random,
                                  style: str | None = None) -> np.ndarray:
    """A playmat gradient, wood grain, textured solid or cluttered mat surface."""
    style = style or rng.choice(SYNTHETIC_STYLES)
    np_rng = np.random.default_rng(rng.randrange(2**32))
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    theta = rng.uniform(0, math.pi)  # gradient / grain direction
    along = x * math.cos(theta) + y * math.sin(theta)

    if style == "playmat_gradient":
        c1 = np.array([rng.randint(20, 180) for _ in range(3)], np.float32)
        c2 = np.array([rng.randint(20, 180) for _ in range(3)], np.float32)
        t = ((along - along.min()) / (np.ptp(along) + 1e-6))[..., None]
        bg = c1 * (1.0 - t) + c2 * t
    elif style == "wood_grain":
        base = np.array([rng.randint(35, 75), rng.randint(65, 115), rng.randint(105, 165)], np.float32)
        wobble = cv2.GaussianBlur(np_rng.normal(0, 1, (height, width)).astype(np.float32), (0, 0), 40)
        wobble *= rng.uniform(10, 40) / (wobble.std() + 1e-6)
        wave = np.sin((along + wobble) * rng.uniform(0.03, 0.12)) * rng.uniform(8.0, 22.0)
        bg = base + wave[..., None]
    else:
        bg = np.empty((height, width, 3), np.float32)
        bg[:] = [rng.randint(25, 215) for _ in range(3)]
        if style == "cluttered_mat":
            # Dice, lore counters, tokens: never card-shaped, so they teach what isn't a card
            bg8 = bg.astype(np.uint8)
            for _ in range(rng.randint(3, 10)):
                color = [rng.randint(10, 245) for _ in range(3)]
                cx, cy = rng.randint(0, width), rng.randint(0, height)
                r = int(min(width, height) * rng.uniform(0.015, 0.055))
                if rng.random() < 0.5:
                    cv2.circle(bg8, (cx, cy), r, color, -1, cv2.LINE_AA)
                else:
                    box = cv2.boxPoints(((cx, cy), (2 * r, 2 * r), rng.uniform(0, 90))).astype(np.int32)
                    cv2.fillConvexPoly(bg8, box, color, cv2.LINE_AA)
            bg = bg8.astype(np.float32)

    noise = np_rng.normal(0, rng.uniform(3.0, 10.0), bg.shape)
    return np.clip(bg + noise, 0, 255).astype(np.uint8)


# ==============================================================================
# Placement
# ==============================================================================
def card_quad(center: Tuple[float, float], card_w: float, aspect: float, angle_deg: float) -> np.ndarray:
    """The card's 4 corners [TL, TR, BR, BL] as printed, rotated about its centre."""
    card_h = card_w / aspect
    quad = np.array([[-card_w / 2, -card_h / 2], [card_w / 2, -card_h / 2],
                     [card_w / 2, card_h / 2], [-card_w / 2, card_h / 2]], np.float32)
    a = math.radians(angle_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], np.float32)
    return quad @ rot.T + np.array(center, np.float32)


def covered_fractions(quads: Sequence[np.ndarray]) -> List[float]:
    """For each card (drawn in list order), the fraction of it covered by cards drawn later."""
    fractions = []
    for i, quad in enumerate(quads):
        area = cv2.contourArea(quad)
        covered = sum(cv2.intersectConvexConvex(quad, later)[0] for later in quads[i + 1:])
        fractions.append(covered / area if area > 0 else 1.0)
    return fractions


OVERLAP_LAYOUTS = ("cluster", "fan")


def choose_layout(settings: SceneSettings, rng: random.Random) -> str:
    """'scatter', or with overlap_layout_probability one of the game-like OVERLAP_LAYOUTS."""
    return rng.choice(OVERLAP_LAYOUTS) if rng.random() < settings.overlap_layout_probability else "scatter"


def fits(quads: Sequence[np.ndarray], quad: np.ndarray, width: int, height: int,
         max_covered: float, margin: float = 2.0) -> bool:
    """`quad` lies inside the canvas, and drawing it on top leaves no card more than max_covered hidden."""
    lo, hi = quad.min(axis=0), quad.max(axis=0)
    if lo[0] < margin or lo[1] < margin or hi[0] > width - margin or hi[1] > height - margin:
        return False
    return max(covered_fractions([*quads, quad])) <= max_covered


def place_cards(width: int, height: int, count: int, settings: SceneSettings,
                rng: random.Random, layout: str = "scatter") -> List[np.ndarray]:
    """Up to `count` card quads in drawing order (later cards lie on top), every card in frame
    and none hidden more than max_covered_fraction.

    scatter: independent random size, position and rotation per card.
    cluster: one card size per scene (one camera distance); most cards are pushed against an
        earlier card (square to it, exerted at 90 degrees or upside down) and offset by a fraction
        of a card: rows in play, stacks and piles, so cards overlap a lot.
    fan: a fanned hand of 3-8 cards around one pivot, then the rest as in cluster.
    """
    short = min(width, height)
    # Crowded scenes use smaller cards so they still fit
    min_w = short * (0.11 if count > 10 else 0.15)
    max_w = short * (0.20 if count > 10 else 0.30)
    base_w = rng.uniform(min_w, max_w)
    quads: List[np.ndarray] = []
    poses: List[Tuple[float, float, float, float]] = []  # centre x, centre y, width, angle

    def add(cx: float, cy: float, card_w: float, angle: float) -> None:
        quad = card_quad((cx, cy), card_w, settings.card_aspect, angle)
        if fits(quads, quad, width, height, settings.max_covered_fraction):
            quads.append(quad)
            poses.append((cx, cy, card_w, angle))

    if layout == "fan":
        pivot = (rng.uniform(0.25, 0.75) * width, rng.uniform(0.3, 0.8) * height)
        step = rng.uniform(10.0, 22.0)
        n = min(count, rng.randint(3, 8))
        first = rng.uniform(-180.0, 180.0) - step * (n - 1) / 2
        # Pivot below the card centres, so the cards' lower corners bunch together
        radius = base_w / settings.card_aspect * rng.uniform(0.3, 0.6)
        for k in range(n):
            angle = first + k * step
            a = math.radians(angle)
            # A card's "up" direction at angle a is (sin a, -cos a), as card_quad rotates it
            add(pivot[0] + radius * math.sin(a), pivot[1] - radius * math.cos(a), base_w, angle)

    for _ in range(count * 4):
        if len(quads) >= count:
            break
        if layout != "scatter" and poses and rng.random() < 0.8:
            ax, ay, aw, angle = rng.choice(poses)
            card_w = aw * rng.uniform(0.95, 1.05)
            turn = rng.choice((0.0, 0.0, 90.0, -90.0, 180.0)) + rng.gauss(0.0, 6.0)
            dist = rng.uniform(0.3, 1.0) * card_w / settings.card_aspect
            d = rng.uniform(-math.pi, math.pi)
            add(ax + dist * math.cos(d), ay + dist * math.sin(d), card_w, angle + turn)
        else:
            card_w = rng.uniform(min_w, max_w) if layout == "scatter" else base_w * rng.uniform(0.9, 1.1)
            add(rng.uniform(0, width), rng.uniform(0, height), card_w, rng.uniform(-180.0, 180.0))
    return quads


# ==============================================================================
# Occluders
# ==============================================================================
SKIN_TONES = ((190, 210, 245), (150, 180, 225), (110, 150, 205), (80, 115, 165), (55, 80, 120))  # BGR
OCCLUDER_KINDS = ("hand", "die", "token")


def occluder_polygon(kind: str, center: np.ndarray, card_w: float, rng: random.Random) -> np.ndarray:
    """A convex polygon (N x 2): a hand / finger (long ellipse), die (square) or token (disc)."""
    if kind == "die":
        side = card_w * rng.uniform(0.2, 0.35)
        return cv2.boxPoints(((float(center[0]), float(center[1])), (side, side),
                              rng.uniform(0, 90))).astype(np.float32)
    if kind == "hand":
        rx, ry = card_w * rng.uniform(0.3, 0.6), card_w * rng.uniform(0.8, 1.6)
    else:
        rx = ry = card_w * rng.uniform(0.12, 0.25)
    t = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    a = rng.uniform(0, math.pi)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return (np.stack([rx * np.cos(t), ry * np.sin(t)], axis=1) @ rot.T + center).astype(np.float32)


def place_occluders(quads: Sequence[np.ndarray], settings: SceneSettings,
                    rng: random.Random) -> List[Dict[str, Any]]:
    """With occluder_probability, 1-3 hands / dice / tokens over or at the edge of cards.

    One is kept only if no card ends up more than max_covered_fraction hidden by later cards and
    objects together. A hand may reach in from outside the frame.
    """
    if not quads or rng.random() >= settings.occluder_probability:
        return []
    card_w = float(np.median([np.linalg.norm(q[1] - q[0]) for q in quads]))
    wanted = rng.randint(1, 3)
    occluders: List[Dict[str, Any]] = []
    for _ in range(wanted * 6):
        if len(occluders) >= wanted:
            break
        kind = rng.choice(OCCLUDER_KINDS)
        quad = rng.choice(quads)
        middle = quad.mean(axis=0)
        # Somewhere between the card's middle and a little past one of its corners
        center = middle + (quad[rng.randrange(4)] - middle) * rng.uniform(0.3, 1.3)
        poly = occluder_polygon(kind, center, card_w, rng)
        shapes = [*quads, *(o["poly"] for o in occluders), poly]
        if max(covered_fractions(shapes)[:len(quads)]) > settings.max_covered_fraction:
            continue
        if kind == "hand":
            color = np.array(rng.choice(SKIN_TONES), np.float32) * rng.uniform(0.85, 1.1)
        elif kind == "die" and rng.random() < 0.5:
            color = np.full(3, 235.0, np.float32)
        else:
            color = np.array([rng.randint(15, 240) for _ in range(3)], np.float32)
        occluders.append({"kind": kind, "poly": poly, "color": color})
    return occluders


def draw_occluder(canvas: np.ndarray, poly: np.ndarray, color: np.ndarray, rng: random.Random) -> None:
    """A solid object with a soft drop shadow, lit brighter toward its middle, plus texture noise.
    Only the region around it is processed."""
    ch, cw = canvas.shape[:2]
    size = float(np.ptp(poly, axis=0).max())
    pad = size * 0.1 + 4
    x0, y0 = np.maximum(np.floor(poly.min(axis=0) - pad), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(poly.max(axis=0) + pad), (cw, ch)).astype(int)
    if x1 <= x0 or y1 <= y0:
        return
    roi = canvas[y0:y1, x0:x1]
    mask8 = np.zeros(roi.shape[:2], np.uint8)
    cv2.fillPoly(mask8, [np.round(poly - (x0, y0)).astype(np.int32)], 255, cv2.LINE_AA)
    mask = mask8.astype(np.float32) / 255.0

    shift = size * 0.03 + 2
    shadow = cv2.warpAffine(mask, np.float32([[1, 0, shift], [0, 1, shift]]), mask.shape[::-1])
    shadow = cv2.GaussianBlur(shadow, (0, 0), max(1.0, size * 0.03)) * rng.uniform(0.25, 0.45)
    out = roi.astype(np.float32) * (1.0 - shadow[..., None])

    depth = cv2.distanceTransform((mask8 > 127).astype(np.uint8), cv2.DIST_L2, 5)
    shade = 0.7 + 0.4 * np.clip(depth / (depth.max() + 1e-6), 0, 1)
    noise = np.random.default_rng(rng.randrange(2**32)).normal(0, 6.0, out.shape)
    fill = color * shade[..., None] + noise
    out = fill * mask[..., None] + out * (1.0 - mask[..., None])
    roi[:] = np.clip(out, 0, 255).astype(np.uint8)


def project_quads(quads: List[np.ndarray], width: int, height: int,
                  rng: random.Random) -> List[np.ndarray]:
    """One shared tilted-camera view (perspective + rotation), refit so every card stays in frame."""
    src = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    strength = rng.uniform(0.0, 0.18)
    dst = src + np.array([[rng.uniform(-1, 1) * width * strength,
                           rng.uniform(-1, 1) * height * strength] for _ in range(4)], np.float32)
    transform = np.eye(3)
    transform[:2] = cv2.getRotationMatrix2D((width / 2, height / 2), rng.uniform(-35, 35), 1.0)
    transform = transform @ cv2.getPerspectiveTransform(src, dst)

    projected = [cv2.perspectiveTransform(q[None].astype(np.float64), transform)[0] for q in quads]
    points = np.concatenate(projected)
    lo, hi = points.min(axis=0), points.max(axis=0)
    margin = min(width, height) * 0.02
    scale = min(1.0, (width - 2 * margin) / (hi[0] - lo[0]), (height - 2 * margin) / (hi[1] - lo[1]))
    center = (lo + hi) / 2
    fit = np.array([[scale, 0, width / 2 - scale * center[0]],
                    [0, scale, height / 2 - scale * center[1]], [0, 0, 1]])
    return [cv2.perspectiveTransform(q[None].astype(np.float64), fit @ transform)[0].astype(np.float32)
            for q in quads]


# ==============================================================================
# Rendering
# ==============================================================================
def composite_card(canvas: np.ndarray, card_rgba: np.ndarray, quad: np.ndarray,
                   rng: random.Random, sleeved: bool,
                   sleeve_scale: Tuple[float, float] = (1.025, 1.05),
                   sleeve_opacity: Tuple[float, float] = (0.6, 1.0)) -> None:
    """Warp a BGRA card onto `canvas` at exactly `quad`, with a soft drop shadow and sleeve rim.

    Only the region around the card is processed. The label is `quad` itself: shadow and
    sleeve rim lie outside it.
    """
    th, tw = card_rgba.shape[:2]
    ch, cw = canvas.shape[:2]
    card_px = float(np.linalg.norm(quad[1] - quad[0]))
    pad = card_px * 0.1 + 4
    x0, y0 = np.maximum(np.floor(quad.min(axis=0) - pad), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(quad.max(axis=0) + pad), (cw, ch)).astype(int)
    roi = canvas[y0:y1, x0:x1]
    local = (quad - np.array([x0, y0], np.float32)).astype(np.float32)
    size = (roi.shape[1], roi.shape[0])

    # Pixel centres run 0..w-1, so the card's outer edges sit at -0.5 and w-0.5
    src = np.array([[-0.5, -0.5], [tw - 0.5, -0.5], [tw - 0.5, th - 0.5], [-0.5, th - 0.5]], np.float32)
    matrix = cv2.getPerspectiveTransform(src, local)
    alpha = card_rgba[:, :, 3].astype(np.float32) / 255.0
    warped_alpha = cv2.warpPerspective(alpha, matrix, size, flags=cv2.INTER_LINEAR)
    warped = cv2.warpPerspective(card_rgba[:, :, :3].astype(np.float32) * alpha[..., None], matrix,
                                 size, flags=cv2.INTER_AREA)
    out = roi.astype(np.float32)

    # Soft drop shadow: the card's own (rounded) silhouette, shifted down-right and blurred
    dx, dy = card_px * 0.012 + 1, card_px * 0.018 + 2
    shadow = cv2.warpAffine(warped_alpha, np.float32([[1, 0, dx], [0, 1, dy]]), size)
    shadow = cv2.GaussianBlur(shadow, (0, 0), max(1.0, card_px * 0.01)) * rng.uniform(0.18, 0.35)
    out *= 1.0 - shadow[..., None]

    if sleeved:
        # Coloured-back sleeves show a thin rim of colour around the card
        center = local.mean(axis=0)
        rim = np.round((local - center) * rng.uniform(*sleeve_scale) + center).astype(np.int32)
        rim_mask = np.zeros(out.shape[:2], np.float32)
        cv2.fillConvexPoly(rim_mask, rim, 1.0, cv2.LINE_AA)
        color = np.array(rng.choice(SLEEVE_COLORS), np.float32)
        rim_mask *= rng.uniform(*sleeve_opacity)
        out = out * (1 - rim_mask[..., None]) + color * rim_mask[..., None]

    out = warped + out * (1.0 - warped_alpha[..., None])
    roi[:] = np.clip(out, 0, 255).astype(np.uint8)


def degrade_full_scene(scene: np.ndarray, rng: random.Random,
                       profile: Optional[DegradeProfile] = None) -> np.ndarray:
    """Cast shadow, uneven lighting, white balance, low resolution, blur, sensor noise and JPEG
    artefacts (corruption.yaml, via SceneSettings.degrade)."""
    return Corruptor(rng).random_degrade(scene, profile)


# ==============================================================================
# Scenes
# ==============================================================================
def obb_label_line(quad: np.ndarray, width: int, height: int, class_id: int = 0) -> str:
    """`class x1 y1 ... x4 y4`, corners normalized to [0, 1] by the canvas size."""
    norm = np.clip(np.asarray(quad, np.float64) / (width, height), 0.0, 1.0)
    return f"{class_id} " + " ".join(f"{v:.6f}" for v in norm.reshape(-1))


def render_scene(index: int, seed: int, card_paths: Sequence[Path], backgrounds: Sequence[Path],
                 settings: SceneSettings) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Render one scene. Returns (BGR image, record of its cards' scans and corners)."""
    rng = random.Random(f"{seed}:{index}")
    width, height = canvas_size(settings.imgsz, rng)
    canvas, bg_source = make_background(backgrounds, width, height,
                                        settings.photo_background_probability, rng)

    count = 0 if rng.random() < settings.empty_scene_probability else rng.randint(1, settings.max_cards)
    layout = choose_layout(settings, rng)
    quads = place_cards(width, height, count, settings, rng, layout) if count else []
    tilted = bool(quads) and rng.random() < settings.camera_view_probability
    if tilted:
        quads = project_quads(quads, width, height, rng)
    # In image space, after the camera tilt, so the coverage check sees what the camera sees
    occluders = place_occluders(quads, settings, rng)

    cards = []
    for quad, path in zip(quads, rng.sample(list(card_paths), k=len(quads))):
        on_screen_h = max(np.linalg.norm(quad[3] - quad[0]), np.linalg.norm(quad[2] - quad[1]))
        card = create_rounded_card_rgba(load_card(Path(path), on_screen_h), settings.corner_radius_ratio)
        card = apply_card_lighting_and_glare(card, settings, rng)
        sleeved = rng.random() < settings.sleeve_probability
        composite_card(canvas, card, quad, rng, sleeved, settings.sleeve_scale, settings.sleeve_opacity)
        cards.append({"scan": Path(path).as_posix(), "sleeved": sleeved,
                      "quad": np.round(quad, 3).tolist()})

    for occ in occluders:
        draw_occluder(canvas, occ["poly"], occ["color"], rng)

    record = {"width": width, "height": height, "background": bg_source, "layout": layout,
              "tilted": tilted, "cards": cards,
              "occluders": [{"kind": o["kind"], "poly": np.round(o["poly"], 1).tolist()}
                            for o in occluders]}
    return degrade_full_scene(canvas, rng, settings.degrade), record


def scene_labels(record: Dict[str, Any]) -> str:
    """The YOLO-OBB label file for a scene (empty for card-free scenes)."""
    return "".join(obb_label_line(np.array(c["quad"]), record["width"], record["height"]) + "\n"
                   for c in record["cards"])


def draw_labels(image: np.ndarray, record: Dict[str, Any]) -> np.ndarray:
    """Preview: each label in green, its TL corner (card as printed) marked red, occluders blue."""
    view = image.copy()
    t = max(2, round(min(view.shape[:2]) / 400))
    for occ in record.get("occluders", []):
        poly = np.round(np.array(occ["poly"])).astype(np.int32)
        cv2.polylines(view, [poly], True, (255, 0, 0), t, cv2.LINE_AA)
    for card in record["cards"]:
        quad = np.round(np.array(card["quad"])).astype(np.int32)
        cv2.polylines(view, [quad], True, (0, 255, 0), t, cv2.LINE_AA)
        cv2.circle(view, tuple(int(v) for v in quad[0]), t * 3, (0, 0, 255), -1)
    return view


# ==============================================================================
# Dataset
# ==============================================================================
_WORKER: Dict[str, Any] = {}  # set once per worker process, so each task only sends an index


def _init_worker(card_paths: List[Path], backgrounds: List[Path], settings: SceneSettings) -> None:
    cv2.setNumThreads(1)  # one scene per process already fills every core
    _WORKER.update(card_paths=card_paths, backgrounds=backgrounds, settings=settings)


def _render_to_disk(job: Tuple[str, int, int, Path, int, str, int]) -> Dict[str, Any]:
    split, index, seed, out_dir, preview, fmt, quality = job
    image, record = render_scene(index, seed, _WORKER["card_paths"], _WORKER["backgrounds"],
                                 _WORKER["settings"])
    stem = f"{split}_{index:05d}"
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality] if fmt == "jpg" else []
    if not cv2.imwrite(str(out_dir / split / "images" / f"{stem}.{fmt}"), image, params):
        raise OSError(f"Could not write {stem}.{fmt}")
    (out_dir / split / "labels" / f"{stem}.txt").write_text(scene_labels(record), encoding="utf-8")
    if index < preview:
        cv2.imwrite(str(out_dir / "preview" / f"{stem}.jpg"), draw_labels(image, record))
    return {"scene": stem, "seed": seed, **record}


def build_split(pool: ProcessPoolExecutor, split: str, count: int, seed: int, out_dir: Path,
                preview: int, fmt: str, quality: int) -> None:
    for sub in ("images", "labels"):
        (out_dir / split / sub).mkdir(parents=True, exist_ok=True)
    jobs = [(split, i, seed, out_dir, preview, fmt, quality) for i in range(count)]
    with (out_dir / f"{split}_scenes.jsonl").open("w", encoding="utf-8") as manifest:
        # map keeps scene order, so the manifest lines up with the file names
        for record in tqdm(pool.map(_render_to_disk, jobs, chunksize=8), total=count,
                           desc=split, unit="scene"):
            manifest.write(json.dumps(record) + "\n")


def write_dataset_yaml(out_dir: Path) -> Path:
    names = "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASS_NAMES))
    yaml_path = out_dir / "lorcana_obb.yaml"
    yaml_path.write_text(
        "# Written by scripts/02b_generate_detector_scenes.py\n"
        f"path: {json.dumps(out_dir.resolve().as_posix())}\n"
        + "".join(f"{split}: {split}/images\n" for split in SPLITS)
        + f"names:\n{names}", encoding="utf-8")
    return yaml_path


def main() -> None:
    cfg = load_project_config()
    train_cfg = cfg.paths["detector_training"]
    gen = load_yaml(CONFIG_DIR / "generate.yaml")["detector_scenes"]
    try:
        corruption = CorruptionSettings.load()
    except (TypeError, ValueError) as exc:
        sys.exit(f"configs/corruption.yaml: {exc}")
    profile = corruption.profile
    d = {**gen, "max_covered_fraction": profile.max_covered_fraction,  # flag defaults
         "occluder_probability": profile.occluder_probability,
         "glare_probability": profile.glare_probability,
         "sleeve_probability": corruption.sleeve_probability}

    parser = argparse.ArgumentParser(description="Generate a synthetic YOLO-OBB dataset of Lorcana cards.")
    parser.add_argument("--images-dir", type=Path, default=cfg.path("database", "reference_images_dir"))
    parser.add_argument("--backgrounds-dir", type=Path, default=cfg.resolve_path(train_cfg["backgrounds_dir"]))
    parser.add_argument("--out-dir", type=Path, default=cfg.resolve_path(train_cfg["dataset_dir"]))
    for split in SPLITS:
        parser.add_argument(f"--{split}-count", type=int, default=int(gen[f"{split}_count"]),
                            help=f"{split} scenes (default: generate.yaml detector_scenes.{split}_count)")
    parser.add_argument("--format", choices=("jpg", "png"), default=str(gen["format"]))
    parser.add_argument("--quality", type=int, default=int(gen["quality"]),
                        help="JPEG quality of the saved scenes (default: generate.yaml)")
    parser.add_argument("--imgsz", type=int, default=int(d["imgsz"]), help="Long side of each scene")
    parser.add_argument("--max-cards", type=int, default=int(d["max_cards"]))
    parser.add_argument("--max-covered", type=float, default=float(d["max_covered_fraction"]),
                        help="Largest fraction of a card other cards and objects may cover")
    parser.add_argument("--overlap-layout-probability", type=float, default=float(d["overlap_layout_probability"]),
                        help="Share of scenes laid out as stacks / rows / fans instead of a scatter")
    parser.add_argument("--occluder-probability", type=float, default=float(d["occluder_probability"]),
                        help="Share of scenes with hands, dice or tokens over cards")
    parser.add_argument("--glare-probability", type=float, default=float(d["glare_probability"]))
    parser.add_argument("--sleeve-probability", type=float, default=float(d["sleeve_probability"]))
    parser.add_argument("--camera-view-probability", type=float, default=float(d["camera_view_probability"]))
    parser.add_argument("--empty-scene-probability", type=float, default=float(d["empty_scene_probability"]))
    parser.add_argument("--photo-background-probability", type=float,
                        default=float(d["photo_background_probability"]),
                        help="Share of scenes on a real background photo; the rest are synthetic")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--preview", type=int, default=12, help="Save the first N train scenes with labels drawn")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing dataset in --out-dir")
    args = parser.parse_args()
    counts = {split: getattr(args, f"{split}_count") for split in SPLITS}
    seeds = {split: int(gen["split_seeds"][split]) for split in SPLITS}
    if len(set(seeds.values())) < len(seeds):
        sys.exit(f"generate.yaml detector_scenes.split_seeds must differ per split, got {seeds}")
    if min(counts.values()) <= 0:
        parser.error(f"Every split needs at least one scene, got {counts}")

    settings = SceneSettings(
        imgsz=args.imgsz, max_cards=args.max_cards, max_covered_fraction=args.max_covered,
        overlap_layout_probability=args.overlap_layout_probability,
        occluder_probability=args.occluder_probability,
        card_aspect=float(gen["card_aspect"]),
        corner_radius_ratio=float(gen["corner_radius_ratio"]),
        glare_probability=args.glare_probability, sleeve_probability=args.sleeve_probability,
        camera_view_probability=args.camera_view_probability,
        empty_scene_probability=args.empty_scene_probability,
        photo_background_probability=args.photo_background_probability,
        glare_opacity=profile.glare_opacity, card_contrast=corruption.card_contrast,
        card_brightness=corruption.card_brightness, sleeve_scale=corruption.sleeve_scale,
        sleeve_opacity=corruption.sleeve_opacity, degrade=corruption.scene_profile())
    try:
        settings.validate()
    except ValueError as exc:
        parser.error(str(exc))

    card_paths = load_card_paths(args.images_dir)
    if len(card_paths) < settings.max_cards:
        sys.exit(f"Only {len(card_paths)} card scans in {args.images_dir}; "
                 "run scripts/01_ingest_catalog.py first")
    found = load_card_paths(args.backgrounds_dir) if args.backgrounds_dir.is_dir() else []
    backgrounds, skipped = usable_photos(found)
    if skipped:
        print(f"Skipping {len(skipped)} of {len(found)} files in {args.backgrounds_dir}:")
        for path, reason in skipped[:10]:
            print(f"  {path.relative_to(args.backgrounds_dir)}: {reason}")
        if len(skipped) > 10:
            print(f"  ... and {len(skipped) - 10} more")

    # Never mix scenes from two runs: stale files from a larger earlier run would stay behind
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        if not args.overwrite:
            sys.exit(f"{args.out_dir} already has a dataset; pass --overwrite to replace it")
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True)
    if args.preview:
        (args.out_dir / "preview").mkdir()

    if backgrounds:
        share = round(settings.photo_background_probability * 100)
        bg_text = (f"{len(backgrounds)} background photos ({share}% of scenes; the rest synthetic, "
                   "incl. recoloured photos and collages)")
    else:
        bg_text = f"no photos in {args.backgrounds_dir} (synthetic backgrounds only)"
    print(f"{len(card_paths)} card scans, {bg_text}, {args.workers} workers -> {args.out_dir}")
    print("Scenes: " + " / ".join(f"{n} {split}" for split, n in counts.items()))
    with ProcessPoolExecutor(args.workers, initializer=_init_worker,
                             initargs=(card_paths, backgrounds, settings)) as pool:
        for split, n in counts.items():
            build_split(pool, split, n, seeds[split], args.out_dir,
                        args.preview if split == "train" else 0, args.format, args.quality)

    yaml_path = write_dataset_yaml(args.out_dir)
    print(f"Dataset ready -> {yaml_path}\nTrain with: python scripts/02c_train_yolo_obb.py")


if __name__ == "__main__":
    main()
