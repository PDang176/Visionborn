"""Image corruptions: the lighting, optics, sensor and occlusion damage a real camera adds.

One `Corruptor` serves both kinds of caller:

  * Random degradation for synthetic data. `random_degrade(image, profile)` draws a random mix
    of corruptions. Both synthetic datasets take their values from configs/corruption.yaml
    (`CorruptionSettings.load()`): scripts/02b_generate_detector_scenes.py for whole tabletop
    scenes and scripts/03c_generate_corrupted_cards.py for single card crops.
  * Controlled sweeps for the benchmark. `apply_sweep(image, kind, level)` applies one
    corruption at one strength, with the levels listed in benchmark.yaml corruption_sweeps
    (`sweep_levels()` reads them).

Every corruption is also a method of its own (`gaussian_blur`, `occlusion`, ...). A parameter
given as a number is used as is; given as a (low, high) tuple, it is drawn uniformly from that
range with the Corruptor's random generator. Seed the Corruptor (or hand it an existing
random.Random) and its output is reproducible.

Images are uint8 numpy arrays: grayscale, BGR or BGRA. Methods never change their input. Colour
corruptions leave a BGRA image's alpha channel as it is; geometric ones (tilt) move it with the
image.
"""
from __future__ import annotations

if __name__ == "__main__":  # library module: import it, don't run it
    raise SystemExit("src/utils/corruptions.py is a library module and can't be run on its own. "
                     "Import it (from src.utils.corruptions import ...) or run a script in scripts/.")

import math
import random
from pathlib import Path
from dataclasses import dataclass, fields, replace
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from src.utils.config import CONFIG_DIR, load_yaml

Value = Union[float, Tuple[float, float]]
OcclusionKind = Literal["edge", "corner", "blob"]
OcclusionFill = Union[Literal["black", "solid"], np.ndarray]

OCCLUSION_KINDS: Tuple[OcclusionKind, ...] = ("edge", "corner", "blob")
# Occluder colours (BGR) for fill="solid": skin tones, plus common dice / token / sleeve colours
SOLID_FILLS = ((190, 210, 245), (150, 180, 225), (110, 150, 205), (80, 115, 165), (55, 80, 120),
               (235, 235, 235), (30, 30, 30), (40, 40, 160), (150, 60, 30), (40, 120, 40))
# Card sleeve colours (BGR), seen as a rim around a sleeved card
SLEEVE_COLORS = ((30, 30, 30), (40, 40, 160), (150, 60, 30), (40, 120, 40), (200, 200, 200),
                 (120, 40, 120), (20, 140, 200))

# apply_sweep kind -> benchmark.yaml corruption_sweeps key
SWEEP_CONFIG_KEYS = {
    "blur": "gaussian_blur_kernels",       # Gaussian kernel size; 0 = none
    "tilt": "perspective_tilt_degrees",    # camera tilt off the card's normal
    "glare": "glare_opacity_levels",       # opacity of a sleeve reflection streak
    "occlusion": "occlusion_ratios",       # fraction of the card covered
}


@dataclass(frozen=True)
class DegradeProfile:
    """How often, and how strongly, random_degrade applies each corruption.

    Ranges are (low, high), drawn uniformly. Corruptions with probability 0 are skipped without
    drawing any random numbers.
    """

    # Geometry and covering (applied first: they happen in the world, before the lens)
    tilt_probability: float = 0.0
    tilt_degrees: Tuple[float, float] = (5.0, 30.0)
    occluder_probability: float = 0.0
    max_covered_fraction: float = 0.55     # a cover hides a fraction drawn from [0, this]
    shadow_probability: float = 0.0
    shadow_strength: Tuple[float, float] = (0.2, 0.5)
    glare_probability: float = 0.0
    glare_opacity: Tuple[float, float] = (0.25, 0.65)
    # Lighting (always applied): overall gain, a linear left-right / top-bottom falloff, white balance
    lighting_gain: Tuple[float, float] = (0.65, 1.25)
    lighting_slope: float = 0.2            # max gain change from centre to each edge
    white_balance: float = 0.1             # max per-channel gain change
    # Camera
    low_resolution_probability: float = 0.35
    low_resolution_scale: Tuple[float, float] = (0.45, 0.80)
    blur_probability: float = 0.4
    blur_sigma: Tuple[float, float] = (0.3, 1.2)  # per 640 px of the image's long side
    motion_blur_probability: float = 0.15
    motion_blur_lengths: Tuple[int, ...] = (3, 5, 7)
    noise_sigma: Tuple[float, float] = (2.0, 9.0)  # always applied
    jpeg_probability: float = 0.6
    jpeg_quality: Tuple[int, int] = (65, 95)

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "DegradeProfile":
        """A profile from a config mapping (e.g. corruption.yaml's `profile`). Lists become
        tuples; fields left out keep their defaults; unknown fields are an error."""
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"Unknown DegradeProfile fields: {unknown}")
        profile = cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()})
        profile.validate()
        return profile

    def validate(self) -> None:
        for name in ("tilt_probability", "occluder_probability", "max_covered_fraction",
                     "shadow_probability", "glare_probability", "low_resolution_probability",
                     "blur_probability", "motion_blur_probability", "jpeg_probability"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")


@dataclass(frozen=True)
class CorruptionSettings:
    """configs/corruption.yaml: one set of corruption values for every synthetic dataset.

    `profile` holds the DegradeProfile fields; the rest are applied by the scripts themselves
    while they lay a card out (a sleeve rim, the detector's corner error).
    """

    profile: DegradeProfile
    card_contrast: Tuple[float, float] = (0.82, 1.18)   # each card's own brightness / contrast
    card_brightness: Tuple[float, float] = (-22.0, 22.0)
    sleeve_probability: float = 0.40                    # cards in a coloured sleeve
    sleeve_scale: Tuple[float, float] = (1.025, 1.05)   # sleeve outline / card outline
    sleeve_opacity: Tuple[float, float] = (0.6, 1.0)
    crop_jitter: float = 0.02          # crops only: corner error, as a fraction of card size

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "CorruptionSettings":
        """From a flat mapping of DegradeProfile fields plus this class's own fields."""
        own = {f.name for f in fields(cls)} - {"profile"}
        settings = cls(profile=DegradeProfile.from_dict({k: v for k, v in values.items() if k not in own}),
                       **{k: tuple(float(x) for x in v) if isinstance(v, list) else float(v)
                          for k, v in values.items() if k in own})
        if not 0.0 <= settings.sleeve_probability <= 1.0:
            raise ValueError("sleeve_probability must be between 0 and 1")
        if not 0.0 <= settings.crop_jitter < 0.5:
            raise ValueError("crop_jitter must be in [0, 0.5)")
        return settings

    @classmethod
    def load(cls, path: Union[str, Path, None] = None) -> "CorruptionSettings":
        """Read configs/corruption.yaml (or `path`)."""
        return cls.from_dict(load_yaml(path or CONFIG_DIR / "corruption.yaml"))

    def scene_profile(self) -> DegradeProfile:
        """The profile for a whole tabletop scene (02b), which draws its own occluders and glare
        per card and tilts its own camera (keeping the labels in step), so random_degrade must
        not add them again."""
        return replace(self.profile, tilt_probability=0.0, occluder_probability=0.0,
                       glare_probability=0.0)


def sweep_levels(benchmark_cfg: Dict[str, Any]) -> Dict[str, List[float]]:
    """apply_sweep kind -> its levels, from a loaded benchmark.yaml."""
    sweeps = benchmark_cfg["corruption_sweeps"]
    return {kind: list(sweeps[key]) for kind, key in SWEEP_CONFIG_KEYS.items() if key in sweeps}


# ==============================================================================
# Channel helpers
# ==============================================================================
def _check(image: np.ndarray) -> None:
    if image.dtype != np.uint8 or image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (1, 3, 4)):
        raise ValueError(f"Expected a uint8 grayscale, BGR or BGRA image, got {image.dtype} {image.shape}")


def _split_alpha(image: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """(colour channels, alpha or None)."""
    _check(image)
    if image.ndim == 3 and image.shape[2] == 4:
        return image[:, :, :3], image[:, :, 3]
    return image, None


def _merge_alpha(color: np.ndarray, alpha: Optional[np.ndarray]) -> np.ndarray:
    return color if alpha is None else np.dstack([color, alpha])


def _to_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(image, 0, 255).astype(np.uint8)


def _channels(image: np.ndarray) -> int:
    return 1 if image.ndim == 2 else image.shape[2]


# ==============================================================================
# Corruptor
# ==============================================================================
class Corruptor:
    """Applies corruptions to images, drawing random choices from one seeded generator.

    Args:
        seed: an int or str seed, an existing random.Random to share (its stream continues
            here), or None for an unseeded generator.
    """

    def __init__(self, seed: Union[int, str, random.Random, None] = None) -> None:
        self.rng = seed if isinstance(seed, random.Random) else random.Random(seed)

    # --- Sampling -----------------------------------------------------------------------------
    def sample(self, value: Value) -> float:
        """`value` itself, or a uniform draw from a (low, high) range."""
        if isinstance(value, (tuple, list)):
            return self.rng.uniform(float(value[0]), float(value[1]))
        return float(value)

    def sample_int(self, value: Union[int, Tuple[int, int]]) -> int:
        """`value` itself, or a uniform integer draw from an inclusive (low, high) range."""
        if isinstance(value, (tuple, list)):
            return self.rng.randint(int(value[0]), int(value[1]))
        return int(value)

    def _np_rng(self) -> np.random.Generator:
        return np.random.default_rng(self.rng.randrange(2**32))

    # --- Lighting -----------------------------------------------------------------------------
    def brightness_contrast(self, image: np.ndarray, contrast: Value = 1.0,
                            brightness: Value = 0.0) -> np.ndarray:
        """pixel * contrast + brightness."""
        color, alpha = _split_alpha(image)
        c, b = self.sample(contrast), self.sample(brightness)
        return _merge_alpha(_to_uint8(color.astype(np.float32) * c + b), alpha)

    def uneven_lighting(self, image: np.ndarray, gain: Value = 1.0, slope_x: Value = 0.0,
                        slope_y: Value = 0.0) -> np.ndarray:
        """Multiply by a lighting field: `gain` at the centre, changing linearly by `slope_x` /
        `slope_y` toward the right / bottom edge (and by minus that toward the left / top)."""
        color, alpha = _split_alpha(image)
        h, w = color.shape[:2]
        g, sx, sy = self.sample(gain), self.sample(slope_x), self.sample(slope_y)
        x = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
        y = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
        light = np.maximum(g + x * sx + y * sy, 0.0)
        if color.ndim == 3:
            light = light[..., None]
        return _merge_alpha(_to_uint8(color.astype(np.float32) * light), alpha)

    def white_balance(self, image: np.ndarray, gains: Sequence[Value] = (1.0, 1.0, 1.0)) -> np.ndarray:
        """Per-channel (B, G, R) gains: a colour cast from warm or cool light. No-op on grayscale."""
        color, alpha = _split_alpha(image)
        if _channels(color) != 3:
            return image.copy()
        balance = np.array([self.sample(g) for g in gains], np.float32)
        return _merge_alpha(_to_uint8(color.astype(np.float32) * balance), alpha)

    def shadow(self, image: np.ndarray, strength: Value = 0.4, coverage: Value = (0.2, 0.6),
               kind: Optional[OcclusionKind] = None) -> np.ndarray:
        """A soft cast shadow (a hand, a phone, the player's head) darkening part of the image.

        `strength` is how much light the shadow's core removes; `coverage` the fraction of the
        image it falls on, with a blurred edge.
        """
        color, alpha = _split_alpha(image)
        h, w = color.shape[:2]
        s = self.sample(strength)
        mask = self.occlusion_mask((h, w), coverage, kind).astype(np.float32) / 255.0
        mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, 0.08 * max(h, w)))
        shade = 1.0 - s * mask
        if color.ndim == 3:
            shade = shade[..., None]
        return _merge_alpha(_to_uint8(color.astype(np.float32) * shade), alpha)

    def glare(self, image: np.ndarray, opacity: Value = (0.25, 0.65)) -> np.ndarray:
        """A soft bright streak, like light reflecting off a sleeve or foil.

        `opacity` is how far the streak's core is pushed toward white (0 = none, 1 = white).
        """
        color, alpha = _split_alpha(image)
        h, w = color.shape[:2]
        streak = np.zeros((h, w), np.float32)
        p1 = (self.rng.randint(-w // 2, w), self.rng.randint(-h // 2, h))
        p2 = (self.rng.randint(0, int(w * 1.5)), self.rng.randint(0, int(h * 1.5)))
        cv2.line(streak, p1, p2, 1.0, thickness=self.rng.randint(max(3, w // 6), max(6, w // 2)))
        streak = cv2.GaussianBlur(streak, (0, 0), sigmaX=max(2, w // 10))
        streak *= self.sample(opacity)
        if color.ndim == 3:
            streak = streak[..., None]
        out = color.astype(np.float32)
        return _merge_alpha(_to_uint8(out + (255.0 - out) * streak), alpha)

    # --- Optics and resolution ----------------------------------------------------------------
    def low_resolution(self, image: np.ndarray, scale: Value = 0.5) -> np.ndarray:
        """Downscale by `scale` and back up to the original size: a lower-resolution camera, or
        a card far from it."""
        h, w = image.shape[:2]
        f = self.sample(scale)
        if f >= 1.0:
            return image.copy()
        small = cv2.resize(image, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    def gaussian_blur(self, image: np.ndarray, sigma: Optional[Value] = None,
                      kernel: Optional[int] = None) -> np.ndarray:
        """Defocus blur, by `sigma` (px) or by an odd `kernel` size (OpenCV derives sigma).
        0 for either leaves the image unchanged."""
        if (sigma is None) == (kernel is None):
            raise ValueError("Give exactly one of sigma or kernel")
        if kernel is not None:
            k = int(kernel)
            if k <= 1:
                return image.copy()
            if k % 2 == 0:
                raise ValueError(f"Blur kernel must be odd, got {k}")
            return cv2.GaussianBlur(image, (k, k), 0)
        s = self.sample(sigma)
        return image.copy() if s <= 0 else cv2.GaussianBlur(image, (0, 0), s)

    def motion_blur(self, image: np.ndarray, length: int = 5, angle: Value = 0.0) -> np.ndarray:
        """Linear blur `length` px long at `angle` degrees (0 = horizontal): a moving camera or card."""
        k = int(length)
        if k <= 1:
            return image.copy()
        a = math.radians(self.sample(angle))
        kernel = np.zeros((k, k), np.float32)
        c, r = (k - 1) / 2, (k - 1) / 2
        p1 = (round(c - r * math.cos(a)), round(c - r * math.sin(a)))
        p2 = (round(c + r * math.cos(a)), round(c + r * math.sin(a)))
        cv2.line(kernel, p1, p2, 1.0)
        return cv2.filter2D(image, -1, kernel / kernel.sum())

    # --- Sensor -------------------------------------------------------------------------------
    def noise(self, image: np.ndarray, sigma: Value = 5.0) -> np.ndarray:
        """Additive Gaussian sensor noise with standard deviation `sigma` (0-255 scale)."""
        color, alpha = _split_alpha(image)
        np_rng = self._np_rng()
        s = self.sample(sigma)
        if s <= 0:
            return image.copy()
        return _merge_alpha(_to_uint8(color.astype(np.float32) + np_rng.normal(0, s, color.shape)), alpha)

    def jpeg(self, image: np.ndarray, quality: Union[int, Tuple[int, int]] = 75) -> np.ndarray:
        """Round-trip through JPEG at `quality` (0-100): blocking and ringing artefacts."""
        color, alpha = _split_alpha(image)
        q = self.sample_int(quality)
        ok, encoded = cv2.imencode(".jpg", color, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            return image.copy()
        flag = cv2.IMREAD_GRAYSCALE if _channels(color) == 1 else cv2.IMREAD_COLOR
        decoded = cv2.imdecode(encoded, flag).reshape(color.shape)
        return _merge_alpha(decoded, alpha)

    # --- Geometry and covering ----------------------------------------------------------------
    def tilt_corners(self, size: Tuple[int, int], degrees: Value, axis: Value = (0.0, 180.0),
                     focal: float = 1.5) -> np.ndarray:
        """Where an image's corners [TL, TR, BR, BL] land when its plane is turned `degrees` away
        from the camera, about an in-plane axis at `axis` degrees (0 = horizontal: top and
        bottom edges change length).

        The camera sits `focal` x the long side away, on the image's centre line. The tilted
        image is centred in the original (width, height) and shrunk only if it would not fit.
        """
        w, h = size
        theta, phi = math.radians(self.sample(degrees)), math.radians(self.sample(axis))
        corners = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0],
                            [w / 2, h / 2, 0], [-w / 2, h / 2, 0]], np.float64)
        rotation = cv2.Rodrigues(np.array([math.cos(phi), math.sin(phi), 0.0]) * theta)[0]
        points = corners @ rotation.T
        f = focal * max(w, h)
        projected = points[:, :2] * (f / (f + points[:, 2]))[:, None]
        lo, hi = projected.min(axis=0), projected.max(axis=0)
        scale = min(1.0, w / (hi[0] - lo[0]), h / (hi[1] - lo[1]))
        return ((projected - (lo + hi) / 2) * scale + (w / 2, h / 2)).astype(np.float32)

    def perspective_tilt(self, image: np.ndarray, degrees: Value, axis: Value = (0.0, 180.0),
                         rectify: bool = True, focal: float = 1.5,
                         border: Union[int, Tuple[int, ...]] = 0) -> np.ndarray:
        """View the image from a camera tilted `degrees` off its normal (see tilt_corners).

        rectify=True warps the tilted view back to the original rectangle, as a detector's
        rectification would: the card's shape is restored, but the far side keeps the detail
        it lost to foreshortening. rectify=False returns the tilted view itself, on `border`.
        """
        h, w = image.shape[:2]
        src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
        dst = self.tilt_corners((w, h), degrees, axis, focal)
        matrix = cv2.getPerspectiveTransform(src, dst)
        tilted = cv2.warpPerspective(image, matrix, (w, h), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=border)
        if not rectify:
            return tilted
        return cv2.warpPerspective(tilted, matrix, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REPLICATE)

    def occlusion_mask(self, size_hw: Tuple[int, int], ratio: Value,
                       kind: Optional[OcclusionKind] = None) -> np.ndarray:
        """A uint8 mask (255 = covered) covering `ratio` of a (height, width) image.

        kind (random if None):
          edge   - a straight cut in from one side, slightly angled: a card lying on top
          corner - a diagonal cut across one corner: a card overlapping a corner
          blob   - an ellipse on or near the image: a finger, die or token
        """
        h, w = size_hw
        r = min(max(self.sample(ratio), 0.0), 1.0)
        kind = kind or self.rng.choice(OCCLUSION_KINDS)
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        xs, ys = xs / max(w - 1, 1), ys / max(h - 1, 1)  # normalised 0..1, so cuts suit any aspect

        if kind == "edge":
            # Score = distance in from the chosen side, along a direction tilted up to 20 degrees
            base = self.rng.choice((0.0, 90.0, 180.0, 270.0))
            a = math.radians(base + self.rng.uniform(-20.0, 20.0))
            score = (xs - 0.5) * math.cos(a) + (ys - 0.5) * math.sin(a)
        elif kind == "corner":
            cx, cy = self.rng.choice(((0, 0), (1, 0), (1, 1), (0, 1)))
            a = math.atan2(0.5 - cy, 0.5 - cx) + math.radians(self.rng.uniform(-15.0, 15.0))
            score = (xs - cx) * math.cos(a) + (ys - cy) * math.sin(a)
        elif kind == "blob":
            # Centred anywhere from the middle to just past an edge; elongated and rotated
            cx, cy = self.rng.uniform(-0.1, 1.1), self.rng.uniform(-0.1, 1.1)
            a = self.rng.uniform(0.0, math.pi)
            stretch = self.rng.uniform(1.0, 3.0)
            u = (xs - cx) * math.cos(a) + (ys - cy) * math.sin(a)
            v = -(xs - cx) * math.sin(a) + (ys - cy) * math.cos(a)
            score = u * u + (v * stretch) ** 2
        else:
            raise ValueError(f"Unknown occlusion kind {kind!r}; expected one of {OCCLUSION_KINDS}")

        mask = np.zeros((h, w), np.uint8)
        count = int(round(r * h * w))
        if count > 0:
            # The `count` lowest-scoring pixels: exactly `ratio` of the image is covered
            flat = score.ravel()
            covered = np.argpartition(flat, count - 1)[:count] if count < flat.size else slice(None)
            mask.ravel()[covered] = 255
        return mask

    def occlusion(self, image: np.ndarray, ratio: Value, kind: Optional[OcclusionKind] = None,
                  fill: OcclusionFill = "black") -> np.ndarray:
        """Cover `ratio` of the image (see occlusion_mask for the shapes).

        fill:
          "black"  - zeros, as detection.occlusion.mask_overlapping_cards blanks the parts of a
                     crop that another detected card lies on
          "solid"  - a shaded, slightly noisy object colour (skin, die, token, sleeve)
          an image - pasted under the mask, resized to fit: e.g. another card's scan
        """
        color, alpha = _split_alpha(image)
        mask = self.occlusion_mask(color.shape[:2], ratio, kind)
        out = color.copy()
        if isinstance(fill, str) and fill == "black":
            out[mask > 0] = 0
            return _merge_alpha(out, alpha)

        h, w = color.shape[:2]
        if isinstance(fill, np.ndarray):
            cover = cv2.resize(_split_alpha(fill)[0], (w, h), interpolation=cv2.INTER_AREA)
            if _channels(cover) != _channels(color):
                code = cv2.COLOR_GRAY2BGR if _channels(color) == 3 else cv2.COLOR_BGR2GRAY
                cover = cv2.cvtColor(cover, code)
            cover = cover.reshape(color.shape).astype(np.float32)
        elif fill == "solid":
            rgb = np.array(self.rng.choice(SOLID_FILLS), np.float32) * self.rng.uniform(0.85, 1.1)
            base = rgb if _channels(color) == 3 else np.float32(rgb.mean())
            # Lit brighter toward the object's middle, with a little surface texture
            depth = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
            shade = 0.75 + 0.35 * np.clip(depth / (depth.max() + 1e-6), 0, 1)
            if color.ndim == 3:
                shade = shade[..., None]
            cover = base * shade + self._np_rng().normal(0, 5.0, color.shape)
        else:
            raise ValueError(f"Unknown occlusion fill {fill!r}")

        # A one-pixel anti-aliased edge, as a real object's outline would have
        soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (3, 3), 0)
        if color.ndim == 3:
            soft = soft[..., None]
        blended = cover * soft + color.astype(np.float32) * (1.0 - soft)
        return _merge_alpha(_to_uint8(blended), alpha)

    def sleeve_rim(self, image: np.ndarray, quad: np.ndarray, scale: Value = (1.025, 1.05),
                   opacity: Value = (0.6, 1.0)) -> np.ndarray:
        """Draw a sleeve's coloured rim around the card at `quad` (4 x 2 corners): the card's
        outline grown by `scale` about its centre, in a random SLEEVE_COLORS colour. Paste the
        card over it afterwards; only the rim outside the card stays visible."""
        color, alpha = _split_alpha(image)
        quad = np.asarray(quad, np.float32)
        center = quad.mean(axis=0)
        rim = np.round((quad - center) * self.sample(scale) + center).astype(np.int32)
        mask = np.zeros(color.shape[:2], np.float32)
        cv2.fillConvexPoly(mask, rim, 1.0, cv2.LINE_AA)
        sleeve = np.array(self.rng.choice(SLEEVE_COLORS), np.float32)
        if _channels(color) == 1:
            sleeve = np.float32(sleeve.mean())
        mask *= self.sample(opacity)
        if color.ndim == 3:
            mask = mask[..., None]
        out = color.astype(np.float32) * (1 - mask) + sleeve * mask
        return _merge_alpha(_to_uint8(out), alpha)

    # --- Pipelines ----------------------------------------------------------------------------
    def random_degrade(self, image: np.ndarray, profile: Optional[DegradeProfile] = None,
                       applied: Optional[List[str]] = None) -> np.ndarray:
        """A random mix of corruptions, in the order they happen to a real photo: things in the
        scene (tilt, covering, shadow, glare), then lighting, then the camera's optics and sensor.

        Pass a list as `applied` to have the optional corruptions that were drawn appended to it
        (lighting, white balance and noise are always applied and not listed).
        """
        p, rng = profile or DegradeProfile(), self.rng
        h, w = image.shape[:2]
        out = image
        log = applied if applied is not None else []

        if p.tilt_probability > 0 and rng.random() < p.tilt_probability:
            out = self.perspective_tilt(out, p.tilt_degrees)
            log.append("tilt")
        if p.occluder_probability > 0 and rng.random() < p.occluder_probability:
            fill = rng.choice(("black", "solid"))
            out = self.occlusion(out, (0.0, p.max_covered_fraction), fill=fill)
            log.append(f"occlusion_{fill}")
        if p.shadow_probability > 0 and rng.random() < p.shadow_probability:
            out = self.shadow(out, p.shadow_strength)
            log.append("shadow")
        if p.glare_probability > 0 and rng.random() < p.glare_probability:
            out = self.glare(out, p.glare_opacity)
            log.append("glare")

        slope = (-p.lighting_slope, p.lighting_slope)
        out = self.uneven_lighting(out, p.lighting_gain, slope, slope)
        balance = (1.0 - p.white_balance, 1.0 + p.white_balance)
        out = self.white_balance(out, (balance, balance, balance))

        if rng.random() < p.low_resolution_probability:
            out = self.low_resolution(out, p.low_resolution_scale)
            log.append("low_resolution")
        if rng.random() < p.blur_probability:
            out = self.gaussian_blur(out, sigma=self.sample(p.blur_sigma) * max(w, h) / 640)
            log.append("blur")
        if rng.random() < p.motion_blur_probability:
            length = rng.choice(p.motion_blur_lengths)
            out = self.motion_blur(out, length, 0.0 if rng.random() < 0.5 else 90.0)
            log.append("motion_blur")

        out = self.noise(out, p.noise_sigma)
        if rng.random() < p.jpeg_probability:
            out = self.jpeg(out, p.jpeg_quality)
            log.append("jpeg")
        return out

    def apply_sweep(self, image: np.ndarray, kind: str, level: float, **kwargs: Any) -> np.ndarray:
        """One corruption at one benchmark sweep level (see sweep_levels / benchmark.yaml).

        kind: "blur" (kernel size), "tilt" (degrees), "glare" (opacity) or "occlusion"
        (covered fraction). Level 0 returns an unchanged copy. Extra keyword arguments go to
        the corruption's method (e.g. fill="solid" for occlusion).
        """
        if kind not in SWEEP_CONFIG_KEYS:
            raise ValueError(f"Unknown sweep {kind!r}; expected one of {tuple(SWEEP_CONFIG_KEYS)}")
        if level == 0:
            return image.copy()
        if kind == "blur":
            return self.gaussian_blur(image, kernel=int(level), **kwargs)
        if kind == "tilt":
            return self.perspective_tilt(image, float(level), **kwargs)
        if kind == "glare":
            return self.glare(image, float(level), **kwargs)
        return self.occlusion(image, float(level), **kwargs)
