"""Verify synthetic degradation transforms (src/utils/corruptions.py)."""
from __future__ import annotations

import random

import numpy as np
import pytest

from src.utils.config import load_project_config
from src.utils.corruptions import (OCCLUSION_KINDS, CorruptionSettings, Corruptor,
                                   DegradeProfile, sweep_levels)

# The shared corruption.yaml values; tilt, covering and glare on, as for card crops (03c)
SETTINGS = CorruptionSettings.load()
CROP_PROFILE = SETTINGS.profile


@pytest.fixture
def card() -> np.ndarray:
    """A 360x503 BGR card with detail everywhere (gradients plus a checkerboard)."""
    h, w = 503, 360
    ys, xs = np.mgrid[0:h, 0:w]
    checker = (((xs // 20) + (ys // 20)) % 2) * 120
    return np.dstack([xs * 255 // w, ys * 255 // h, checker + 60]).astype(np.uint8)


@pytest.mark.parametrize("method, kwargs", [
    ("brightness_contrast", {"contrast": 1.2, "brightness": 10}),
    ("uneven_lighting", {"gain": 0.8, "slope_x": 0.2, "slope_y": -0.2}),
    ("white_balance", {"gains": (0.9, 1.0, 1.1)}),
    ("shadow", {"strength": 0.5}),
    ("glare", {"opacity": 0.5}),
    ("low_resolution", {"scale": 0.5}),
    ("gaussian_blur", {"sigma": 2.0}),
    ("motion_blur", {"length": 7, "angle": 30}),
    ("noise", {"sigma": 8.0}),
    ("jpeg", {"quality": 40}),
    ("perspective_tilt", {"degrees": 30}),
    ("occlusion", {"ratio": 0.2}),
])
def test_each_corruption_keeps_shape_and_changes_image(card, method, kwargs):
    original = card.copy()
    out = getattr(Corruptor(0), method)(card, **kwargs)
    assert out.shape == card.shape and out.dtype == np.uint8
    assert not np.array_equal(out, card)
    assert np.array_equal(card, original), "input must not be modified"


def test_same_seed_reproduces_output(card):
    a = Corruptor("seed").random_degrade(card, CROP_PROFILE)
    b = Corruptor("seed").random_degrade(card, CROP_PROFILE)
    c = Corruptor("other").random_degrade(card, CROP_PROFILE)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_shared_rng_stream_continues(card):
    rng = random.Random(5)
    Corruptor(rng).random_degrade(card)
    after = rng.random()
    replay = random.Random(5)
    Corruptor(replay).random_degrade(card)
    assert replay.random() == after


@pytest.mark.parametrize("kind", OCCLUSION_KINDS)
@pytest.mark.parametrize("ratio", [0.1, 0.3])
def test_occlusion_mask_covers_exact_ratio(kind, ratio):
    mask = Corruptor(1).occlusion_mask((503, 360), ratio, kind)
    assert (mask > 0).mean() == pytest.approx(ratio, abs=1e-3)


def test_black_occlusion_matches_mask(card):
    out = Corruptor(3).occlusion(card, 0.25, "edge", fill="black")
    mask = Corruptor(3).occlusion_mask(card.shape[:2], 0.25, "edge")
    assert np.all(out[mask > 0] == 0)
    assert np.array_equal(out[mask == 0], card[mask == 0])


def test_image_fill_pastes_other_card(card):
    other = np.full((1000, 700, 3), 200, np.uint8)
    out = Corruptor(4).occlusion(card, 0.3, "corner", fill=other)
    mask = Corruptor(4).occlusion_mask(card.shape[:2], 0.3, "corner")
    inner = mask > 0
    assert np.abs(out[inner].astype(int) - 200).mean() < 5


def test_bgra_alpha_preserved_by_colour_corruptions(card):
    alpha = np.full(card.shape[:2], 255, np.uint8)
    alpha[:10] = 0
    bgra = np.dstack([card, alpha])
    c = Corruptor(2)
    for out in (c.glare(bgra, 0.6), c.noise(bgra, 5), c.jpeg(bgra, 50), c.brightness_contrast(bgra, 1.3)):
        assert out.shape == bgra.shape
        assert np.array_equal(out[:, :, 3], alpha)


def test_grayscale_supported(card):
    gray = card[:, :, 0].copy()
    out = Corruptor(0).random_degrade(gray, CROP_PROFILE)
    assert out.shape == gray.shape and out.dtype == np.uint8


def test_tilt_foreshortens_far_edge():
    # axis 0 = horizontal: tilting moves the top or bottom edge away and shortens it
    corners = Corruptor(0).tilt_corners((360, 503), 35, axis=0)
    top, bottom = np.linalg.norm(corners[1] - corners[0]), np.linalg.norm(corners[2] - corners[3])
    assert abs(top - bottom) > 20
    assert np.all(corners >= -1e-3) and np.all(corners <= (360 + 1e-3, 503 + 1e-3))


def test_stronger_blur_loses_more_detail(card):
    detail = [np.abs(np.diff(Corruptor(0).apply_sweep(card, "blur", k).astype(float), axis=1)).mean()
              for k in (0, 3, 7, 15)]
    assert detail == sorted(detail, reverse=True)


def test_sweep_levels_from_config(card):
    levels = sweep_levels(load_project_config().benchmark)
    assert set(levels) == {"blur", "tilt", "glare", "occlusion"}
    for kind, values in levels.items():
        for level in values:
            out = Corruptor(0).apply_sweep(card, kind, level)
            assert out.shape == card.shape
            if level == 0:
                assert np.array_equal(out, card)


def test_invalid_arguments(card):
    c = Corruptor(0)
    with pytest.raises(ValueError):
        c.gaussian_blur(card, kernel=4)
    with pytest.raises(ValueError):
        c.gaussian_blur(card)
    with pytest.raises(ValueError):
        c.occlusion(card, 0.2, kind="triangle")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        c.apply_sweep(card, "fog", 1)
    with pytest.raises(ValueError):
        c.noise(card.astype(np.float32), 5)


def test_profiles_valid():
    DegradeProfile().validate()
    CROP_PROFILE.validate()


def test_corruption_yaml_loads():
    assert isinstance(CROP_PROFILE.tilt_degrees, tuple)
    assert 0 <= SETTINGS.sleeve_probability <= 1 and 0 <= SETTINGS.crop_jitter < 0.5
    with pytest.raises(ValueError):
        CorruptionSettings.from_dict({"fog_probability": 0.5})
    with pytest.raises(ValueError):
        CorruptionSettings.from_dict({"glare_probability": 1.5})
    with pytest.raises(ValueError):
        CorruptionSettings.from_dict({"sleeve_probability": 2})


def test_scene_profile_leaves_tilt_covering_and_glare_to_the_scene():
    scene = SETTINGS.scene_profile()
    assert scene.tilt_probability == scene.occluder_probability == scene.glare_probability == 0
    assert scene.shadow_probability == CROP_PROFILE.shadow_probability
    assert scene.noise_sigma == CROP_PROFILE.noise_sigma


def test_occluder_cover_stays_within_max_covered_fraction(card):
    profile = DegradeProfile(occluder_probability=1.0, max_covered_fraction=0.2, noise_sigma=(0, 0),
                             lighting_gain=(1, 1), lighting_slope=0, white_balance=0,
                             low_resolution_probability=0, blur_probability=0,
                             motion_blur_probability=0, jpeg_probability=0)
    for seed in range(10):
        applied = []
        out = Corruptor(seed).random_degrade(card, profile, applied)
        if "occlusion_black" in applied:
            assert (out.max(axis=2) == 0).mean() <= 0.2 + 1e-3


def test_sleeve_rim_only_outside_card(card):
    canvas = np.zeros((600, 460, 3), np.uint8)
    quad = np.array([[50, 50], [410, 50], [410, 553], [50, 553]], np.float32)
    out = Corruptor(0).sleeve_rim(canvas, quad, opacity=1.0)
    assert out[45:48, 100:300].any()            # rim just outside the top edge
    assert not out[:20].any()                   # nothing far from the card
