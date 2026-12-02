"""Verify scripts/02b_generate_detector_scenes.py: exact OBB labels, card-free scenes, overlap
limits and reproducible scenes."""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

# The script's name starts with a digit, so load it from its file rather than `import`
_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "02b_generate_detector_scenes.py"
_spec = importlib.util.spec_from_file_location("generate_detector_scenes", _SCRIPT)
gen = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = gen  # dataclasses look their module up while it executes
_spec.loader.exec_module(gen)

SMALL = gen.SceneSettings(imgsz=480, max_cards=6)


@pytest.fixture(scope="module")
def card_paths(tmp_path_factory) -> list[Path]:
    """Solid-red stand-in scans: a card is easy to find by its colour in the scene."""
    folder = tmp_path_factory.mktemp("scans")
    paths = []
    for i in range(8):
        path = folder / f"{i}.jpg"
        cv2.imwrite(str(path), np.full((280, 200, 3), (0, 0, 255), np.uint8))
        paths.append(path)
    return paths


def test_rounded_card_clears_corners_only():
    rgba = gen.create_rounded_card_rgba(np.full((200, 140, 3), 255, np.uint8), 0.07)
    alpha = rgba[:, :, 3]
    assert rgba.shape == (200, 140, 4)
    assert alpha[0, 0] == 0 and alpha[-1, -1] == 0 and alpha[0, -1] == 0 and alpha[-1, 0] == 0
    assert alpha[100, 70] == 255 and alpha[0, 70] == 255 and alpha[100, 0] == 255


def test_label_line_is_normalized_obb():
    quad = np.array([[10, 20], [110, 20], [110, 160], [10, 160]], np.float32)
    fields = gen.obb_label_line(quad, 200, 400).split()
    assert fields[0] == "0" and len(fields) == 9
    np.testing.assert_allclose([float(v) for v in fields[1:]],
                               [0.05, 0.05, 0.55, 0.05, 0.55, 0.4, 0.05, 0.4], atol=1e-6)


def test_labels_match_where_cards_are_drawn(card_paths):
    """Inside every label the scene is red (the card); labels stay inside the image."""
    settings = replace(SMALL, empty_scene_probability=0.0, max_covered_fraction=0.0,
                       sleeve_probability=0.0, glare_probability=0.0)
    for index in range(10):
        image, record = gen.render_scene(index, 7, card_paths, [], settings)
        h, w = image.shape[:2]
        assert (record["width"], record["height"]) == (w, h)
        assert record["cards"], "a scene with cards was expected"
        for card in record["cards"]:
            quad = np.array(card["quad"], np.float32)
            assert (quad >= -1).all() and (quad[:, 0] <= w + 1).all() and (quad[:, 1] <= h + 1).all()
            # Shrink toward the centre to stay clear of the anti-aliased rounded edge
            inner = (quad - quad.mean(axis=0)) * 0.6 + quad.mean(axis=0)
            mask = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(mask, np.round(inner).astype(np.int32), 1)
            b, g, r = cv2.mean(image, mask)[:3]
            assert r > g + 60 and r > b + 60, f"scene {index}: label is not on a card"
        assert len(gen.scene_labels(record).splitlines()) == len(record["cards"])


def test_empty_scenes_have_no_labels(card_paths):
    settings = replace(SMALL, empty_scene_probability=1.0)
    _, record = gen.render_scene(0, 1, card_paths, [], settings)
    assert record["cards"] == [] and gen.scene_labels(record) == ""


def test_scenes_are_reproducible(card_paths):
    a, rec_a = gen.render_scene(3, 11, card_paths, [], SMALL)
    b, rec_b = gen.render_scene(3, 11, card_paths, [], SMALL)
    c, _ = gen.render_scene(4, 11, card_paths, [], SMALL)
    assert np.array_equal(a, b) and rec_a == rec_b
    assert a.shape != c.shape or not np.array_equal(a, c)


def test_placed_cards_respect_overlap_limit():
    import random
    settings = replace(SMALL, max_covered_fraction=0.2)
    quads = gen.place_cards(480, 480, 12, settings, random.Random(5))
    assert quads and max(gen.covered_fractions(quads)) <= 0.2


@pytest.mark.parametrize("layout", ["scatter", *gen.OVERLAP_LAYOUTS])
def test_every_layout_keeps_cards_in_frame_and_under_overlap_limit(layout):
    import random
    settings = replace(SMALL, max_covered_fraction=0.55)
    for seed in range(5):
        quads = gen.place_cards(480, 640, 12, settings, random.Random(seed), layout)
        assert quads and max(gen.covered_fractions(quads)) <= 0.55
        for quad in quads:
            assert (quad >= 0).all() and (quad[:, 0] <= 480).all() and (quad[:, 1] <= 640).all()


def test_overlap_layouts_overlap_more_than_scatter():
    import random
    settings = replace(SMALL, max_covered_fraction=0.55)

    def mean_cover(layout: str) -> float:
        covers = [f for seed in range(20)
                  for f in gen.covered_fractions(gen.place_cards(640, 640, 10, settings,
                                                                 random.Random(seed), layout))]
        return float(np.mean(covers))

    assert mean_cover("cluster") > mean_cover("scatter")


def test_occluders_respect_overlap_limit():
    import random
    settings = replace(SMALL, max_covered_fraction=0.4, occluder_probability=1.0)
    found = 0
    for seed in range(10):
        rng = random.Random(seed)
        quads = gen.place_cards(640, 640, 8, settings, rng, "cluster")
        occluders = gen.place_occluders(quads, settings, rng)
        found += len(occluders)
        shapes = [*quads, *(o["poly"] for o in occluders)]
        assert max(gen.covered_fractions(shapes)[:len(quads)]) <= 0.4
    assert found, "occluder_probability=1 should place some occluders"


def test_scene_record_lists_layout_and_occluders(card_paths):
    settings = replace(SMALL, empty_scene_probability=0.0, occluder_probability=1.0,
                       overlap_layout_probability=1.0)
    image, record = gen.render_scene(2, 9, card_paths, [], settings)
    assert record["layout"] in gen.OVERLAP_LAYOUTS
    assert all(o["kind"] in gen.OCCLUDER_KINDS for o in record["occluders"])
    assert gen.draw_labels(image, record).shape == image.shape


def test_dataset_yaml_lists_all_three_splits(tmp_path):
    text = gen.write_dataset_yaml(tmp_path).read_text(encoding="utf-8")
    for split in ("train", "val", "test"):
        assert f"{split}: {split}/images" in text


def test_covered_fractions():
    square = lambda x, y: np.array([[x, y], [x + 100, y], [x + 100, y + 100], [x, y + 100]], np.float32)
    first, second = gen.covered_fractions([square(0, 0), square(70, 0)])
    assert first == pytest.approx(0.3) and second == 0.0


def test_canvas_sizes_keep_long_side_and_multiples_of_32():
    import random
    rng = random.Random(0)
    for _ in range(20):
        w, h = gen.canvas_size(1024, rng)
        assert max(w, h) == 1024 and w % 32 == 0 and h % 32 == 0


def test_settings_reject_bad_values():
    with pytest.raises(ValueError):
        gen.SceneSettings(max_cards=0).validate()
    with pytest.raises(ValueError):
        gen.SceneSettings(sleeve_probability=1.5).validate()


@pytest.fixture(scope="module")
def photos(tmp_path_factory) -> list[Path]:
    """Two small stand-in background photos with a recognisable colour gradient."""
    folder = tmp_path_factory.mktemp("backgrounds")
    paths = []
    for i, color in enumerate(((40, 160, 40), (160, 40, 160))):
        img = np.zeros((300, 400, 3), np.uint8)
        img[:] = color
        img[:, :, 0] = np.linspace(0, 255, 400, dtype=np.uint8)[None, :]
        path = folder / f"bg_{i}.png"
        cv2.imwrite(str(path), img)
        paths.append(path)
    return paths


def test_background_mix_follows_photo_probability(photos):
    import random
    def sources(probability, use_photos=True):
        out = []
        for i in range(200):
            rng = random.Random(i)
            image, source = gen.make_background(photos if use_photos else [], 96, 64, probability, rng)
            assert image.shape == (64, 96, 3) and image.dtype == np.uint8
            out.append(source.split(":")[0])
        return out

    assert set(sources(1.0)) == {"photo"}
    all_synthetic = sources(0.0)
    assert "photo" not in all_synthetic
    # Photo-based synthetic styles join the generated ones when photos exist
    assert {"photo_recolor", "photo_collage", "synthetic"} <= set(all_synthetic)
    half = sources(0.5)
    assert 70 <= half.count("photo") <= 130
    # Without photos, every background is generated
    assert set(sources(0.5, use_photos=False)) == {"synthetic"}


def test_recolor_and_collage_change_the_photo(photos):
    import random
    rng = random.Random(3)
    crop = gen.photo_crop(gen.load_photo(photos[0]), 120, 80, rng)
    recolored = gen.recolor_photo(crop, rng)
    assert recolored.shape == crop.shape and not np.array_equal(recolored, crop)
    collage = gen.photo_collage(photos, 120, 80, rng)
    assert collage.shape == (80, 120, 3)


def test_settings_reject_bad_photo_probability():
    with pytest.raises(ValueError):
        gen.SceneSettings(photo_background_probability=-0.1).validate()


def test_unreadable_and_tiny_backgrounds_are_skipped(tmp_path, photos):
    broken = tmp_path / "page_script.jpg"
    broken.write_text("not an image")
    icon = tmp_path / "icon.jpg"
    cv2.imwrite(str(icon), np.zeros((110, 110, 3), np.uint8))
    usable, skipped = gen.usable_photos([photos[0], broken, icon])
    assert usable == [photos[0]]
    assert {p.name: reason.split()[0] for p, reason in skipped} == {"page_script.jpg": "unreadable",
                                                                    "icon.jpg": "too"}


def test_photos_opencv_cannot_decode_load_through_pillow(tmp_path):
    from PIL import Image
    path = tmp_path / "saved_from_web.jpg"  # really an AVIF under a .jpg name, as web pages save them
    Image.new("RGB", (400, 300), (255, 0, 0)).save(path, format="AVIF")
    assert cv2.imread(str(path)) is None, "OpenCV must fail here for the test to mean anything"
    gen.load_photo.cache_clear()
    image = gen.load_photo(path)
    assert image.shape == (300, 400, 3)
    b, g, r = image[150, 200]
    assert r > 200 and g < 50 and b < 50  # red, in BGR order (AVIF is lossy)
