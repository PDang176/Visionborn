"""Verify the benchmark plumbing: StageTimer, the metrics and the harness's row logging.

Uses stand-in detectors / identifiers and a fake catalog, so it needs no data, models or GPU.

    uv run pytest tests/test_evaluation.py
"""
from __future__ import annotations

import src  # noqa: F401  (keep above every other project / third-party import)

# isort: split

import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from src.detection.base import BaseDetector, DetectedCard  # noqa: E402
from src.evaluation import harness as H  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    NO_CORRUPTION,
    bootstrap_ci,
    card_height_px,
    confidence_stats,
    corruption_summary,
    crop_rotation,
    detection_summary,
    identification_summary,
    match_detections,
    name_rank,
    polygon_iou,
    rank_of,
    size_orientation_summary,
    topk_accuracy,
)
from src.identification.base import BaseIdentifier, IdentificationResult  # noqa: E402
from src.utils.db import CardRecord  # noqa: E402
from src.utils.timer import StageTimer, latency_stats  # noqa: E402


def square(x: float, y: float = 0, s: float = 10) -> np.ndarray:
    return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], np.float32)


# ---- timer ----------------------------------------------------------------------

def test_stage_timer_records_each_sample():
    timer = StageTimer()
    for _ in range(3):
        with timer.stage("work") as t:
            time.sleep(0.002)
    assert len(timer.samples["work"]) == 3
    assert t.ms == timer.last("work") >= 1.5
    assert timer.summary()["work"]["count"] == 3


def test_disabled_timer_records_nothing():
    timer = StageTimer(enabled=False)
    with timer.stage("work"):
        pass
    assert timer.samples == {}


def test_timer_drops_cpu_devices_and_syncs_gpus(monkeypatch):
    synced = []
    monkeypatch.setattr("src.utils.timer.sync_device", synced.append)
    timer = StageTimer(devices=["cpu", None, "cuda", "cuda"])
    assert timer.devices == ["cuda"]
    with timer.stage("x"):
        pass
    assert synced == ["cuda", "cuda"]  # once before, once after


def test_latency_stats():
    stats = latency_stats([10.0, 20.0, 30.0, float("nan")])
    assert stats["count"] == 3 and stats["median_ms"] == 20.0 and stats["fps"] == 50.0
    assert latency_stats([])["count"] == 0


# ---- metrics --------------------------------------------------------------------

def test_ranks():
    assert rank_of([5, 7, 9], 7) == 1
    assert rank_of([5, 7], 3) == -1 and rank_of([5], None) == -1
    assert name_rank(["a", "b", "b"], "b") == 1 and name_rank(["a"], None) == -1


def test_topk_and_confidence():
    ranks = pd.Series([0, 1, 4, -1])
    assert topk_accuracy(ranks, 1) == 0.25 and topk_accuracy(ranks, 5) == 0.75
    stats = confidence_stats(pd.Series([True, True, False, False]),
                             pd.Series([True, False, True, False]))
    assert stats == {"coverage": 0.5, "conf_precision": 0.5, "conf_recall": 0.5}


def test_corruption_summary_separates_co_occurring_corruptions():
    # Only occlusion hurts (90% -> 50% Top-1), but blur mostly appears alongside it, so blur's
    # raw difference looks bad (-20 points) while its adjusted effect is ~0.
    cells = [("occlusion+blur", 150, 75), ("occlusion", 50, 25), ("blur", 50, 45), ("", 150, 135)]
    rows = []
    for corruptions, n, n_right in cells:
        rows += [{"identifier": "x", "true_id": 1, "rank": 0 if i < n_right else -1,
                  "name_rank": 0, "corruptions": corruptions} for i in range(n)]
    rows.append({"identifier": "x", "true_id": None, "rank": -1, "name_rank": -1,
                 "corruptions": "occlusion"})  # a negative: left out like everywhere else
    table = corruption_summary(pd.DataFrame(rows)).set_index("corruption")

    assert table.loc[NO_CORRUPTION, "n_with"] == 150
    assert table.loc[NO_CORRUPTION, "top1_with"] == pytest.approx(0.9)
    blur, occ = table.loc["blur"], table.loc["occlusion"]
    assert (blur["n_with"], blur["n_without"]) == (200, 200)
    assert blur["top1_with"] == pytest.approx(0.6) and blur["top1_without"] == pytest.approx(0.8)
    assert blur["raw_diff"] == pytest.approx(-0.2)
    assert blur["adjusted_effect"] == pytest.approx(0.0, abs=1e-3)
    assert blur["odds_ratio"] == pytest.approx(1.0, abs=1e-2)
    assert occ["adjusted_effect"] == pytest.approx(-0.4, abs=1e-3)
    assert occ["odds_ratio"] < 1


def test_polygon_matching():
    assert polygon_iou(square(0), square(0)) == pytest.approx(1.0)
    assert polygon_iou(square(0), square(5)) == pytest.approx(50 / 150)
    pairs = match_detections([square(1), square(0), square(50)], [square(0)], 0.5)
    assert pairs == [(1, 0, pytest.approx(1.0))]  # best match only; each label used once


def test_card_height_and_crop_rotation():
    printed = np.array([[0, 0], [72, 0], [72, 100], [0, 100]], np.float32)  # TL, TR, BR, BL
    assert card_height_px(printed) == pytest.approx(100)
    assert card_height_px(np.roll(printed, 1, axis=0)) == pytest.approx(100)  # sideways order
    assert crop_rotation(printed, printed) == 0
    assert crop_rotation(np.roll(printed, -2, axis=0), printed) == 2  # crop TL = printed BR
    assert crop_rotation(np.roll(printed, -1, axis=0), printed) == 1


def test_size_orientation_summary_bands_and_turns():
    cards = pd.DataFrame({
        "true_id": [1, 1, 1, 1, 1, None],
        "matched": [True, True, True, False, True, True],
        "rank": [0, -1, 0, -1, 0, -1],
        "card_height_px": [100, 140, 200, 210, 320, None],
        "orientation": [0, 2, 0, None, 2, None],
    })
    out = size_orientation_summary(cards, [150, 190, 300])
    assert out["cards_lt150"] == 2 and out["e2e_top1_lt150"] == pytest.approx(0.5)
    assert out["cards_150_190"] == 0 and np.isnan(out["e2e_top1_150_190"])
    assert out["cards_190_300"] == 2 and out["found_190_300"] == 1  # one card was never found
    assert out["e2e_top1_190_300"] == pytest.approx(0.5) and out["found_top1_190_300"] == 1.0
    assert out["cards_ge300"] == 1 and out["e2e_top1_ge300"] == 1.0
    assert out["found_upright"] == 2 and out["found_turned"] == 2  # the false detection is left out
    assert out["upright_share"] == pytest.approx(0.5)
    assert out["found_top1_upright"] == 1.0 and out["found_top1_turned"] == pytest.approx(0.5)
    assert size_orientation_summary(cards.drop(columns=["card_height_px", "orientation"]), [150]) == {}


# ---- harness --------------------------------------------------------------------

class FakeDB:
    """Cards 1-3; 2 and 3 are printings of the same name."""

    def __init__(self):
        self.records = {1: CardRecord(1, "alpha", "data/images/s/1_a.jpg"),
                        2: CardRecord(2, "beta", "data/images/s/2_b.jpg"),
                        3: CardRecord(3, "beta", "data/images/s/3_c.jpg")}

    def get_by_id(self, card_id):
        return self.records.get(int(card_id))

    def all_records(self):
        return list(self.records.values())


class ColorIdentifier(BaseIdentifier):
    """Reads the card id from the crop's blue channel; confident unless it is 3."""

    def identify(self, rectified_crop, top_k=5):
        cid = int(rectified_crop[0, 0, 0])
        if cid == 99:
            raise RuntimeError("bad crop")
        return IdentificationResult([cid, 1], [0.9, 0.1], {"confident": cid != 3})


class FixedDetector(BaseDetector):
    """Returns the given quads, each crop colored with the id in `ids`."""

    def __init__(self, quads, ids):
        self.quads, self.ids = quads, ids

    def detect_and_rectify(self, frame):
        return [DetectedCard(np.full((4, 4, 3), cid, np.uint8), q, 0.9)
                for q, cid in zip(self.quads, self.ids)]


@pytest.fixture
def harness(monkeypatch):
    monkeypatch.setattr(H, "get_hardware_info", lambda device=None: {"fake": True})
    return H.Harness(FakeDB(), warmup=2)


def test_run_identifier_rows(harness):
    samples = [H.CropSample(str(cid), true, image=np.full((4, 4, 3), cid, np.uint8))
               for cid, true in [(1, 1), (3, 2), (99, 1), (2, None)]]
    result = harness.run_identifier("color", ColorIdentifier(), samples)
    df = result.cards_df()
    assert list(df["rank"]) == [0, -1, -1, -1]
    assert list(df["name_rank"]) == [0, 0, -1, -1]  # 3 is a reprint of 2's name
    assert df["error"].iloc[2].startswith("RuntimeError")
    assert result.meta["samples"] == 4 and result.meta["devices"] == ["cpu"]
    summary = identification_summary(df)
    assert summary.loc[0, "n"] == 3 and summary.loc[0, "n_negatives"] == 1
    assert summary.loc[0, "top1"] == pytest.approx(1 / 3)
    assert summary.loc[0, "name_top1"] == pytest.approx(2 / 3)


def test_run_pipeline_rows(harness, tmp_path):
    frame = tmp_path / "scene.png"
    import cv2
    cv2.imwrite(str(frame), np.zeros((100, 100, 3), np.uint8))
    scene = H.Scene("s0", frame, [H.SceneCard(square(0, s=20), 1), H.SceneCard(square(50, s=20), 2)])
    # Finds card 1 (and calls it 1), a false card far away, misses card 2
    detector = FixedDetector([square(0, s=20), square(0, 70, 20)], [1, 3])
    result = harness.run_pipeline("fixed", detector, "color", ColorIdentifier(), [scene])
    cards, frames = result.cards_df(), result.frames_df()
    assert len(cards) == 3
    labelled = cards[cards["true_id"].notna()].sort_values("gt_index")
    assert list(labelled["rank"]) == [0, -1] and list(labelled["matched"]) == [True, False]
    assert cards["true_id"].isna().sum() == 1
    assert frames.loc[0, "n_gt"] == 2 and frames.loc[0, "n_det"] == 2 and frames.loc[0, "n_matched"] == 1
    assert list(labelled["card_height_px"]) == [pytest.approx(20), pytest.approx(20)]  # missed cards too
    assert labelled["orientation"].iloc[0] == 0 and pd.isna(labelled["orientation"].iloc[1])
    det = detection_summary(frames, cards)
    assert det.loc[0, "precision"] == 0.5 and det.loc[0, "recall"] == 0.5

    out = result.save(tmp_path / "logs")
    assert (out / f"{result.name}.frames.csv").is_file()
    assert json.loads((out / f"{result.name}.meta.json").read_text())["detector"] == "fixed"
    assert pd.read_csv(out / f"{result.name}.cards.csv")["true_id"].dropna().tolist() == [1, 2]


def test_sweep_keeps_labels_and_marks_level():
    card = np.random.default_rng(0).integers(0, 255, (503, 360, 3), dtype=np.uint8)
    samples = [H.CropSample("a", 1, image=card)]
    (clean,) = H.sweep(samples, "blur", 0)
    (blurred,) = H.sweep(samples, "blur", 15)
    assert np.array_equal(clean.load(), card) and not np.array_equal(blurred.load(), card)
    assert blurred.true_id == 1 and blurred.meta["corruption"] == "blur" and blurred.meta["level"] == 15


def test_load_scenes_maps_scans_to_ids(tmp_path):
    (tmp_path / "test" / "images").mkdir(parents=True)
    (tmp_path / "test" / "images" / "test_00000.jpg").write_bytes(b"")
    record = {"scene": "test_00000", "cards": [
        {"scan": "C:/elsewhere/data/images/s/2_b.jpg", "quad": square(0).tolist()},
        {"scan": "/x/unknown.jpg", "quad": square(5).tolist()}]}
    (tmp_path / "test_scenes.jsonl").write_text(json.dumps(record) + "\n")
    (scene,) = H.load_scenes(FakeDB(), "test", tmp_path)
    assert [c.true_id for c in scene.cards] == [2, None]


def test_startup_times_are_logged(harness):
    samples = [H.CropSample(str(c), c, image=np.full((4, 4, 3), c, np.uint8)) for c in (1, 2)]
    result = harness.run_identifier("color", ColorIdentifier(), samples, startup={"load_ms": 5.0})
    startup = result.meta["startup"]
    assert startup["load_ms"] == 5.0 and startup["first_call_ms"] >= 0
    # Without warm-up, the first timed call is the cold one
    cold = H.Harness(FakeDB(), warmup=0).run_identifier("color", ColorIdentifier(), samples)
    assert cold.meta["startup"]["first_call_ms"] == cold.cards[0]["identify_ms"]


def test_run_identifiers_loads_once_over_sources_and_skips(harness, monkeypatch):
    builds = []

    def fake_build(name, db, cfg=None, threads=-1):
        builds.append(name)
        return ColorIdentifier()

    monkeypatch.setattr(H, "build_identifier", fake_build)
    samples = [H.CropSample("a", 1, image=np.full((4, 4, 3), 1, np.uint8))]
    sources = {"plain": samples, "blur": samples, "done": samples}
    saved = []
    results = harness.run_identifiers(["color", "skipped"], sources, on_result=saved.append,
                                      skip=lambda name, source: name == "skipped" or source == "done")
    assert builds == ["color"] and [r.meta["source"] for r in saved] == ["plain", "blur"]
    assert results == saved
    first, second = (r.meta["startup"] for r in results)
    assert first["load_ms"] >= 0 and second == first  # the cold call is only measured once


def test_run_pipelines_logs_detector_and_identifier_startup(harness, monkeypatch, tmp_path):
    import cv2
    frame = tmp_path / "scene.png"
    cv2.imwrite(str(frame), np.zeros((100, 100, 3), np.uint8))
    scene = H.Scene("s0", frame, [H.SceneCard(square(0, s=20), 1)])
    monkeypatch.setattr(H, "build_detector", lambda name, cfg=None: FixedDetector([square(0, s=20)], [1]))
    monkeypatch.setattr(H, "build_identifier", lambda name, db, cfg=None: ColorIdentifier())
    results = harness.run_pipelines(["fixed"], [None, "color"], [scene],
                                    skip=lambda d, i: False)
    alone, paired = (r.meta["startup"] for r in results)
    assert {"detector_load_ms", "detector_first_call_ms"} <= set(alone)
    assert "identifier_load_ms" not in alone
    assert paired["identifier_load_ms"] >= 0 and paired["identifier_first_call_ms"] >= 0
    assert paired["detector_first_call_ms"] == alone["detector_first_call_ms"]


def test_startup_script_model_lists_match_harness():
    """04b keeps its own copy of the model names (importing the harness would load torch before
    it starts timing); this keeps the copy in step."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "scripts" / "04b_measure_startup.py"
    spec = importlib.util.spec_from_file_location("measure_startup", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.IDENTIFIERS == H.IDENTIFIERS
    assert script.DETECTORS == H.DETECTORS
    assert set(script.CPU_TWINS.values()) <= set(H.IDENTIFIERS)


def test_exhaustive_table_compares_on_the_same_crops():
    """The baseline only sees the first crops: the shortlist is cut down to those before comparing."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "scripts" / "04a_run_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_benchmark", path)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    def cards(identifier, ranks):
        return pd.DataFrame({"identifier": identifier, "sample": [f"{i:05d}.jpg" for i in range(len(ranks))],
                             "true_id": 1, "rank": ranks, "name_rank": [0] * len(ranks),
                             "top1_id": [1 if r == 0 else 2 for r in ranks], "confident": True,
                             "identify_ms": 10.0 if identifier == "orb" else 1000.0})

    def run(identifier, ranks):
        return {"meta": {"kind": "identifier", "identifier": identifier,
                         "source": bench.PLAIN_SOURCE}, "cards": cards(identifier, ranks)}

    # Shortlist: wrong on crop 1 (inside the baseline's 3) and crop 4 (outside them)
    runs = [run("orb", [0, -1, 0, 0, -1]), run("orb_exhaustive", [0, 0, -1])]
    row = bench.exhaustive_table(runs).iloc[0]
    assert row["n"] == 3
    assert row["shortlist_top1"] == pytest.approx(2 / 3)  # crop 4 left out
    assert row["exhaustive_top1"] == pytest.approx(2 / 3)
    assert (row["only_exhaustive_right"], row["only_shortlist_right"]) == (1, 1)
    assert row["same_top1"] == pytest.approx(1 / 3)
    assert row["speedup"] == pytest.approx(100)
    assert bench.exhaustive_table([run("orb", [0])]).empty  # no baseline: no table


def test_bootstrap_ci_covers_the_mean_and_respects_clusters():
    values = np.array([1.0] * 80 + [0.0] * 20)
    lo, hi = bootstrap_ci(lambda ix: values[ix].mean(), len(values))
    assert lo < 0.8 < hi and 0.65 < lo and hi < 0.95
    # Ten identical rows per cluster: resampling clusters must widen the bar
    clusters = np.repeat(np.arange(10), 10)
    clo, chi = bootstrap_ci(lambda ix: values[ix].mean(), len(values), clusters)
    assert chi - clo > hi - lo
    assert bootstrap_ci(lambda ix: values[ix].mean(), len(values)) == (lo, hi)  # fixed seed


def test_identification_summary_error_bars_and_shortlist():
    df = pd.DataFrame({"identifier": "x", "true_id": [1] * 10 + [None],
                       "rank": [0] * 8 + [-1, -1, -1], "name_rank": [0] * 8 + [-1, -1, -1],
                       "confident": [True] * 11,
                       "shortlist_rank": [0] * 8 + [3, -1, -1]})
    row = identification_summary(df, ("identifier",), ci=True).iloc[0]
    assert row["top1_lo"] <= row["top1"] == 0.8 <= row["top1_hi"]
    assert row["shortlist_recall"] == pytest.approx(0.9)       # 9 of 10 labelled shortlisted
    assert row["miss_not_shortlisted"] == pytest.approx(0.1)   # wrong, never shortlisted
    assert row["miss_after_shortlist"] == pytest.approx(0.1)   # wrong, but RANSAC had it
    assert row["fp_confident"] == 1.0 and row["n_negatives"] == 1
    plain = identification_summary(df.drop(columns="shortlist_rank"), ("identifier",)).iloc[0]
    assert "shortlist_recall" not in plain and "top1_lo" not in plain


def test_shortlist_rank_is_logged(harness):
    class Shortlisting(BaseIdentifier):
        def identify(self, rectified_crop, top_k=5):
            return IdentificationResult([2], [1.0], {"confident": True, "shortlist": [2, 1]})

    samples = [H.CropSample("a", 1, image=np.zeros((4, 4, 3), np.uint8)),
               H.CropSample("b", 3, image=np.zeros((4, 4, 3), np.uint8))]
    df = harness.run_identifier("s", Shortlisting(), samples).cards_df()
    assert list(df["shortlist_rank"]) == [1, -1]
    plain = harness.run_identifier("color", ColorIdentifier(), samples[:1]).cards_df()
    assert plain["shortlist_rank"].isna().all()  # identifiers without a shortlist


def test_util_modules_refuse_to_run_standalone():
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    for mod in ("src.utils.config", "src.utils.corruptions", "src.utils.db", "src.utils.device",
                "src.utils.timer", "src.evaluation.harness", "src.evaluation.metrics"):
        out = subprocess.run([sys.executable, "-m", mod], cwd=root, capture_output=True, text=True)
        assert out.returncode == 1 and "library module" in out.stderr, mod


# ==============================================================================
# Logistic fit, mean / ratio error bars, peak memory
# ==============================================================================

def test_logistic_fit_recovers_known_coefficients():
    from src.evaluation.metrics import logistic_fit
    rng = np.random.default_rng(0)
    n = 20000
    flags = rng.integers(0, 2, (n, 2)).astype(float)
    X = np.column_stack([np.ones(n), flags])
    true_beta = np.array([1.0, -2.0, 0.5])
    y = (rng.random(n) < 1 / (1 + np.exp(-X @ true_beta))).astype(float)
    np.testing.assert_allclose(logistic_fit(X, y), true_beta, atol=0.1)


def test_logistic_fit_stays_finite_under_perfect_separation():
    from src.evaluation.metrics import logistic_fit
    # A flag present only on crops that all pass: unpenalized, its coefficient runs to infinity
    X = np.column_stack([np.ones(40), np.r_[np.ones(5), np.zeros(35)]])
    y = np.r_[np.ones(5), (np.arange(35) % 2).astype(float)]
    beta = logistic_fit(X, y)
    assert np.isfinite(beta).all()
    assert beta[1] > 0  # the flag still reads as helping


def test_logistic_fit_intercept_only_is_log_odds():
    from src.evaluation.metrics import logistic_fit
    y = np.r_[np.ones(30), np.zeros(10)]
    beta = logistic_fit(np.ones((40, 1)), y)
    assert beta[0] == pytest.approx(np.log(30 / 10), abs=1e-6)


def test_mean_ci_brackets_mean_and_is_reproducible():
    from src.evaluation.metrics import mean_ci
    values = np.r_[np.ones(70), np.zeros(30)]
    lo, hi = mean_ci(values)
    assert lo <= 0.7 <= hi
    assert 0.55 < lo < 0.7 < hi < 0.85
    assert mean_ci(values) == (lo, hi)  # fixed seed


def test_mean_ci_constant_values_have_zero_width():
    from src.evaluation.metrics import mean_ci
    assert mean_ci(np.ones(25)) == (1.0, 1.0)


def test_mean_ci_clusters_widen_the_interval():
    from src.evaluation.metrics import mean_ci
    # 10 scenes of 10 cards; each scene is all right or all wrong, so the rows aren't independent
    values = np.repeat(np.r_[np.ones(6), np.zeros(4)], 10)
    scenes = np.repeat(np.arange(10), 10)
    lo_rows, hi_rows = mean_ci(values)
    lo_scenes, hi_scenes = mean_ci(values, clusters=scenes)
    assert hi_scenes - lo_scenes > hi_rows - lo_rows


def test_mean_ci_empty_is_nan():
    from src.evaluation.metrics import mean_ci
    lo, hi = mean_ci(np.array([]))
    assert np.isnan(lo) and np.isnan(hi)


def test_ratio_ci_brackets_pooled_ratio():
    from src.evaluation.metrics import ratio_ci
    num = np.array([3, 4, 2, 5, 4, 3, 5, 1])
    den = np.array([4, 5, 3, 5, 5, 4, 6, 2])
    lo, hi = ratio_ci(num, den)
    assert lo <= num.sum() / den.sum() <= hi
    assert ratio_ci(num, den) == (lo, hi)


@pytest.mark.filterwarnings("ignore:All-NaN slice encountered:RuntimeWarning")
def test_ratio_ci_zero_denominator_is_nan():
    from src.evaluation.metrics import ratio_ci
    lo, hi = ratio_ci(np.zeros(5), np.zeros(5))
    assert np.isnan(lo) and np.isnan(hi)


@pytest.mark.parametrize("device", [None, "cpu"])
def test_peak_memory_is_none_off_gpu(device):
    from src.evaluation.metrics import peak_memory_mb, reset_peak_memory
    reset_peak_memory(device)  # no-op, must not raise
    assert peak_memory_mb(device) is None


def test_peak_memory_on_cuda_when_available():
    import torch
    from src.evaluation.metrics import peak_memory_mb, reset_peak_memory
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    reset_peak_memory("cuda")
    x = torch.zeros(1024, 1024, device="cuda")  # 4 MB
    peak = peak_memory_mb("cuda")
    del x
    assert peak is not None and peak >= 4.0
