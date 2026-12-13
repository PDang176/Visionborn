# Visionborn: what's left

Status as of 2026-12-08. `pytest`: 193 passed, 1 failed, 1 skipped.

## Done this round

- `src/utils/timer.py`, `src/evaluation/metrics.py`, `src/evaluation/harness.py`, with `tests/test_evaluation.py`. See `breakdown.md` §7.5 for how to use them.
- `build_detector` / `build_identifier` moved into the harness. `03b_live_sandbox.py` imports them from there.
- `breakdown.md` and `folder_structure.md` now match the repo. The old `02_build_indices.py` name is fixed everywhere, including error messages.

## Files that aren't done

| File | Purpose |
| --- | --- |
| `scripts/03a_capture_video.py` | Records USB webcam and iPhone 16 clips with ground-truth JSON |

`data/eval_captures/` is still empty (real captures are optional).

## Known issue

`test_yolo_detector.py::test_recall` fails. Recall on the 1,500 test scenes is 0.930 against a 0.95 bar. Precision is 0.9994 and mean IoU is 0.938, and there were no false detections on empty scenes. Most misses are heavily covered cards. Options: retrain with more epochs or patience, try `yolo26s-obb`, lower `conf_threshold`, or decide 0.93 is acceptable and lower the bar.

## Next steps, in order

1. ~~**`scripts/04_run_benchmark.py`**~~ Done (2026-12-08). See `breakdown.md` §7.5.
2. ~~**First full run**~~ Done (2026-12-08, run `20261208_160447`, 100 runs): `python scripts/04_run_benchmark.py --run-name full_1` (add `--resume` if interrupted). Covers every live identifier on all 2,000 corrupted crops plus each sweep level, and `classical` / `yolo_obb` × `{None, phash, orb, dinov3}` on the test scenes.
3. ~~**`scripts/05_generate_plots.py`**~~ Done (2026-12-08): 7 charts in `results/figures/<run>/`. See `breakdown.md` §7.5.
4. **Identifier tests**: written (2026-12-08), 35 tests. `test_phash.py` passes (8/8). `test_features.py` and `test_foundation.py` haven't been run yet: they wait for the full benchmark run to finish so they don't skew its timings. Then update the pass count in `breakdown.md` §2.7.
5. **Final plots**: once the test run is done, run `uv run python scripts/05_generate_plots.py` to redraw the charts for the newest run.

## Optional (out of scope for now)

- **YOLO recall**: see the known issue above.
- **`scripts/03a_capture_video.py`** and real captures, plus a `load_captures` source in the harness next to `load_scenes`.
- **Thresholds**: tune each identifier's confidence threshold from the `conf_precision` / `fp_confident` columns.
- **Mac (MPS)**: run the tests and timings there.

Dropped: batching DINOv3/RADIO over every card in a frame.
