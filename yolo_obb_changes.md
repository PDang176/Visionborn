# YOLO-OBB Change: File-by-File

These uncommitted changes add a learned Stage 1 detector, YOLO26 OBB (oriented bounding
boxes), next to the classical contour detector. They also add a pipeline that trains it on
synthetic Lorcana scenes. The work falls into two parts:

- **Detector inference**: run a trained YOLO-OBB model on a frame and return rectified card
  crops, exactly as the classical detector does.
- **Detector training**: generate a labelled synthetic dataset from the reference scans, then
  fine-tune YOLO26 OBB on it.

| File | Status | Part |
|---|---|---|
| `src/detection/yolo_obb.py` | modified (was empty) | Inference |
| `src/detection/base.py` | modified | Inference |
| `src/detection/classical.py` | modified | Inference |
| `configs/paths.yaml` | modified | Inference + Training |
| `scripts/02b_generate_detector_scenes.py` | new | Training |
| `scripts/02c_train_yolo_obb.py` | new | Training |
| `tests/test_synthetic.py` | new | Training |
| `folder_structure.md` | modified | Inference + Training |

---

## Part 1: Detector inference

### `src/detection/yolo_obb.py`
This file was empty in `HEAD` and now holds `YOLOOBBDetector(BaseDetector)`, the learned
counterpart to `ClassicalDetector`.

**`__init__(paths_cfg, camera_cfg, benchmark_cfg, device)`**
- Reads the crop size from `camera.yaml` → `rectification` (`target_width` × `target_height`,
  360×503), so YOLO crops match classical crops pixel for pixel.
- Reads `conf_threshold`, `iou_threshold` and `imgsz` from `benchmark.yaml` →
  `detectors.yolo_obb`.
- Picks the device with `get_device()` from `runtime.device`. FP16 is used only when
  `runtime.use_fp16` is set **and** the device supports it (CUDA only, via `supports_fp16`).
- Loads the weights from `paths.yaml` → `models.yolo_obb_weights` with
  `YOLO(weights, task="obb")`. Missing weights raise `FileNotFoundError` with the full path.
- Keeps the model's class names (`self.class_names`) for the detection metadata.

**`detect_and_rectify(frame)`**
1. Returns `[]` for an empty or `None` frame.
2. Runs `model.predict` on the full BGR frame. Ultralytics letterboxes it to `imgsz` and maps
   the boxes back to full-resolution frame pixels.
3. Reads the oriented boxes: `xyxyxyxy` (4 corners per card), `xywhr` (centre, size, angle),
   `conf` and `cls`.
4. Goes through the detections from most to least confident. Each card is warped from the
   full-resolution frame with the shared `warp_card()`, which also turns sideways cards
   upright.
5. Returns a `DetectedCard` per card holding the crop, the corner points used, the confidence,
   and metadata: an upright `bbox` (clipped to the frame, since a card at the edge can have
   corners outside it), the raw `obb_xywhr`, `angle_deg`, `class_id` and `class_name`.

`scripts/03b_live_sandbox.py` already lists `yolo_obb` in `DETECTORS` and builds this class in
`build_detector()`, so `--detector yolo_obb` works with no sandbox changes.

### `src/detection/base.py`
The corner ordering and perspective warp moved here from `ClassicalDetector`, so both detectors
share one implementation and produce identical crops.

- **`order_corners(pts)`**: orders 4 points clockwise as [TL, TR, BR, BL]. It sorts by the angle
  around the centroid, then rotates the list to start at the smallest x + y. **This is a
  behaviour change**: the old method (smallest/largest x + y and y − x) could pick the same
  point twice for a card turned near 45°. YOLO-OBB returns cards at any angle, so that case
  now matters.
- **`warp_card(frame, corners, width, height)`**: orders the corners. If the card's long edge
  runs across the frame (an exerted card or a location), it shifts the corners by one so the
  warp also rotates the card 90° upright. It then warps to `width × height` and returns
  `(crop, source corners used)`.
- New imports: `cv2` and `Tuple`.

### `src/detection/classical.py`
- Imports `warp_card` from `base.py`.
- Removes `self._dst_points`, the `_order_points()` static method and the warp body.
- `_warp_quad()` is now a one-line wrapper: `warp_card(frame, box, target_width, target_height)`.
- The classical crops now use the new angle-based corner ordering described above.

### `configs/paths.yaml`: weights path
- `models.yolo_obb_weights`: `models/yolo_obb_best.pt` → `models/best.pt`, the Lorcana YOLO26
  OBB model that `02c` writes. The MTG/Pokémon YOLO11n-OBB weights that used to sit at that
  path have been deleted. Until `02c` has been run, `--detector yolo_obb` fails with
  "YOLO-OBB weights not found".

---

## Part 2: Detector training

The approach follows the detector recipe of
[matteot11/open-card-collector](https://github.com/matteot11/open-card-collector) (MIT). It pastes
reference scans onto backgrounds at known corners, so every label is exact and no photo needs
hand annotation. It's adapted for Lorcana and YOLO26.

### `scripts/02b_generate_detector_scenes.py` (new): synthetic dataset
Builds a YOLO-OBB train/val dataset from the 3,365 reference scans in `data/images/`.

```
python scripts/02b_generate_detector_scenes.py                                    # 8000 train / 1000 val
python scripts/02b_generate_detector_scenes.py --train-count 50 --val-count 10 --preview 10
```

**Settings (`SceneSettings`)**

| Setting | Value |
|---|---|
| Scene long side (`imgsz`) | 1024 |
| Max cards per scene | 20 |
| Max fraction of a card covered by others | 0.38 |
| Card aspect | 63/88, from `camera.yaml` |
| Corner radius | 0.042 × card width |
| Glare / sleeve / camera-tilt / empty-scene probabilities | 0.45 / 0.40 / 0.60 / 0.05 |
| Real-photo background probability | 0.5 (the rest synthetic) |

`validate()` rejects out-of-range values.

**Card templates**
- `load_card_paths()`: every image under `--images-dir`. Also used to list background photos.
- `load_card()`: decodes the scan at ⅛, ¼ or ½ size when the card will be small in the scene.
  That's several times faster than a full 2048-px decode, with no visible difference.
- `create_rounded_card_rgba()`: the Lorcana scans are plain rectangles with black corners, so
  this adds an anti-aliased rounded-corner mask (drawn at 4× size, then shrunk). Without it
  the model would learn sharp black corners that real cards don't have.
- `apply_card_lighting_and_glare()`: brightness and contrast shifts, plus an optional blurred
  glare streak like light on a sleeve or foil.

**Backgrounds**
- `canvas_size()`: each scene is square, 16:9 or 9:16, with the long side = `imgsz` and both
  sides multiples of 32. This matches webcam and phone frames.
- `usable_photos()`: checks every file in `detector_training.backgrounds_dir` (subfolders
  included) once, at startup. Files Pillow can't read, or smaller than 300 px, are skipped with
  a warning instead of crashing a worker mid-run.
- `load_photo()`: reads a photo with OpenCV, falling back to Pillow for formats OpenCV can't
  decode (e.g. AVIF files saved from web pages with a `.jpg` name). Cached per worker.
- `photo_crop()`: a random crop at the canvas shape, sometimes zoomed in and mirrored.
- `make_background()`: with photos present, `--photo-background-probability` (default 0.5)
  of scenes use a real photo as is. The rest are synthetic, drawn evenly from six styles:
  - `generate_synthetic_background()`: playmat gradient, wood grain, plain textured surface,
    or a cluttered mat with dice and counter shapes as things that aren't cards.
  - `recolor_photo()`: a real photo with its hue rotated and its saturation washed out,
    natural or oversaturated, plus a brightness change. Sometimes it also gets a channel
    swap, a colour tint or a posterized print look.
  - `photo_collage()`: 2–4 panels cut from random photos (half of them recoloured) in columns,
    rows or a 2×2 grid, like a patchwork playmat.

  Without photos, every scene uses one of the four generated styles. Each scene's
  `background` in `*_scenes.jsonl` records the source, e.g. `photo:wood.jpg`,
  `photo_recolor:wood.jpg`, `photo_collage` or `synthetic:wood_grain`.

**Placement and camera**
- `card_quad()`: a card's 4 corners [TL, TR, BR, BL] as printed, rotated about its centre.
- `covered_fractions()`: for each card, how much of its actual (rotated) shape is covered by
  cards drawn after it.
- `place_cards()`: random centre, width (smaller cards in crowded scenes) and any rotation from
  −180° to 180°. A card is rejected if it leaves the frame or if any card would end up more
  than 38% covered. Up to 4 tries per card.
- `project_quads()`: one shared tilted-camera view (perspective plus up to ±35° rotation), then
  rescaled so every card stays in frame.

**Rendering**
- `composite_card()`: warps a card onto its exact corners and blends it in. It adds a soft drop
  shadow in the card's rounded shape and, if sleeved, a coloured sleeve rim. Only the area
  around the card is processed. The label is always the card's own corners, never the shadow
  or the rim.
- `degrade_full_scene()`: makes the scene look like a real camera frame with uneven lighting, a
  white-balance shift, lower resolution, blur, motion blur, sensor noise and JPEG compression.

**Scenes and labels**
- `render_scene(index, seed, …)`: builds one scene. Its random generator is seeded from
  `(split seed, index)`, so scenes render in parallel and any one can be reproduced alone.
  5% of scenes have no cards.
- `obb_label_line()` / `scene_labels()`: produce YOLO-OBB label lines,
  `0 x1 y1 x2 y2 x3 y3 x4 y4`, with coordinates scaled to [0, 1].
- `draw_labels()`: preview images with each label in green and its top-left corner in red.

**Dataset**
- Scenes render in a process pool (one worker per core, minus one), at about 8 scenes/s on the
  M4. `_init_worker` hands each worker the card list once, so each task only sends a scene
  number.
- `build_split()` writes `train` (seed 101) and `val` (seed 202).
- `write_dataset_yaml()` writes `lorcana_obb.yaml` with class `0: card`.
- The script stops if the output folder already holds a dataset, unless `--overwrite` is
  passed. Otherwise old files from a larger earlier run would stay mixed in.

**Output** (`paths.yaml` → `detector_training.dataset_dir`)
```
data/detector/yolo_obb_dataset/
├── train/images/train_00000.jpg   train/labels/train_00000.txt
├── val/images/...                 val/labels/...
├── lorcana_obb.yaml               # Ultralytics dataset config
├── train_scenes.jsonl, val_scenes.jsonl   # per scene: scans used, corners, background, tilt
├── settings.json                  # the exact settings and seeds
└── preview/                       # first N train scenes with labels drawn
```

### `scripts/02c_train_yolo_obb.py` (new): YOLO26 OBB training
```
python scripts/02c_train_yolo_obb.py                                  # yolo26n-obb, 10 epochs, imgsz 640, batch 16
python scripts/02c_train_yolo_obb.py --base-model yolo26s-obb.pt --epochs 20
python scripts/02c_train_yolo_obb.py --no-keep-run                    # delete the run folder afterwards
python scripts/02c_train_yolo_obb.py --resume results/detector_runs/lorcana_yolo26/weights/last.pt
```

**The best weights are copied to `models/best.pt`** (`paths.yaml` →
`models.yolo_obb_weights`), the file `YOLOOBBDetector` loads. The full Ultralytics run folder
(`last.pt`, `best.pt`, plots, logs) is kept in `results/detector_runs/<name>/`; a repeated
`--name` gets a numbered suffix (`lorcana_yolo262`, ...). Training uses `results/detector_runs/`
as the working directory, so files Ultralytics drops in the current folder land there rather
than in the project root.

- `ultralytics_device()`: turns `runtime.device` (`auto` / `cuda` / `mps` / `cpu`) into a device
  via `get_device()`, then into the name Ultralytics expects (`"0"` for the first GPU).
- `resolve_base_model()`: a local checkpoint path is used as is. An official name such as
  `yolo26n-obb.pt` is looked up in `results/detector_runs/` and downloaded there by Ultralytics
  on the first run, so later runs reuse it.
- **Training settings**: `yolo26n-obb.pt` fine-tuned for 10 epochs at batch 16, 4 workers.
  `--imgsz` defaults to `benchmark.yaml` → `detectors.yolo_obb.imgsz` (640), the size the
  detector runs at, so training and inference always match.
  - Off: `mosaic`, `mixup` (every scene is already a composite of up to 20 overlapping cards)
    and `fliplr`/`flipud` (a mirrored card doesn't exist).
  - Light jitter: `degrees=15`, `scale=0.25`, `hsv_v=0.25`.
- `save_best()`: copies the run's `weights/best.pt` to `models/best.pt`, so the sandbox and
  benchmark use the new model straight away. If training produced no `best.pt`, it exits with
  an error and leaves the existing `models/best.pt` alone.
- `--keep-run` / `--no-keep-run`: the run folder is kept by default. `--no-keep-run` trains
  into a temporary folder with plots off and deletes it after copying `best.pt` (the cached
  pretrained checkpoint stays).
- `--resume`: continues an interrupted run from its `last.pt`. A `--no-keep-run` run leaves
  no `last.pt` to resume from.
- `ultralytics` is imported only after the arguments are checked, so `--help` and bad
  arguments return quickly.

### `tests/test_synthetic.py` (new)
Loads `02b` from its file with `importlib`, since the name starts with a digit. The module is
registered in `sys.modules` so its dataclass can be created. Solid-red stand-in scans make a
card easy to find by colour.

| Test | Checks |
|---|---|
| `test_rounded_card_clears_corners_only` | Corners are transparent; edges and centre are solid. |
| `test_label_line_is_normalized_obb` | Label line format and [0, 1] scaling. |
| `test_labels_match_where_cards_are_drawn` | Inside every label the image is red, so labels sit on cards, and labels stay inside the image. |
| `test_empty_scenes_have_no_labels` | Card-free scenes produce empty label files. |
| `test_scenes_are_reproducible` | Same seed and index give an identical image; a different index differs. |
| `test_placed_cards_respect_overlap_limit` | `place_cards` honours `max_covered_fraction`. |
| `test_covered_fractions` | A 30% overlap is measured as 0.3. |
| `test_canvas_sizes_keep_long_side_and_multiples_of_32` | Canvas sizes. |
| `test_settings_reject_bad_values` | `SceneSettings.validate()`. |
| `test_background_mix_follows_photo_probability` | 1.0 → only photos; 0.0 → only synthetic (photo-based styles included when photos exist); 0.5 → about half; no photos → generated styles only. |
| `test_recolor_and_collage_change_the_photo` | Recoloured photos differ from the original; collages fill the canvas. |
| `test_settings_reject_bad_photo_probability` | Out-of-range `photo_background_probability`. |
| `test_unreadable_and_tiny_backgrounds_are_skipped` | Non-images and icons are skipped with a reason. |
| `test_photos_opencv_cannot_decode_load_through_pillow` | An AVIF saved as `.jpg` still loads, via Pillow. |

### `configs/paths.yaml`: new `detector_training` section
```yaml
detector_training:
  backgrounds_dir: "data/detector/backgrounds"     # card-free table / playmat photos (optional)
  dataset_dir: "data/detector/yolo_obb_dataset"   # train/, val/, lorcana_obb.yaml
  runs_dir: "results/detector_runs"               # 02c run folders + cached pretrained checkpoint
  base_model: "yolo26n-obb.pt"                    # pretrained start point; downloaded once into runs_dir
```
There's no separate output path: `02c` writes to `models.yolo_obb_weights` (`models/best.pt`).
All of these are already gitignored (`/data/*`, `/models/*`, `/results/`).

### `folder_structure.md`
- `data/`: adds `detector/backgrounds/` and `detector/yolo_obb_dataset/`.
- `models/`: replaces the outdated `yolo_obb_best.pt` line with `best.pt`, the detector `02c`
  trains.
- `scripts/`: adds `02b_generate_detector_scenes.py` and `02c_train_yolo_obb.py`.
- `tests/`: adds `test_synthetic.py`.
- `results/`: adds `detector_runs/` (kept by `02c` unless `--no-keep-run`).

---

## Verification
- **Full test suite:** 126 passed, 1 skipped.
- **Smoke run:** 80 train / 16 val scenes. The preview images show every label on its card,
  including rotated, tilted and overlapping cards.
- **YOLO26 check:** one training epoch on that smoke set ran on MPS. The exported weights load
  in `YOLOOBBDetector` with classes `{0: 'card'}`. A real training run has not been done.

## Open items
- **No detector until trained:** `models/best.pt` only exists once `02c` has run, so
  `--detector yolo_obb` fails until then. `yolo26n-obb.pt` is only the pretrained base model
  (aerial-image classes) and can't be used as the card detector.
- **Background photos:** photos of your real table and playmats, with no cards on them, in
  `data/detector/backgrounds/` should help accuracy on a real camera the most.
- **Face-down cards:** there's no card-back scan in the catalog, so the model won't learn to
  detect face-down cards or decks.
