# Benchmark run prompt

Run the Visionborn benchmark in order. Don't stop to ask unless something fails.

1. Run `uv run python scripts/04a_run_benchmark.py` in the background and wait for it to finish (about 4 h).
2. Then run `uv run python scripts/04b_measure_startup.py` (about 15 min). Don't run it at the same time as 04a.
3. Then run `uv run python scripts/05_generate_plots.py`.
4. Write a brief summary of the key results to `markdown/SUMMARY.md`: identifiers.csv, pipelines.csv, exhaustive.csv, startup_cold_summary.csv, the run names and folders, and anything that failed. Keep tool calls and chat output short; the details go in `SUMMARY.md`.
5. Update the docs with the new results and the current code:
   - `markdown/BREAKDOWN.md`: replace the 2026-12-08 run's numbers with the new run's, fill in §7.7 (cold startup and RAM) from 04b, and add the new findings (exhaustive vs shortlist, shortlist recall, Top-5, error bars). Edit only the sections that change.
   - `markdown/FOLDER_STRUCTURE.md`: make it match the files in the repo. List only the committed Markdown files (not the git-ignored `FULL_PROJECT.md` or `PLAN.md`).
   - `markdown/FULL_PROJECT.md` (git-ignored): regenerate it with a script from the git-tracked files (`git ls-files`), in the same format as now: a folder tree in a code block, then one `### \`path\`` section per file with a language-tagged code block. Skip binary files, Markdown (`.md`) files, `uv.lock` and `data/allCards.json`. Don't read the files into the conversation; the script writes the file directly.
6. Draw a new project diagram, `PROJECT_DIAGRAM_2.png` in the repo root, in the style of the existing `PROJECT_DIAGRAM.png`. Do not overwrite or change `PROJECT_DIAGRAM.png`. Open it once at the start and match its look (colours, spacing, fonts, arrow style); it's out of date, so take the boxes and arrows from the lists below, not from the image.
   - Use matplotlib (Graphviz isn't installed; don't install anything). Put the drawing script in the session scratchpad, not the repo.
   - Style, as in the original: pale lavender background; rounded, softly shaded groups, each with a small uppercase spaced-out label in its top-left corner; inside them, white rounded boxes with a bold module name on the first line and its file name in monospace underneath; thin purple elbow (right-angle) arrows with short monospace labels; a round "Webcam Player" node at the top.
   - Groups and boxes, from the current code (check `markdown/FOLDER_STRUCTURE.md`):
     - Data preparation (pink): `01_ingest_catalog.py`, `02a_build_indices.py`, `02b_generate_detector_scenes.py`, `02c_train_yolo_obb.py`, `03c_generate_corrupted_cards.py`, and `03a_capture_video.py` as a dashed, grayed "planned" box (the file is empty for now).
     - Stage 1 detection (blue): `classical.py`, `yolo_obb.py`, `occlusion.py`, the detector contract `base.py`.
     - Stage 2 identification (peach): `phash.py`, `ocr.py`, `foundation.py`, `features.py`, the identifier contract `base.py`.
     - Evaluation benchmark (green): `03b_live_sandbox.py`, `04a_run_benchmark.py`, `04b_measure_startup.py`, `05_generate_plots.py`, `harness.py`, `metrics.py`.
     - Shared runtime (lavender): `timer.py`, `corruptions.py`, `db.py`, `device.py`, `config.py`.
   - Arrows, labelled with what happens: the player plays with the webcam into 03b; 03b and 04a use the harness; the harness runs the detectors and identifiers; 04a scores with metrics; 05 draws charts from 04a's and 04b's tables; 04b measures each model's cold start; detectors and identifiers implement their contract; 01 creates the catalog, 02a builds indices, 02b generates scenes, 02c trains YOLO-OBB on them, 03c degrades crops, 03a (planned, dashed arrow) records real evaluation clips; modules use the catalog, device selection and config.
   - Keep it readable: place the groups so arrows cross as little as possible, and leave space for labels. Render it at about 300 dpi, look at it once, fix overlapping text or arrows, and stop after at most two rounds of fixes.
