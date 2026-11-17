# TODO: commented out until this file is reworked for the new pipeline
#
# import sqlite3
# import sys
# import textwrap
# from pathlib import Path
#
# import cv2
# import numpy as np
#
# sys.stdout.reconfigure(encoding="utf-8")  # identifiers contain "Â·"
#
# sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
#
# from src.utils import config
# from src.utils.config import ROOT_DIR
#
# DB_PATH = config.path("database", "sqlite_path")
# SAMPLE_SIZE = 5
#
#
# TILE_W, TILE_H, LABEL_H, COLS = 260, 380, 70, 5
# tiles = []  # (lookup label, image path)
#
#
# def make_tile(label, path):
#     canvas = np.zeros((TILE_H + LABEL_H, TILE_W, 3), np.uint8)
#     # Image paths in the db are relative to the project root
#     img = cv2.imread(str(ROOT_DIR / path)) if path else None
#     if img is None:
#         cv2.putText(canvas, "image missing", (10, TILE_H // 2),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
#     else:
#         # Fit inside the tile, preserving aspect ratio (landscape cards included)
#         scale = min(TILE_W / img.shape[1], TILE_H / img.shape[0])
#         img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
#         y, x = (TILE_H - img.shape[0]) // 2, (TILE_W - img.shape[1]) // 2
#         canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
#     # OpenCV's fonts are ASCII-only, so swap the bullet separator
#     label = label.replace("•", "|")
#     for i, line in enumerate(textwrap.wrap(label, 36)[:4]):
#         cv2.putText(canvas, line, (6, TILE_H + 16 + i * 16),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
#     cv2.rectangle(canvas, (0, 0), (TILE_W - 1, TILE_H + LABEL_H - 1), (90, 90, 90), 1)
#     return canvas
#
#
# def show_montage():
#     made = [make_tile(label, path) for label, path in tiles]
#     while len(made) % COLS:
#         made.append(np.zeros_like(made[0]))
#     rows = [np.hstack(made[i:i + COLS]) for i in range(0, len(made), COLS)]
#     cv2.imshow("Lorcana lookup test", np.vstack(rows))
#     print("\nShowing images - press any key in the image window to close.")
#     cv2.waitKey(0)
#     cv2.destroyAllWindows()
#
#
# def print_card(row, label):
#     card_id, simple_name, image_path = row
#     print(f"  #{card_id} | {simple_name}")
#     print(f"    image: {image_path}")
#     tiles.append((label, image_path))
#
#
# COLUMNS = "id, simple_name, image_path"
#
# conn = sqlite3.connect(DB_PATH)
#
# # --- Test 1: lookup by id ---
# print(f"=== {SAMPLE_SIZE} random cards by id ===")
# identifiers = [r[0] for r in conn.execute(
#     "SELECT id FROM cards ORDER BY RANDOM() LIMIT ?", (SAMPLE_SIZE,))]
# for identifier in identifiers:
#     print(f"Searching id = {identifier}")
#     rows = conn.execute(
#         f"SELECT {COLUMNS} FROM cards WHERE id = ?", (identifier,)).fetchall()
#     if not rows:
#         print("  NOT FOUND")
#     for row in rows:
#         print_card(row, f"ID: {identifier}")
#
# # --- Test 2: lookup by simple_name (the fallback identifier) ---
# print(f"\n=== {SAMPLE_SIZE} random cards by simple_name ===")
# simple_names = [r[0] for r in conn.execute(
#     "SELECT simple_name FROM cards ORDER BY RANDOM() LIMIT ?", (SAMPLE_SIZE,))]
# for simple_name in simple_names:
#     print(f"Searching simple_name = {simple_name!r}")
#     rows = conn.execute(
#         f"SELECT {COLUMNS} FROM cards WHERE simple_name = ?", (simple_name,)).fetchall()
#     if not rows:
#         print("  NOT FOUND")
#     if len(rows) > 1:
#         print(f"  ({len(rows)} cards share this simple name)")
#     for row in rows:
#         print_card(row, f"NAME: {simple_name}")
#
# conn.close()
# show_montage()
