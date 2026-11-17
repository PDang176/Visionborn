# TODO: commented out until this file is reworked for the new pipeline
#
# import argparse
# import math
# import os
# import sys
# import threading
# import time
# from concurrent.futures import ProcessPoolExecutor
# from pathlib import Path
#
# import cv2
# import numpy as np
#
# sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
#
# from src.detection.classical import ClassicalDetector
# from src.identification.ocr import OCRIdentifier
# from src.utils import config
#
# DEVICES = config.load("camera")["devices"]
# MAX_CAMERAS = 10  # camera indexes to probe
# # DirectShow opens (and fails on missing) cameras much faster than the default backend on Windows
# CAMERA_BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
# OCR_INTERVAL = 1.0  # seconds between OCR passes; OCR is far slower than edge detection
# # CPU cores the OCR process may use, leaving the rest for the video loop
# OCR_THREADS = max(1, (os.cpu_count() or 2) // 2)
# DETECT_W = 960  # width edge detection searches at; finds the same cards ~3x faster than 1080p
# MATCH_RADIUS = 150  # px (full resolution) a card can move between OCR passes and keep its label
# DISPLAY_W = 960  # width of the card detection video
# GRID_PANEL_W = 480  # width of each panel in the edge detection steps window
# GRID_SCALE = 0.5
# # Crop panel beside the detection window: one row per card
# ROW_H, CARD_W, NAME_W = 110, 80, 300
#
#
#
# # ── OCR worker process ───────────────────────────────────────────────────────
# # OCR runs in its own process: on a thread it would hold Python's GIL and stall the video loop.
# _worker = {}
#
#
# def _init_worker():
#     _worker["ocr"] = OCRIdentifier(threads=OCR_THREADS)
#
#
# def _label_cards(card_imgs):
#     return [_label(card_img) for card_img in card_imgs]
#
#
# def _label(card_img):
#     ocr = _worker["ocr"]
#     # The camera can't tell a location from an exerted card yet, so read every card as upright
#     _, query = ocr.extract_name(ocr.crop_name(card_img))
#     card, dist, confident, _ = ocr.classify(query)
#     if card is None or not confident:
#         return "Unknown"
#     # An exact match is certain; a fuzzy one is flagged
#     return OCRIdentifier.title(card) + ("" if dist == 0 else " ?")
# # ─────────────────────────────────────────────────────────────────────────────
#
#
# class CardLabeler:
#     """Hands detected cards to the OCR process and keeps the labels from its last finished pass."""
#
#     def __init__(self):
#         self.pool = ProcessPoolExecutor(max_workers=1, initializer=_init_worker)
#         self.labels = []  # [(x, y, label)] from the last finished pass
#         self.pending = None  # (future, positions) of the pass in progress
#         self.last_run = 0.0
#
#     def update(self, detected):
#         """Collect a finished pass and start the next one; never blocks."""
#         if self.pending and self.pending[0].done():
#             future, positions = self.pending
#             self.labels = [(x, y, label) for (x, y), label in zip(positions, future.result())]
#             self.pending = None
#         if self.pending or not detected or time.time() - self.last_run < OCR_INTERVAL:
#             return
#         self.last_run = time.time()
#         future = self.pool.submit(_label_cards, [card.rectified_crop for card in detected])
#         self.pending = (future, [card.metadata["bbox"][:2] for card in detected])
#
#     def close(self):
#         self.pool.shutdown(wait=False, cancel_futures=True)
#
#     def label_at(self, x, y):
#         # Cards move between OCR passes, so reuse the label read nearest to this detection
#         nearby = [(math.hypot(x - lx, y - ly), label) for lx, ly, label in self.labels]
#         nearby = [n for n in nearby if n[0] < MATCH_RADIUS]
#         return min(nearby)[1] if nearby else None
#
#
# def make_grid(images, scale=GRID_SCALE, cols=None, titles=True):
#     if len(images) == 0:
#         return None
#
#     resized = []
#     for i, img in enumerate(images):
#         if len(img.shape) == 2:
#             img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
#
#         h, w = img.shape[:2]
#         img = cv2.resize(img, (int(w * scale), int(h * scale)))
#         if titles:
#             title = ClassicalDetector.STEP_NAMES[i]
#             cv2.putText(img, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
#             cv2.putText(img, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
#         resized.append(img)
#
#     n = len(resized)
#     if cols is None:
#         cols = int(math.ceil(math.sqrt(n)))
#     rows = int(math.ceil(n / cols))
#
#     # Pad every image to the largest size so the grid lines up
#     max_h = max(img.shape[0] for img in resized)
#     max_w = max(img.shape[1] for img in resized)
#     padded = [cv2.copyMakeBorder(img, 0, max_h - img.shape[0], 0, max_w - img.shape[1],
#                                  cv2.BORDER_CONSTANT, value=(0, 0, 0)) for img in resized]
#
#     blank = np.zeros((max_h, max_w, 3), dtype=np.uint8)
#     grid_rows = []
#     for r in range(rows):
#         row_imgs = [padded[r * cols + c] if r * cols + c < n else blank for c in range(cols)]
#         grid_rows.append(np.hstack(row_imgs))
#
#     return np.vstack(grid_rows)
#
#
# def fit(img, width, height):
#     # Scale img to fit inside width x height, centered on black
#     canvas = np.zeros((height, width, 3), np.uint8)
#     scale = min(width / img.shape[1], height / img.shape[0])
#     small = cv2.resize(img, (max(1, int(img.shape[1] * scale)), max(1, int(img.shape[0] * scale))))
#     y, x = (height - small.shape[0]) // 2, (width - small.shape[1]) // 2
#     canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
#     return canvas
#
#
# def crop_panel(labeler, detected, height):
#     """One row per detected card: the warped card, then the name crop sent to OCR."""
#     rows = []
#     for i, card in enumerate(detected, 1):
#         card_img, (x, y) = card.rectified_crop, card.metadata["bbox"][:2]
#         row = np.hstack([fit(card_img, CARD_W, ROW_H),
#                          fit(OCRIdentifier.crop_name(card_img), NAME_W, ROW_H)])
#         label = f"#{i} {labeler.label_at(x, y) or 'Reading...'}"
#         cv2.putText(row, label, (CARD_W + 6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
#         cv2.line(row, (0, ROW_H - 1), (row.shape[1], ROW_H - 1), (90, 90, 90), 1)
#         rows.append(row)
#     panel_w = CARD_W + NAME_W
#     if not rows:
#         rows = [np.zeros((ROW_H, panel_w, 3), np.uint8)]
#         cv2.putText(rows[0], "No cards detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
#                     (0, 160, 255), 1, cv2.LINE_AA)
#     panel = np.vstack(rows)
#     if panel.shape[0] < height:
#         panel = cv2.copyMakeBorder(panel, 0, height - panel.shape[0], 0, 0, cv2.BORDER_CONSTANT)
#     return panel
#
#
# def side_by_side(frame, panel):
#     h = max(frame.shape[0], panel.shape[0])
#     pad = lambda img: cv2.copyMakeBorder(img, 0, h - img.shape[0], 0, 0, cv2.BORDER_CONSTANT)
#     return np.hstack([pad(frame), pad(panel)])
#
#
# def draw_label(img, label, x, y):
#     y = max(y - 8, 20)
#     cv2.putText(img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
#     cv2.putText(img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
#
#
# class FrameGrabber:
#     """Reads the camera on its own thread and keeps only the newest frame.
#
#     Reading in the main loop makes every frame wait on the camera, and frames the loop is too
#     slow for queue up in the driver, so the video falls further and further behind."""
#
#     def __init__(self, cap):
#         self.cap = cap
#         self.frame = None
#         self.count = 0  # frames read so far, so the main loop can skip ones it already handled
#         self.new_frame = threading.Event()  # lets the main loop sleep instead of spinning
#         self.running = True
#         self.thread = threading.Thread(target=self.__run, daemon=True)
#         self.thread.start()
#
#     def __run(self):
#         while self.running:
#             ret, frame = self.cap.read()
#             if not ret:
#                 self.running = False
#                 self.new_frame.set()
#                 break
#             self.frame = frame
#             self.count += 1
#             self.new_frame.set()
#
#     def stop(self):
#         self.running = False
#         self.thread.join(timeout=1)
#         self.cap.release()
#
#
# def find_cameras():
#     """Return [(index, frame)] for every camera that opens and delivers a frame."""
#     cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)  # missing indexes log errors
#     cameras = []
#     for index in range(MAX_CAMERAS):
#         cap = cv2.VideoCapture(index, CAMERA_BACKEND)
#         if cap.isOpened():
#             ret, frame = cap.read()
#             if ret:
#                 cameras.append((index, frame))
#         cap.release()
#     cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_WARNING)
#     return cameras
#
#
# def choose_camera():
#     print("Looking for cameras...")
#     cameras = find_cameras()
#     if not cameras:
#         sys.exit("Error: No cameras found.")
#
#     # Cameras often share a resolution, so show a snapshot from each one under its number
#     snapshots = []
#     for number, (index, frame) in enumerate(cameras, 1):
#         print(f"  {number}. Camera {index} ({frame.shape[1]}x{frame.shape[0]})")
#         snapshot = cv2.resize(frame, (480, int(480 * frame.shape[0] / frame.shape[1])))
#         draw_label(snapshot, str(number), 12, 48)
#         snapshots.append(snapshot)
#     cv2.imshow("Cameras", make_grid(snapshots, scale=1.0, cols=len(snapshots), titles=False))
#     cv2.waitKey(500)  # give the window time to draw before input() blocks
#
#     while True:
#         choice = input(f"Which camera do you want to use? (1-{len(cameras)}): ").strip()
#         if choice.isdigit() and 1 <= int(choice) <= len(cameras):
#             cv2.destroyWindow("Cameras")
#             return cameras[int(choice) - 1][0]
#         print(f"Please enter a number from 1 to {len(cameras)}.")
#
#
# def parse_args():
#     parser = argparse.ArgumentParser(description="Live card detection & OCR from a camera.")
#     parser.add_argument("--device", choices=list(DEVICES), default=next(iter(DEVICES)),
#                         help="capture profile from configs/camera.yaml (default: %(default)s)")
#     parser.add_argument("--choose", action="store_true",
#                         help="pick the camera from a list instead of the profile's device_index")
#     return parser.parse_args()
#
#
# def main():
#     args = parse_args()
#     device = DEVICES[args.device]
#     camera_index = choose_camera() if args.choose else device["device_index"]
#     detector = ClassicalDetector(detect_width=DETECT_W)
#     labeler = CardLabeler()  # starts loading the OCR models in the background
#
#     cap = cv2.VideoCapture(camera_index, CAMERA_BACKEND)
#     if not cap.isOpened():
#         sys.exit(f"Error: Could not open camera {camera_index}. Use --choose to pick one from a list.")
#     # Uncompressed 1080p is often limited to ~5 fps over USB; MJPG usually allows 30
#     cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
#     # Cameras default to 640x480, where a card's id text is only a few px tall; ask for more.
#     # The camera may pick the nearest resolution/fps it has, so the actual values are printed below.
#     width, height = device["resolution"]
#     cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
#     cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
#     cap.set(cv2.CAP_PROP_FPS, device["target_fps"])
#     if "autofocus" in device:
#         cap.set(cv2.CAP_PROP_AUTOFOCUS, 1 if device["autofocus"] else 0)
#     print(f"Device profile: {args.device} (camera {camera_index})")
#     print(f"Camera resolution: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
#           f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ {cap.get(cv2.CAP_PROP_FPS):.0f} fps")
#     grabber = FrameGrabber(cap)
#
#     print("Press q in the video window to quit.")
#     handled = 0
#     while grabber.running or grabber.count > handled:
#         if grabber.count == handled:  # no new frame yet: sleep until one arrives
#             grabber.new_frame.wait(timeout=0.05)
#             grabber.new_frame.clear()
#             if cv2.waitKey(1) & 0xFF == ord("q"):  # keeps the windows responsive meanwhile
#                 break
#             continue
#         handled, frame = grabber.count, grabber.frame
#
#         # Search a smaller copy for speed; cards are still cut from the full frame for OCR
#         steps, detected = detector.edge_detection(frame)
#         labeler.update(detected)
#
#         display = steps[7]
#         scale = display.shape[1] / frame.shape[1]  # detected x, y are full-resolution
#         if display.shape[1] != DISPLAY_W:
#             display = cv2.resize(display, None, fx=DISPLAY_W / display.shape[1],
#                                  fy=DISPLAY_W / display.shape[1], interpolation=cv2.INTER_AREA)
#             scale = DISPLAY_W / frame.shape[1]
#         for card in detected:
#             x, y = card.metadata["bbox"][:2]
#             label = labeler.label_at(x, y)
#             draw_label(display, label or "Reading...", int(x * scale), int(y * scale))
#
#         panel = crop_panel(labeler, detected, display.shape[0])
#         cv2.imshow("Visionborn - card detection", side_by_side(display, panel))
#         cv2.imshow("Visionborn - edge detection steps",
#                    make_grid(steps, scale=GRID_PANEL_W / steps[0].shape[1]))
#
#         if cv2.waitKey(1) & 0xFF == ord("q"):
#             break
#
#     if not grabber.running:
#         print("Error: Could not read frame from webcam.")
#     grabber.stop()
#     labeler.close()
#     cv2.destroyAllWindows()
#
#
# if __name__ == "__main__":
#     main()
