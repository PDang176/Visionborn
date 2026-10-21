import sys
import textwrap
from pathlib import Path

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from processors.card_processor import CardProcessor
from processors.image_processor import ImageProcessor
from processors.rapidocr_processor import RapidOCRProcessor
from ocr_test import ascii_text

IMAGES_DIR = Path(__file__).resolve().parent / "images"

CARD_H, LABEL_H, TILE_W, COLS = 300, 120, 240, 5
LINE_H, WRAP = 15, 32


def read_card(images, ocr, cards, card_img, is_location=False):
    raw_name, query = ocr.extract_name(images.crop_name(card_img, is_location))
    name_match = cards.classify(query)
    raw_id = ocr.extract_id(images.crop_id(card_img, is_location))
    id_match = cards.classify_id(raw_id)
    return {"raw_name": raw_name, "name": name_match, "raw_id": raw_id, "id": id_match}


def describe(match):
    card, dist, confident, _ = match
    if card is None:
        return "no text found"
    return f"{CardProcessor.title(card)} (dist {dist}{'' if confident else ', unsure'})"


def result_lines(index, read):
    white, gray, yellow = (255,) * 3, (190,) * 3, (0, 255, 255)
    lines = [(f"#{index}", yellow)]
    for label, raw, match in (("NAME", read["raw_name"], read["name"]), ("ID", read["raw_id"], read["id"])):
        lines += [(l, white) for l in textwrap.wrap(ascii_text(f"{label}: {describe(match)}"), WRAP)[:2]]
        lines += [(l, gray) for l in textwrap.wrap(ascii_text(f"  OCR: {raw or '-'}"), WRAP)[:1]]
    return lines


def make_tile(card_img, lines):
    canvas = np.zeros((CARD_H + LABEL_H, TILE_W, 3), np.uint8)
    scale = min(TILE_W / card_img.shape[1], CARD_H / card_img.shape[0])
    small = cv2.resize(card_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    y, x = (CARD_H - small.shape[0]) // 2, (TILE_W - small.shape[1]) // 2
    canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    for i, (text, color) in enumerate(lines):
        cv2.putText(canvas, text, (6, CARD_H + 14 + i * LINE_H),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (TILE_W - 1, CARD_H + LABEL_H - 1), (90, 90, 90), 1)
    return canvas


def overview(img_contours, positions, width):
    # The photo with each detected card outlined and numbered to match its tile
    for i, (x, y) in enumerate(positions, 1):
        cv2.putText(img_contours, f"#{i}", (x + 4, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 255), 2, cv2.LINE_AA)
    scale = width / img_contours.shape[1]
    return cv2.resize(img_contours, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def main():
    paths = sorted(p for p in IMAGES_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not paths:
        sys.exit(f"No images in {IMAGES_DIR}/")

    images, ocr, cards = ImageProcessor(), RapidOCRProcessor(), CardProcessor()
    for path in paths:
        img = cv2.imread(str(path))
        if img is None:
            print(f"{path.name}: could not read image")
            continue
        steps, detected = images.edge_detection(img)
        print(f"\n{path.name}: {len(detected)} card(s) detected")

        tiles = []
        for i, (card_img, x, y) in enumerate(detected, 1):
            read = read_card(images, ocr, cards, card_img)
            print(f"  #{i} at ({x}, {y})")
            print(f"    NAME {describe(read['name'])}  OCR {read['raw_name']!r}")
            print(f"    ID   {describe(read['id'])}  OCR {read['raw_id']!r}")
            tiles.append(make_tile(card_img, result_lines(i, read)))

        width = TILE_W * COLS
        rows = [overview(steps[6], [(x, y) for _, x, y in detected], width)]
        if tiles:
            while len(tiles) % COLS:
                tiles.append(np.zeros_like(tiles[0]))
            rows += [np.hstack(tiles[i:i + COLS]) for i in range(0, len(tiles), COLS)]
        cv2.imshow(f"Lorcana image test - {path.name}", np.vstack(rows))

    print("\nShowing detections - press any key in an image window to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
