import random
import sqlite3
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

DB_PATH = ROOT_DIR / "data" / "lorcana_cards.db"
IMAGES_DIR = ROOT_DIR / "images"
SAMPLE_SIZE = 10

TILE_W, CROP_H, LABEL_H, COLS = 360, 110, 250, 5
LINE_H, WRAP = 15, 46

# OpenCV's fonts are ASCII-only, so spell out the card symbols
SYMBOLS = {"⬡": "{ink}", "¤": "{str}", "⟳": "{exert}", "◊": "{lore}", "⛉": "{will}",
           "◉": "{inkwell}", "•": "-", "—": "-", "–": "-", "“": '"', "”": '"',
           "‘": "'", "’": "'", "·": "-", "ā": "a"}


def ascii_text(text):
    for symbol, word in SYMBOLS.items():
        text = text.replace(symbol, word)
    return text.encode("ascii", "replace").decode()


def location_images():
    # Image paths (relative to ROOT_DIR) of every location card, which are scanned sideways
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("SELECT image FROM cards WHERE type = 'Location' AND image IS NOT NULL")
        return {Path(image).as_posix() for image, in rows}


def read_card(images, ocr, cards, img, kind, is_location):
    if is_location:
        # Stand-in for fix_warp: turn the sideways scan upright so the name is legible
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if kind == "NAME":
        region = images.crop_name(img, is_location)
        raw, query = ocr.extract_name(region)
        card, dist, confident, closest = cards.classify(query)
    else:
        region = images.crop_id(img, is_location)
        raw = query = ocr.extract_id(region)
        card, dist, confident, closest = cards.classify_id(raw)
    return {"region": region, "raw": raw, "query": query, "card": card, "dist": dist,
            "confident": confident, "closest": closest, "rotated": is_location}


def result_lines(kind, path, read):
    """Lines of (text, BGR color) drawn under the crop."""
    white, gray, yellow, green, orange = (255,) * 3, (190,) * 3, (0, 255, 255), (80, 220, 80), (0, 160, 255)
    card, closest = read["card"], read["closest"]
    rotated = " (rotated)" if read["rotated"] else ""
    lines = [(f"{kind}: {path.parent.name}/{path.name[:20]}{rotated}", yellow)]
    lines += [(l, white) for l in textwrap.wrap(ascii_text(f"OCR: {read['raw'] or '<no text found>'}"), WRAP)[:2]]
    if read["dist"] == 0:
        lines.append((ascii_text(f"MATCH: {CardProcessor.title(card)}"), green))
        lines.append((ascii_text(f"  {card['id']}"), green))
        abilities = [a.replace("\n", " ") for a in card["abilities"]] or ["(no ability text in database)"]
        for ability in abilities:
            lines += [(l, gray) for l in textwrap.wrap(ascii_text(ability), WRAP)]
    elif card is None:
        lines.append(("NO MATCH - OCR found nothing to search", orange))
    else:
        lines.append((ascii_text(f"NO MATCH for '{read['query']}' - closest:"), orange))
        for i, (match, dist) in enumerate(closest, 1):
            label = match["id"] if kind == "ID" else CardProcessor.title(match)
            lines += [(l, gray) for l in textwrap.wrap(ascii_text(f"{i}. {label} (dist {dist})"), WRAP)[:1]]
    max_lines = LABEL_H // LINE_H
    if len(lines) > max_lines:
        lines = lines[:max_lines - 1] + [("...", gray)]
    return lines


def make_tile(region, lines):
    canvas = np.zeros((CROP_H + LABEL_H, TILE_W, 3), np.uint8)
    scale = min(TILE_W / region.shape[1], CROP_H / region.shape[0])
    small = cv2.resize(region, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    y, x = (CROP_H - small.shape[0]) // 2, (TILE_W - small.shape[1]) // 2
    canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    for i, (text, color) in enumerate(lines):
        cv2.putText(canvas, text, (6, CROP_H + 14 + i * LINE_H),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (TILE_W - 1, CROP_H + LABEL_H - 1), (90, 90, 90), 1)
    return canvas


def main():
    paths = sorted(IMAGES_DIR.rglob("*.jpg"))
    if len(paths) < SAMPLE_SIZE:
        sys.exit(f"Need at least {SAMPLE_SIZE} images in {IMAGES_DIR}/, found {len(paths)}")
    sample = random.sample(paths, SAMPLE_SIZE)

    locations = location_images()
    images, ocr, cards = ImageProcessor(), RapidOCRProcessor(), CardProcessor()
    tiles = []
    half = SAMPLE_SIZE // 2
    for i, path in enumerate(sample):
        kind = "NAME" if i < half else "ID"
        img = cv2.imread(str(path))
        if img is None:
            print(f"[{kind}] {path}: could not read image")
            continue
        is_location = path.relative_to(ROOT_DIR).as_posix() in locations
        read = read_card(images, ocr, cards, img, kind, is_location)
        card, query = read["card"], read["query"]

        print(f"[{kind}] {path.relative_to(ROOT_DIR).as_posix()}{' (rotated)' if read['rotated'] else ''}")
        print(f"    OCR {read['raw']!r}")
        if read["dist"] == 0:
            print(f"    MATCH {query!r} -> {CardProcessor.title(card)}  [{card['id']}]")
            for ability in card["abilities"]:
                print(f"      {ability.replace(chr(10), ' ')}")
        elif card is None:
            print("    NO MATCH - OCR found nothing to search")
        else:
            print(f"    NO MATCH for {query!r}, closest:")
            for match, dist in read["closest"]:
                print(f"      {CardProcessor.title(match)}  [{match['id']}]  (distance {dist})")
        tiles.append(make_tile(read["region"], result_lines(kind, path, read)))

    while len(tiles) % COLS:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + COLS]) for i in range(0, len(tiles), COLS)]
    cv2.imshow("Lorcana OCR test", np.vstack(rows))
    print("\nShowing crops - press any key in the image window to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
