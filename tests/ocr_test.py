import json
import random
import re
import sqlite3
import sys
import textwrap
from pathlib import Path

import cv2
import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from rapidocr import RapidOCR

sys.stdout.reconfigure(encoding="utf-8")

DB_PATH = "lorcana_cards.db"
IMAGES_DIR = Path("images")
SAMPLE_SIZE = 10
TOP_N = 5  # closest matches to show when there is no exact match

# Crop regions as fractions of the card (x0, y0, x1, y1), tuned on the 367x512 card scans.
# Name + version sit in the banner just below the art (left-aligned on characters,
# centered on actions/items, so the box spans the full width); the collector id
# ("10/204 • EN • 1") is printed in the bottom-left corner.
NAME_BOX = (0.02, 0.535, 0.98, 0.635)
ID_BOX = (0.0, 0.945, 0.30, 1.0)
# Location cards are printed sideways; rotated 90 degrees clockwise they read normally,
# with the name centered between the two stat shields and the id bottom-left again.
LOCATION_NAME_BOX = (0.13, 0.50, 0.87, 0.635)
LOCATION_ID_BOX = (0.0, 0.89, 0.27, 0.985)
UPSCALE = 3  # small text OCRs much better when enlarged

TILE_W, CROP_H, LABEL_H, COLS = 360, 110, 250, 5
LINE_H, WRAP = 15, 46

# OpenCV's fonts are ASCII-only, so spell out the card symbols
SYMBOLS = {"⬡": "{ink}", "¤": "{str}", "⟳": "{exert}", "◊": "{lore}", "⛉": "{will}",
           "◉": "{inkwell}", "•": "-", "—": "-", "–": "-", "“": '"', "”": '"',
           "‘": "'", "’": "'", "·": "-", "ā": "a"}

# Promo totals aren't numeric and variants carry a letter, e.g. "1/DIS • EN • 4", "4a/204 • EN • 3"
ID_RE = re.compile(r"(\d+[A-Z]?)\s*/\s*([A-Z0-9]+)")


def ascii_text(text):
    for symbol, word in SYMBOLS.items():
        text = text.replace(symbol, word)
    return text.encode("ascii", "replace").decode()


def normalize_name(text):
    # "Mr. Smee" / "MR SMEE" -> "mr smee"
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def id_key(text):
    # "130/204 • EN • 1" or OCR's "130/204·EN 1.1" -> "130/204 1". OCR often reads the
    # "•" before the set as "1" or ".", so the set is the last number after "num/total".
    text = text.upper()
    match = ID_RE.search(text)
    if not match:
        return " ".join(re.findall(r"[0-9/]+", text))
    sets = re.findall(r"Q?\d+", text[match.end():].replace("EN", " "))
    return f"{match[1]}/{match[2]} {sets[-1] if sets else ''}".strip()


def load_cards(conn):
    by_name, by_id = {}, {}
    for full_id, name, version, simple_name, abilities in conn.execute(
            "SELECT full_identifier, name, version, simple_name, abilities FROM cards"):
        card = {"id": full_id, "name": name, "version": version,
                "abilities": json.loads(abilities or "[]")}
        # Reprints and enchanted versions share a name, so a name maps to several cards
        by_name.setdefault(normalize_name(simple_name or name), []).append(card)
        by_id[id_key(full_id)] = card
    return by_name, by_id


def title(card):
    return f"{card['name']} - {card['version']}" if card["version"] else card["name"]


def lookup(kind, detections, by_name, by_id):
    """Return (query, exact card or None, [(card, distance)] closest matches)."""
    texts = [t for t, _ in detections]
    if kind == "NAME":
        # Drop the cost/strength/willpower digits that share the name banner
        query = normalize_name(" ".join(t for t in texts if not t.strip().isdigit()))
        index = {key: cards[0] for key, cards in by_name.items()}
    else:
        query = id_key(" ".join(texts))
        index = by_id
    if not query:
        return query, None, []
    if query in index:
        return query, index[query], []
    closest = process.extract(query, list(index), scorer=Levenshtein.distance, limit=TOP_N)
    return query, None, [(index[key], dist) for key, dist, _ in closest]


def crop(img, box):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    region = img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    return cv2.resize(region, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)


def run_ocr(engine, region):
    result = engine(region)
    if result.txts is None:
        return []
    return list(zip(result.txts, result.scores))


def read_card(engine, img, kind, by_name, by_id):
    """OCR the card upright, then rotated in case it is a location; keep the better read."""
    attempts = [(img, NAME_BOX if kind == "NAME" else ID_BOX, False),
                (cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
                 LOCATION_NAME_BOX if kind == "NAME" else LOCATION_ID_BOX, True)]
    best = None
    for card_img, box, rotated in attempts:
        region = crop(card_img, box)
        detections = run_ocr(engine, region)
        query, exact, closest = lookup(kind, detections, by_name, by_id)
        read = {"region": region, "detections": detections, "query": query,
                "exact": exact, "closest": closest, "rotated": rotated}
        if exact:
            return read
        # Without an exact hit, prefer whichever orientation got closest to a real card
        dist = closest[0][1] if closest else float("inf")
        if best is None or dist < best["dist"]:
            best = {**read, "dist": dist}
    return best


def result_lines(kind, path, read):
    """Lines of (text, BGR color) drawn under the crop."""
    white, gray, yellow, green, orange = (255,) * 3, (190,) * 3, (0, 255, 255), (80, 220, 80), (0, 160, 255)
    detections, query, exact, closest = read["detections"], read["query"], read["exact"], read["closest"]
    ocr = " | ".join(f"{t} ({s:.2f})" for t, s in detections) or "<no text found>"
    rotated = " (rotated)" if read["rotated"] else ""
    lines = [(f"{kind}: {path.parent.name}/{path.name[:20]}{rotated}", yellow)]
    lines += [(l, white) for l in textwrap.wrap(ascii_text(f"OCR: {ocr}"), WRAP)[:2]]
    if exact:
        lines.append((ascii_text(f"MATCH: {title(exact)}"), green))
        lines.append((ascii_text(f"  {exact['id']}"), green))
        abilities = [a.replace("\n", " ") for a in exact["abilities"]] or ["(no ability text in database)"]
        for ability in abilities:
            lines += [(l, gray) for l in textwrap.wrap(ascii_text(ability), WRAP)]
    elif not query:
        lines.append(("NO MATCH - OCR found nothing to search", orange))
    else:
        lines.append((ascii_text(f"NO MATCH for '{query}' - closest:"), orange))
        for i, (card, dist) in enumerate(closest, 1):
            label = card["id"] if kind == "ID" else title(card)
            lines += [(l, gray) for l in textwrap.wrap(ascii_text(f"{i}. {label} (dist {dist})"), WRAP)[:1]]
    max_lines = LABEL_H // LINE_H
    if len(lines) > max_lines:
        lines = lines[:max_lines - 1] + [("...", gray)]
    return lines


def make_tile(region, lines):
    canvas = np.zeros((CROP_H + LABEL_H, TILE_W, 3), np.uint8)
    scale = min(TILE_W / region.shape[1], CROP_H / region.shape[0])
    small = cv2.resize(region, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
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

    conn = sqlite3.connect(DB_PATH)
    by_name, by_id = load_cards(conn)
    conn.close()

    engine = RapidOCR()
    tiles = []
    half = SAMPLE_SIZE // 2
    for i, path in enumerate(sample):
        kind = "NAME" if i < half else "ID"
        img = cv2.imread(str(path))
        if img is None:
            print(f"[{kind}] {path}: could not read image")
            continue
        read = read_card(engine, img, kind, by_name, by_id)
        query, exact, closest = read["query"], read["exact"], read["closest"]

        print(f"[{kind}] {path.as_posix()}{' (rotated)' if read['rotated'] else ''}")
        for text, score in read["detections"]:
            print(f"    OCR {text!r}  (score {score:.2f})")
        if exact:
            print(f"    MATCH {query!r} -> {title(exact)}  [{exact['id']}]")
            for ability in exact["abilities"]:
                print(f"      {ability.replace(chr(10), ' ')}")
        elif not query:
            print("    NO MATCH - OCR found nothing to search")
        else:
            print(f"    NO MATCH for {query!r}, closest:")
            for card, dist in closest:
                print(f"      {title(card)}  [{card['id']}]  (distance {dist})")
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
