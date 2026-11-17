"""Build data/lorcana_cards.db from allCards.json and download each card's reference image.

The cards table holds only what identification needs:
    id          LorcanaJSON's unique card id
    simple_name lowercase name + version ("ariel on human legs"), what OCR'd names are matched against
    image_path  the card's reference image, relative to the project root, in a folder per set
                (data/images/set1/1_<hash>.jpg, mirroring the image URL)
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import ROOT_DIR, get_config

CONFIG = get_config()

JSON_PATH = CONFIG.path("database", "raw_catalog_json")
DB_PATH = CONFIG.path("database", "sqlite_path")
IMAGES_DIR = CONFIG.path("database", "reference_images_dir")

IMAGE_SIZE = "full"  # key in each card's "images": "full" (~250 KB) or "thumbnail" (~30 KB)
DOWNLOAD_WORKERS = 8


def extract_card_fields(raw_card: Dict[str, Any]) -> Optional[Tuple[int, str, str]]:
    """Return (id, simple_name, image_url), or None if any is missing."""
    card_id = raw_card.get("id")
    simple_name = (raw_card.get("simpleName") or "").strip()
    image_url = ((raw_card.get("images") or {}).get(IMAGE_SIZE) or "").strip()
    if card_id is None or not simple_name or not image_url:
        return None
    return int(card_id), simple_name, image_url


def init_schema(conn: sqlite3.Connection) -> None:
    """Create a fresh `cards` table, so re-running always mirrors allCards.json."""
    conn.execute("DROP TABLE IF EXISTS cards")
    conn.execute(
        """
        CREATE TABLE cards (
            id INTEGER PRIMARY KEY,
            simple_name TEXT NOT NULL,
            image_path TEXT NOT NULL
        )
        """
    )
    # Reprints and enchanted versions share a simple_name, so it is indexed but not unique
    conn.execute("CREATE INDEX idx_cards_simple_name ON cards(simple_name)")


def image_dest(image_url: str) -> Path:
    """https://host/images/en/set1/1_<hash>.jpg -> data/images/set1/1_<hash>.jpg"""
    parts = urlparse(image_url).path.split("/")
    return IMAGES_DIR / parts[-2] / parts[-1]


def download_image(session: requests.Session, url: str, dest_path: Path) -> bool:
    """Download a reference card image unless it is already on disk."""
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return True
    try:
        resp = session.get(url, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as exc:
        tqdm.write(f"[WARN] Failed to download {url}: {exc}")
        return False
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temp name first so an interrupted run never leaves a partial image behind
    tmp_path = dest_path.with_suffix(".part")
    tmp_path.write_bytes(resp.content)
    tmp_path.replace(dest_path)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Initialize the card database and download reference card images."
    )
    parser.add_argument("--skip-download", action="store_true",
                        help="Populate SQLite rows without downloading image files.")
    parser.add_argument("--limit", type=int, default=0,
                        help="Optional cap on number of cards to ingest (0 = ingest all).")
    args = parser.parse_args()

    if not JSON_PATH.exists():
        raise FileNotFoundError(f"Catalog JSON not found at '{JSON_PATH}'. Place allCards.json there first.")

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    with JSON_PATH.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    raw_cards: List[Dict[str, Any]] = payload["cards"] if isinstance(payload, dict) else payload
    if args.limit > 0:
        raw_cards = raw_cards[: args.limit]

    parsed = [fields for fields in map(extract_card_fields, raw_cards) if fields is not None]
    print(f"{len(parsed)} of {len(raw_cards)} cards have an id, simple name and image.")

    if args.skip_download:
        downloaded = [True] * len(parsed)
    else:
        session = requests.Session()
        with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
            jobs = pool.map(lambda c: download_image(session, c[2], image_dest(c[2])), parsed)
            downloaded = list(tqdm(jobs, total=len(parsed), desc="Downloading images"))

    # Store paths relative to the project root so the database stays portable
    rows_to_insert = [
        (card_id, simple_name, image_dest(image_url).relative_to(ROOT_DIR).as_posix())
        for (card_id, simple_name, image_url), ok in zip(parsed, downloaded) if ok
    ]

    with sqlite3.connect(DB_PATH) as conn:
        init_schema(conn)
        conn.executemany("INSERT INTO cards (id, simple_name, image_path) VALUES (?, ?, ?)",
                         rows_to_insert)
    conn.close()

    failed = len(parsed) - len(rows_to_insert)
    print(f"Initialized '{DB_PATH.relative_to(ROOT_DIR).as_posix()}' with {len(rows_to_insert)} cards"
          f"{f' ({failed} skipped: image download failed)' if failed else ''}.")


if __name__ == "__main__":
    main()
