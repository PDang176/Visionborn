from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse
import json
import sqlite3
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import config
from src.utils.config import ROOT_DIR

JSON_PATH = config.path("database", "raw_catalog_json")
DB_PATH = config.path("database", "sqlite_path")
IMAGES_DIR = config.path("database", "reference_images_dir")
# The image host rejects urllib's default User-Agent with 403
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"


# ── 1. allCards.json -> SQLite ───────────────────────────────────────────────
def build_db():
    with open(JSON_PATH, "r", encoding="utf-8") as file:
        payload = json.load(file)
        # Target the 'cards' list inside your main object wrapper
        cards_list = payload.get("cards", [])

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    try:
        # --- SCRIPT SCHEMA DESIGN ---
        # Rebuild from scratch so re-running always mirrors allCards.json
        cursor.execute("DROP TABLE IF EXISTS cards")
        cursor.execute("""
            CREATE TABLE cards (
                full_identifier TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                simple_name TEXT,
                version TEXT,
                type TEXT,
                set_code TEXT,
                number INTEGER,
                rarity TEXT,
                inkwell BOOLEAN,
                strength INTEGER,
                willpower INTEGER,
                lore INTEGER,
                subtypes TEXT,  -- JSON array of strings
                abilities TEXT, -- JSON array of strings (fullTextSections)
                flavor_text TEXT,
                image_url TEXT, -- thumbnail image URL
                image TEXT      -- local thumbnail path, filled by download_images()
            )
        """)

        cursor.execute("CREATE INDEX idx_cards_simple_name ON cards(simple_name)")

        # --- DATA PARSING & PREPARATION ---
        cards_data = []

        for card in cards_list:
            cards_data.append((
                card.get("fullIdentifier"),
                card.get("name"),
                card.get("simpleName"),
                card.get("version"),
                card.get("type"),
                card.get("setCode"),
                card.get("number"),
                card.get("rarity"),
                1 if card.get("inkwell") else 0,
                card.get("strength"),
                card.get("willpower"),
                card.get("lore"),
                json.dumps(card.get("subtypes", []), ensure_ascii=False),
                # One line per ability: drop the line breaks from the printed card layout
                json.dumps([s.replace("\n", " ") for s in card.get("fullTextSections") or []],
                           ensure_ascii=False),
                (card.get("flavorText") or "").replace("\n", " ") or None,
                (card.get("images") or {}).get("thumbnail"),
            ))

        # --- SQL BATCH EXECUTION ---
        # OR IGNORE keeps the first card when two share a fullIdentifier
        # (e.g. regional name variants like Moana/Vaiana)
        cursor.executemany("""
            INSERT OR IGNORE INTO cards
            (full_identifier, name, simple_name, version, type, set_code, number, rarity, inkwell,
             strength, willpower, lore, subtypes, abilities, flavor_text, image_url)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, cards_data)

        conn.commit()

        inserted = cursor.execute("SELECT COUNT(*) FROM cards").fetchone()[0]
        skipped = len(cards_data) - inserted
        print(f"Success! Stored {inserted} Lorcana cards ({skipped} duplicate identifiers skipped).")

    except sqlite3.Error as e:
        print(f"An engine failure occurred during database migration: {e}")
        conn.rollback()
    finally:
        conn.close()


# ── 2. Download thumbnails -> data/images/ ───────────────────────────────────
def local_path(url):
    # https://host/images/en/set1/1_<hash>.jpg -> data/images/set1/1_<hash>.jpg
    parts = urlparse(url).path.split("/")
    return IMAGES_DIR / parts[-2] / parts[-1]


def download(url):
    path = local_path(url)
    if path.exists() and path.stat().st_size > 0:
        return url, path, "cached"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temp name first so an interrupted run never leaves a partial image
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(path)
        return url, path, "downloaded"
    except Exception as e:
        return url, None, f"failed: {e}"


def download_images():
    conn = sqlite3.connect(DB_PATH)
    try:
        rows = conn.execute(
            "SELECT full_identifier, image_url FROM cards WHERE image_url IS NOT NULL"
        ).fetchall()
        urls = sorted({url for _, url in rows})

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = {url: (path, status) for url, path, status in pool.map(download, urls)}

        # Store paths relative to the project root (data/images/set1/...) so the db stays portable
        conn.executemany(
            "UPDATE cards SET image = ? WHERE full_identifier = ?",
            [(results[url][0].relative_to(ROOT_DIR).as_posix(), fid) for fid, url in rows if results[url][0]],
        )
        conn.commit()

        failed = [(u, s) for u, (p, s) in results.items() if p is None]
        new = sum(1 for p, s in results.values() if s == "downloaded")
        print(f"Images: {new} downloaded, {len(results) - new - len(failed)} already present, {len(failed)} failed.")
        for u, s in failed[:10]:
            print(f"  {u}: {s}")
    finally:
        conn.close()


def main():
    build_db()
    download_images()


if __name__ == "__main__":
    main()
