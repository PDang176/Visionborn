from pathlib import Path
import json

import sqlite3
import subprocess
import sys

DATA_DIR = Path(__file__).resolve().parent
ROOT_DIR = DATA_DIR.parent

# 1. Load the JSON data
json_path = ROOT_DIR / "json" / "allCards.json"

with open(json_path, "r", encoding="utf-8") as file:
    payload = json.load(file)
    # Target the 'cards' list inside your main object wrapper
    cards_list = payload.get("cards", [])

# 2. Connect to SQLite
conn = sqlite3.connect(DATA_DIR / "lorcana_cards.db")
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
            image TEXT      -- local thumbnail path, filled by download_images.py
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

# 3. Download the thumbnails and record their local paths
subprocess.run([sys.executable, str(DATA_DIR / "download_images.py")], check=True)
