import json
import re
import sqlite3
from pathlib import Path

from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "lorcana_cards.db"
LEV_THRESHOLD = 5  # max edit distance for a fuzzy match to count as confident
TOP_N = 5  # closest matches to return when there is no exact match

# Promo totals aren't numeric and variants carry a letter, e.g. "1/DIS • EN • 4", "4a/204 • EN • 3"
ID_RE = re.compile(r"(\d+[A-Z]?)\s*/\s*([A-Z0-9]+)")


class CardProcessor:
    def __init__(self, db_path=DB_PATH):
        self.by_name, self.by_id = self.__load_cards(db_path)
        # Reprints and enchanted versions share a name, so search against the first printing
        self.name_index = {key: cards[0] for key, cards in self.by_name.items()}

    def __load_cards(self, db_path):
        by_name, by_id = {}, {}
        with sqlite3.connect(db_path) as conn:
            rows = conn.execute(
                "SELECT full_identifier, name, version, simple_name, abilities, flavor_text FROM cards")
            for full_id, name, version, simple_name, abilities, flavor_text in rows:
                card = {"id": full_id, "name": name, "version": version,
                        "abilities": json.loads(abilities or "[]"), "flavor_text": flavor_text}
                # simple_name ("pongo ol' rascal") is the format RapidOCRProcessor cleans text into
                by_name.setdefault(simple_name, []).append(card)
                by_id[self.__id_key(full_id)] = card
        return by_name, by_id

    def __id_key(self, text):
        # "130/204 • EN • 1" or OCR's "130/204·EN 1.1" -> "130/204 1". OCR often reads the
        # "•" before the set as "1" or ".", so the set is the last number after "num/total".
        text = text.upper()
        match = ID_RE.search(text)
        if not match:
            return " ".join(re.findall(r"[0-9/]+", text))
        sets = re.findall(r"Q?\d+", text[match.end():].replace("EN", " "))
        return f"{match[1]}/{match[2]} {sets[-1] if sets else ''}".strip()

    def __search(self, query, index):
        """Return (best card or None, distance, confident, [(card, distance)] closest matches)."""
        if not query:
            return None, None, False, []
        if query in index:
            return index[query], 0, True, []
        closest = process.extract(query, list(index), scorer=Levenshtein.distance, limit=TOP_N)
        closest = [(index[key], dist) for key, dist, _ in closest]
        best, dist = closest[0]
        return best, dist, dist <= LEV_THRESHOLD, closest

    def classify(self, cleaned_text: str):
        """Find the card whose name + version best matches RapidOCRProcessor's cleaned text."""
        return self.__search(cleaned_text, self.name_index)

    def classify_id(self, raw_text: str):
        """Find the card from raw OCR of the collector id ("10/204 • EN • 1") in the bottom-left."""
        return self.__search(self.__id_key(raw_text or ""), self.by_id)

    @staticmethod
    def title(card):
        return f"{card['name']} - {card['version']}" if card["version"] else card["name"]
