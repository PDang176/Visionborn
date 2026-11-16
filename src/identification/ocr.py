import json
import re
import sqlite3
import unicodedata

import cv2
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from rapidocr import RapidOCR

from src.utils import config

DB_PATH = config.path("database", "sqlite_path")
REGIONS = config.load("camera")["ocr_regions"]

# ── Text extraction (RapidOCR) ───────────────────────────────────────────────
UPSCALE = 3  # small text OCRs much better when enlarged
# px border added after upscaling; text touching the crop edge often goes undetected
NAME_PADDING = 15
ID_PADDING = 10
# RapidOCR's text detector resizes every image before searching it; its default ("min", 736)
# enlarges the short side to 736 px, turning a 954x150 name banner into ~4700x736 and taking
# ~1 s. Capping the long side reads names 5x faster and more accurately, but the tiny id line
# reads best with the default.
NAME_DET_LIMIT = {"Det.limit_type": "max", "Det.limit_side_len": 960}
ID_DET_LIMIT = {}

# ── Catalog search (RapidFuzz) ───────────────────────────────────────────────
# Minimum normalized Levenshtein similarity (0-100) for a fuzzy match to count as confident
FUZZY_CUTOFF = config.load("benchmark")["identifiers"]["ocr"]["fuzzy_cutoff"]
TOP_N = max(config.load("benchmark")["runtime"]["top_k"])  # closest matches to return

# Promo totals aren't numeric and variants carry a letter, e.g. "1/DIS • EN • 4", "4a/204 • EN • 3"
ID_RE = re.compile(r"(\d+[A-Z]?)\s*/\s*([A-Z0-9]+)")


def _crop(img, box):
    # box is (x0, y0, x1, y1) as fractions of the image
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    return img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


class RapidOCRProcessor:
    def __init__(self, upscale=UPSCALE, name_padding=NAME_PADDING, id_padding=ID_PADDING, threads=-1):
        # threads caps the CPU cores each read uses (-1 = all), leaving room for other work
        self.upscale = upscale
        self.name_padding = name_padding
        self.id_padding = id_padding
        self.name_engine = self.__engine(NAME_DET_LIMIT, threads)
        self.id_engine = self.__engine(ID_DET_LIMIT, threads)

    def __engine(self, det_limit, threads):
        return RapidOCR(
            params={
                "Det.model_path": str(config.path("models", "rapidocr", "det_model_path")),
                "Cls.model_path": str(config.path("models", "rapidocr", "cls_model_path")),
                "Rec.model_path": str(config.path("models", "rapidocr", "rec_model_path")),
                "EngineConfig.onnxruntime.intra_op_num_threads": threads,
                **det_limit,
            }
        )

    # card_img must already be upright with the name legible (the localizer's rectified crop),
    # so locations come in landscape. Upscaling happens in extract_name / extract_id.
    @staticmethod
    def crop_name(card_img, is_location=False):
        return _crop(card_img, REGIONS["location_title_box" if is_location else "title_box"])

    @staticmethod
    def crop_id(card_img, is_location=False):
        return _crop(card_img, REGIONS["location_collector_id_box" if is_location else "collector_id_box"])

    def extract_name(self, image_array):
        raw = self.__read(self.name_engine, image_array, self.name_padding)
        return raw, self.__clean_text(raw)

    def extract_id(self, image_array):
        # CardProcessor parses the raw id text itself, so there is no cleaning here
        return self.__read(self.id_engine, image_array, self.id_padding)

    def __read(self, engine, image_array, padding):
        if self.upscale != 1:
            image_array = cv2.resize(image_array, None, fx=self.upscale, fy=self.upscale,
                                     interpolation=cv2.INTER_CUBIC)
        if padding:
            image_array = cv2.copyMakeBorder(image_array, padding, padding, padding, padding,
                                             cv2.BORDER_REPLICATE)
        result = engine(image_array)
        return " ".join(result.txts).strip() if result.txts else ""

    def __clean_text(self, raw: str) -> str:
        # Match the database's simple_name: "Mr. Smee 3" -> "mr smee", "Pongo OL' RASCAL" -> "pongo ol' rascal"
        if not raw:
            return ""

        # Drop the cost/strength/willpower digits that share the name banner
        words = [word for word in raw.split() if not word.isdigit()]
        text = " ".join(words).lower().replace("’", "'").replace("‘", "'")
        # Strip accents ("Félix" -> "felix"), then keep only what simple_name keeps
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
        cleaned = re.sub(r"[^a-z0-9 '&*\-]+", "", text)

        return " ".join(cleaned.split())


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
        best_key, dist, _ = closest[0]
        # Judge confidence relative to length: 3 edits is a near miss on a long name but a
        # different card on a short collector id
        confident = Levenshtein.normalized_similarity(query, best_key) * 100 >= FUZZY_CUTOFF
        return index[best_key], dist, confident, [(index[key], d) for key, d, _ in closest]

    def classify(self, cleaned_text: str):
        """Find the card whose name + version best matches RapidOCRProcessor's cleaned text."""
        return self.__search(cleaned_text, self.name_index)

    def classify_id(self, raw_text: str):
        """Find the card from raw OCR of the collector id ("10/204 • EN • 1") in the bottom-left."""
        return self.__search(self.__id_key(raw_text or ""), self.by_id)

    @staticmethod
    def title(card):
        return f"{card['name']} - {card['version']}" if card["version"] else card["name"]
