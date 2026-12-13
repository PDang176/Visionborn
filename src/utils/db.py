"""Read-only, in-memory bridge between data/lorcana_cards.db and the rest of the pipeline."""
from __future__ import annotations

if __name__ == "__main__":  # library module: import it, don't run it
    raise SystemExit("src/utils/db.py is a library module and can't be run on its own. "
                     "Import it (from src.utils.db import ...) or run a script in scripts/.")

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from src.utils.config import ROOT_DIR, get_config

DB_PATH = get_config().path("database", "sqlite_path")


@dataclass(frozen=True)
class CardRecord:
    """Immutable record for a single card row in SQLite."""

    id: int  # LorcanaJSON's card id
    simple_name: str  # lowercase name + version, e.g. "ariel on human legs"
    image_path: str  # reference image relative to the project root, e.g. "data/images/set1/1_<hash>.jpg"


class CardDatabase:
    """Read-only, in-memory cached accessor for `data/lorcana_cards.db`.

    Loads the entire `cards` table into memory at initialization so high-FPS
    benchmark loops can resolve ids, names and image paths in O(1) time
    without disk I/O or SQLite thread-locking overhead.
    """

    def __init__(self, sqlite_path: str | Path = DB_PATH, project_root: Path = ROOT_DIR) -> None:
        self.sqlite_path = Path(sqlite_path)
        if not self.sqlite_path.exists():
            raise FileNotFoundError(
                f"SQLite catalog database not found at '{self.sqlite_path}'. "
                "Run `python scripts/01_ingest_catalog.py` first."
            )

        self.project_root = project_root
        self._records_by_id: Dict[int, CardRecord] = {}
        # Reprints and enchanted versions share a simple_name, so each name maps to every printing
        self._records_by_name: Dict[str, List[CardRecord]] = {}
        self._ordered_records: List[CardRecord] = []

        self._load_all()

    def _load_all(self) -> None:
        """Read all rows from the `cards` table in deterministic primary-key order."""
        # mode=ro opens the file read-only, so nothing in the pipeline can modify the catalog
        uri = f"file:{self.sqlite_path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        try:
            rows = conn.execute("SELECT id, simple_name, image_path FROM cards ORDER BY id ASC")
            for card_id, simple_name, image_path in rows:
                record = CardRecord(id=int(card_id), simple_name=simple_name.strip(),
                                    image_path=image_path.strip())
                self._records_by_id[record.id] = record
                self._records_by_name.setdefault(record.simple_name, []).append(record)
                self._ordered_records.append(record)
        finally:
            # sqlite3's context manager only commits; it never closes the connection
            conn.close()

    def __len__(self) -> int:
        return len(self._ordered_records)

    def get_by_id(self, card_id: int) -> Optional[CardRecord]:
        """Resolve a single SQLite primary key (or Faiss/FLANN row ID) to its CardRecord."""
        return self._records_by_id.get(int(card_id))

    def get_many_by_ids(self, card_ids: Iterable[int]) -> List[CardRecord]:
        """Resolve an ordered sequence of predicted IDs (e.g., Top-5 candidates), skipping unknown ones."""
        return [rec for cid in card_ids if (rec := self._records_by_id.get(int(cid))) is not None]

    def get_by_name(self, simple_name: str) -> List[CardRecord]:
        """Every printing with this exact simple_name, lowest id (first printing) first."""
        return list(self._records_by_name.get(simple_name.strip().lower(), []))

    def names(self) -> List[str]:
        """Every distinct simple_name, in order of first printing."""
        return list(self._records_by_name)

    def all_records(self) -> List[CardRecord]:
        """Return all cards sorted by ascending primary key `id`."""
        return list(self._ordered_records)

    def resolve_image_path(self, record: CardRecord) -> Path:
        """Return an absolute Path to the local reference card image."""
        img_path = Path(record.image_path)
        return img_path if img_path.is_absolute() else self.project_root / img_path
