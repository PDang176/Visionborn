from __future__ import annotations

import dataclasses
import sqlite3
import sys
from pathlib import Path

import pytest

# Make `src` importable however pytest is launched (pytest, python -m pytest, from any directory)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_project_config
from src.utils.db import CardDatabase


@pytest.fixture(scope="module")
def db() -> CardDatabase:
    """Load the read-only SQLite catalog once for all tests in this module."""
    cfg = load_project_config()
    return CardDatabase(cfg.path("database", "sqlite_path"), project_root=cfg.root_dir)


def test_database_loads_in_deterministic_order(db: CardDatabase) -> None:
    """Verify the catalog is non-empty and sorted by ascending primary key."""
    records = db.all_records()

    assert len(records) > 0
    assert len(db) == len(records)

    ids = [r.id for r in records]
    assert ids == sorted(ids)
    assert len(set(ids)) == len(ids)  # No duplicate primary keys


def test_records_are_complete(db: CardDatabase) -> None:
    """Every row has a lowercase simple_name and a relative image path."""
    for rec in db.all_records():
        assert rec.simple_name and rec.simple_name == rec.simple_name.lower()
        assert rec.image_path and not Path(rec.image_path).is_absolute()


def test_lookup_by_id_and_many(db: CardDatabase) -> None:
    """Verify O(1) single and batch primary-key lookups preserve order."""
    records = db.all_records()
    sample = records[:5]
    sample_ids = [r.id for r in sample]

    assert db.get_by_id(sample[0].id) == sample[0]
    assert db.get_by_id(-1) is None

    # Reverse order to confirm get_many_by_ids preserves input ranking (e.g., Top-5)
    reversed_ids = list(reversed(sample_ids))
    resolved = db.get_many_by_ids(reversed_ids)
    assert [r.id for r in resolved] == reversed_ids

    # Invalid IDs should be safely skipped without raising
    assert len(db.get_many_by_ids([-1, sample[0].id, 999999])) == 1


def test_lookup_by_name(db: CardDatabase) -> None:
    """Verify case- and whitespace-insensitive lookup by simple_name."""
    first = db.all_records()[0]

    assert first in db.get_by_name(first.simple_name)
    assert first in db.get_by_name(f"  {first.simple_name.upper()} ")
    assert db.get_by_name("nonexistent card name fake version") == []


def test_reprints_share_a_name(db: CardDatabase) -> None:
    """Every printing of a name is returned, first printing (lowest id) first."""
    names = db.names()
    assert len(names) == len(set(names))  # Each name listed once
    assert len(names) < len(db)  # Reprints and enchanted versions share names

    for name in names:
        printings = db.get_by_name(name)
        assert printings, name
        assert all(rec.simple_name == name for rec in printings)
        assert [rec.id for rec in printings] == sorted(rec.id for rec in printings)

    # Every record is reachable through exactly one name
    assert sum(len(db.get_by_name(name)) for name in names) == len(db)


def test_returned_lists_are_copies(db: CardDatabase) -> None:
    """Mutating a returned list must not change the cached catalog."""
    db.all_records().clear()
    first = db.all_records()[0]
    db.get_by_name(first.simple_name).clear()
    db.names().clear()

    assert len(db.all_records()) == len(db)
    assert db.get_by_name(first.simple_name)
    assert db.names()


def test_records_are_immutable(db: CardDatabase) -> None:
    rec = db.all_records()[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        rec.simple_name = "changed"  # type: ignore[misc]


def test_database_is_opened_read_only(db: CardDatabase) -> None:
    """The same read-only URI CardDatabase uses must refuse writes."""
    uri = f"file:{db.sqlite_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM cards WHERE id = -1")
    finally:
        conn.close()


def test_missing_database_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="01_ingest_catalog.py"):
        CardDatabase(tmp_path / "missing.db")


def test_all_reference_images_exist(db: CardDatabase) -> None:
    """Confirm every SQLite image_path resolves to a real file on disk."""
    missing = [
        rec.image_path
        for rec in db.all_records()
        if not db.resolve_image_path(rec).exists()
    ]
    assert not missing, f"Missing {len(missing)} reference images (first 5): {missing[:5]}"
