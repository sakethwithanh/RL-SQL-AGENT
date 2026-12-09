"""Tests for schema.py: turning a SQLite database into compact prompt text."""

import sqlite3
from pathlib import Path

import pytest

from sqlagent.schema import schema_text

SPIDER_DB_DIR = Path("data/raw/spider_data/database")


@pytest.fixture
def tiny_db(tmp_path: Path) -> Path:
    """A small fake database shaped like concert_singer, plus some awkward cases."""
    path = tmp_path / "tiny.sqlite"
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE stadium (
            Stadium_ID INTEGER PRIMARY KEY,
            Name TEXT,
            Capacity INT
        );
        CREATE TABLE concert (
            concert_ID int PRIMARY KEY,
            concert_Name text,
            Stadium_ID text,
            Year text,
            FOREIGN KEY (Stadium_ID) REFERENCES stadium(Stadium_ID)
        );
        -- foreign key that names only the table (column implied = its primary key)
        CREATE TABLE ticket (
            ticket_id INTEGER PRIMARY KEY AUTOINCREMENT,
            concert_ID int REFERENCES concert
        );
        -- awkward names and a column with no type
        CREATE TABLE "weird table" ("col one" TEXT, untyped);

        INSERT INTO stadium VALUES (1, 'Hampden Park', 52500);
        INSERT INTO concert VALUES (1, 'Auditions', '1', '2014');
        INSERT INTO ticket (concert_ID) VALUES (1);  -- creates internal sqlite_sequence table
        INSERT INTO "weird table" VALUES ('a', 'b');
        """
    )
    con.commit()
    con.close()
    return path


def test_lists_every_user_table_in_creation_order(tiny_db):
    text = schema_text(tiny_db)
    positions = [text.index(f"Table {name}:") for name in ["stadium", "concert", "ticket", "weird table"]]
    assert positions == sorted(positions)


def test_hides_sqlite_internal_tables(tiny_db):
    assert "sqlite_sequence" not in schema_text(tiny_db)


def test_columns_have_lowercase_types_and_primary_keys(tiny_db):
    text = schema_text(tiny_db)
    assert "Stadium_ID (integer, primary key)" in text
    assert "concert_Name (text)" in text
    assert "Year (text)" in text


def test_column_without_type_has_no_empty_brackets(tiny_db):
    text = schema_text(tiny_db)
    assert "untyped" in text
    assert "untyped ()" not in text


def test_quoted_names_work(tiny_db):
    assert "col one (text)" in schema_text(tiny_db)


def test_foreign_keys_listed(tiny_db):
    text = schema_text(tiny_db)
    assert "Foreign keys:" in text
    assert "- concert.Stadium_ID -> stadium.Stadium_ID" in text


def test_foreign_key_without_column_points_to_primary_key(tiny_db):
    assert "- ticket.concert_ID -> concert.concert_ID" in schema_text(tiny_db)


def test_no_sample_rows_by_default(tiny_db):
    assert "Hampden Park" not in schema_text(tiny_db)


def test_sample_rows_when_asked(tiny_db):
    text = schema_text(tiny_db, sample_rows=1)
    assert "Hampden Park" in text
    assert "'2014'" in text  # text values keep quotes, so the model sees Year is stored as text


def test_does_not_modify_database(tiny_db):
    before = tiny_db.read_bytes()
    schema_text(tiny_db, sample_rows=2)
    assert tiny_db.read_bytes() == before


def test_missing_database_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        schema_text(tmp_path / "nope.sqlite")


# ---- Checks on the real Spider data (skipped if not downloaded) ----

needs_spider = pytest.mark.skipif(not SPIDER_DB_DIR.exists(), reason="Spider not downloaded")


@needs_spider
def test_real_concert_singer():
    text = schema_text(SPIDER_DB_DIR / "concert_singer" / "concert_singer.sqlite")
    assert "Table singer:" in text
    assert "- concert.Stadium_ID -> stadium.Stadium_ID" in text


@needs_spider
def test_every_spider_database_works():
    dbs = sorted(SPIDER_DB_DIR.glob("*/*.sqlite"))
    assert len(dbs) == 166
    for db in dbs:
        text = schema_text(db)
        assert text.startswith("Table "), db
