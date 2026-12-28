import os
import sqlite3
from contextlib import contextmanager, closing
from typing import Iterator


@contextmanager
def database() -> Iterator[sqlite3.Connection]:
    """Commit a request atomically and release its connection."""
    with closing(sqlite3.connect(os.getenv("DB_PATH", "labels.db"))) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE IF NOT EXISTS items(
            id INTEGER PRIMARY KEY, text TEXT, label TEXT, check_label TEXT,
            gap REAL, reason TEXT, review INTEGER, tokens INTEGER, ms REAL,
            final TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)""")
        yield db
