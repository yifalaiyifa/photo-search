import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "photos.db"


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS photos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT UNIQUE NOT NULL,
                filename TEXT NOT NULL,
                tags TEXT NOT NULL DEFAULT '[]',
                mtime REAL,
                size INTEGER,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_photos_filename ON photos(filename)"
        )
        cols = [r[1] for r in conn.execute("PRAGMA table_info(photos)")]
        if "favorite" not in cols:
            conn.execute("ALTER TABLE photos ADD COLUMN favorite INTEGER DEFAULT 0")
