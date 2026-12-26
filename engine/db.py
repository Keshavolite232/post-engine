"""SQLite storage for articles, their pictures and the revision chat."""
import os
import sqlite3
from contextlib import contextmanager

DB_PATH = os.environ.get(
    "ENGINE_DB", os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "engine.db")
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created TEXT DEFAULT CURRENT_TIMESTAMP,
    keywords TEXT,
    links TEXT,          -- JSON list of URLs the user gave
    sources TEXT,        -- JSON {"sources": [{url,title,text}], "problems": [str]}
    title TEXT,
    body TEXT,           -- markdown
    chat TEXT DEFAULT '[]'  -- JSON list of {role, text}
);
CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id INTEGER REFERENCES articles(id),
    mime TEXT,
    data BLOB
);
"""


@contextmanager
def connect():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()
