"""SQLite storage for posts, the interest profile, discovered articles and drafts."""
import json
import os
import sqlite3
from contextlib import contextmanager

DB_PATH = os.environ.get(
    "ENGINE_DB", os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "engine.db")
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS posts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,              -- 'share' (your post) or 'comment' (your reply on someone's post)
    date TEXT,
    post_url TEXT,
    text TEXT NOT NULL,
    article_url TEXT,
    article_title TEXT,
    article_text TEXT,
    fetch_error TEXT,
    analysis TEXT,                   -- JSON from the LLM
    UNIQUE(kind, date, text)
);
CREATE TABLE IF NOT EXISTS profile (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    data TEXT NOT NULL,
    updated TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    url TEXT UNIQUE NOT NULL,
    title TEXT,
    source TEXT,                     -- web | linkedin | rss
    summary TEXT,
    published TEXT,
    text TEXT,
    similarity REAL,
    llm_score REAL,
    reason TEXT,
    angle TEXT,
    final_score REAL,
    found_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS drafts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER REFERENCES candidates(id),
    data TEXT NOT NULL,
    created TEXT DEFAULT CURRENT_TIMESTAMP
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


def get_profile():
    with connect() as c:
        row = c.execute("SELECT data FROM profile WHERE id = 1").fetchone()
    return json.loads(row["data"]) if row else None


def save_profile(data: dict):
    with connect() as c:
        c.execute(
            "INSERT INTO profile (id, data, updated) VALUES (1, ?, CURRENT_TIMESTAMP) "
            "ON CONFLICT(id) DO UPDATE SET data = excluded.data, updated = CURRENT_TIMESTAMP",
            (json.dumps(data),),
        )
