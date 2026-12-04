import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "jobpilot.db"

@contextmanager
def get_connection():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS resumes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                extracted_text TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

def save_resume(filename: str, text: str) -> int:
    created_at = datetime.now(
        timezone.utc
    ).isoformat()

    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO resumes (
                filename,
                extracted_text,
                created_at
            )
            VALUES (?, ?, ?)
            """,
            (filename, text, created_at)
        )

        return cursor.lastrowid

def get_resume(resume_id: int):
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT id, filename, extracted_text, created_at
            FROM resumes
            WHERE id = ?
            """,
            (resume_id,)
        ).fetchone()

    return dict(row) if row else None