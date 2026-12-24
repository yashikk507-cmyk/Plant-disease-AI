"""SQLite prediction history + stats. Zero setup, works offline, free."""
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from .config import DB_PATH


@contextmanager
def _conn():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db() -> None:
    with _conn() as con:
        con.execute(
            """CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                filename TEXT,
                plant TEXT,
                disease TEXT,
                class_name TEXT,
                confidence REAL,
                healthy INTEGER,
                unknown INTEGER
            )"""
        )


def save_prediction(filename, plant, disease, class_name, confidence, healthy, unknown) -> int:
    with _conn() as con:
        cur = con.execute(
            "INSERT INTO predictions (created_at, filename, plant, disease, class_name,"
            " confidence, healthy, unknown) VALUES (?,?,?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(), filename, plant, disease,
             class_name, confidence, int(healthy), int(unknown)),
        )
        return cur.lastrowid


def list_history(limit: int = 50) -> list[dict]:
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def stats() -> dict:
    with _conn() as con:
        total = con.execute("SELECT COUNT(*) c FROM predictions").fetchone()["c"]
        healthy = con.execute(
            "SELECT COUNT(*) c FROM predictions WHERE healthy=1").fetchone()["c"]
        unknown = con.execute(
            "SELECT COUNT(*) c FROM predictions WHERE unknown=1").fetchone()["c"]
        top = con.execute(
            "SELECT plant, disease, COUNT(*) c FROM predictions WHERE healthy=0"
            " GROUP BY plant, disease ORDER BY c DESC LIMIT 5").fetchall()
        by_plant = con.execute(
            "SELECT plant, COUNT(*) c FROM predictions GROUP BY plant ORDER BY c DESC"
        ).fetchall()
        avg = con.execute(
            "SELECT AVG(confidence) a FROM predictions WHERE unknown=0").fetchone()["a"]
    return {
        "total_scans": total,
        "healthy_scans": healthy,
        "diseased_scans": total - healthy - unknown,
        "unknown_scans": unknown,
        "average_confidence": round(avg, 4) if avg else None,
        "most_common_diseases": [dict(r) for r in top],
        "scans_by_plant": [dict(r) for r in by_plant],
    }
