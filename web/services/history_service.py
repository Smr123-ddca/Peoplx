"""
history_service.py
------------------
Lightweight SQLite persistence service recording previous crowd estimation runs.
Supports configurable retention without silently deleting stored user images.
"""

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional
import config


class HistoryService:
    """Thread-safe SQLite storage for crowd estimation job history."""

    def __init__(
        self,
        db_path: Path = config.HISTORY_DB_PATH,
        max_records: int = config.MAX_HISTORY_RECORDS,
    ) -> None:
        self.db_path = Path(db_path)
        self.max_records = int(max_records)
        self._lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS processing_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_name TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    estimated_count INTEGER NOT NULL,
                    processing_time_seconds REAL NOT NULL,
                    conf_threshold REAL NOT NULL,
                    imgsz INTEGER NOT NULL,
                    model_name TEXT NOT NULL,
                    backend_used TEXT NOT NULL,
                    status TEXT NOT NULL,
                    original_url TEXT,
                    annotated_url TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def add_record(
        self,
        image_name: str,
        source_type: str,
        estimated_count: int,
        processing_time_seconds: float,
        conf_threshold: float,
        imgsz: int,
        model_name: str,
        backend_used: str,
        status: str,
        original_url: Optional[str] = None,
        annotated_url: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> int:
        created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO processing_history (
                    image_name, source_type, estimated_count, processing_time_seconds,
                    conf_threshold, imgsz, model_name, backend_used, status,
                    original_url, annotated_url, error_message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    image_name,
                    source_type,
                    int(estimated_count),
                    round(float(processing_time_seconds), 3),
                    float(conf_threshold),
                    int(imgsz),
                    str(model_name),
                    str(backend_used),
                    str(status),
                    original_url,
                    annotated_url,
                    error_message,
                    created_at,
                ),
            )
            record_id = int(cursor.lastrowid)

            # Prune only older DB log rows beyond configured retention
            if self.max_records > 0:
                conn.execute(
                    """
                    DELETE FROM processing_history
                    WHERE id NOT IN (
                        SELECT id FROM processing_history ORDER BY id DESC LIMIT ?
                    )
                    """,
                    (self.max_records,),
                )
            conn.commit()
            return record_id

    def list_records(self, limit: int = 50) -> List[Dict]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, image_name, source_type, estimated_count,
                       processing_time_seconds, conf_threshold, imgsz,
                       model_name, backend_used, status, original_url,
                       annotated_url, error_message, created_at
                FROM processing_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def clear_history(self) -> int:
        with self._lock, self._connect() as conn:
            cursor = conn.execute("DELETE FROM processing_history")
            conn.commit()
            return int(cursor.rowcount or 0)
