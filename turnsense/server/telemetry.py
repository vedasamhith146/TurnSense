"""SQLite telemetry persistence for TurnSense streaming sessions and turn decisions."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

from turnsense.config import DB_PATH


class TelemetryStore:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS turn_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    session_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    transcript TEXT NOT NULL,
                    silence_ms REAL NOT NULL,
                    speech_ms REAL NOT NULL,
                    p_complete_v2 REAL NOT NULL,
                    p_continue_v2 REAL NOT NULL,
                    acoustic_gate REAL NOT NULL,
                    linguistic_gate REAL NOT NULL,
                    decision TEXT NOT NULL,
                    inference_ms REAL NOT NULL,
                    fixed_500_triggered INTEGER NOT NULL,
                    fixed_800_triggered INTEGER NOT NULL,
                    fixed_1200_triggered INTEGER NOT NULL
                )
                """
            )
            conn.commit()

    def record_turn(
        self,
        session_id: str,
        source: str,
        transcript: str,
        silence_ms: float,
        speech_ms: float,
        p_complete_v2: float,
        p_continue_v2: float,
        acoustic_gate: float,
        linguistic_gate: float,
        decision: str,
        inference_ms: float,
        fixed_500: bool,
        fixed_800: bool,
        fixed_1200: bool,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO turn_events (
                    created_at, session_id, source, transcript, silence_ms, speech_ms,
                    p_complete_v2, p_continue_v2, acoustic_gate, linguistic_gate,
                    decision, inference_ms, fixed_500_triggered, fixed_800_triggered, fixed_1200_triggered
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    session_id,
                    source,
                    transcript,
                    silence_ms,
                    speech_ms,
                    p_complete_v2,
                    p_continue_v2,
                    acoustic_gate,
                    linguistic_gate,
                    decision,
                    inference_ms,
                    int(fixed_500),
                    int(fixed_800),
                    int(fixed_1200),
                ),
            )
            conn.commit()

    def get_summary(self, limit: int = 25) -> dict:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM turn_events ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_events,
                    AVG(inference_ms) AS avg_inference_ms,
                    AVG(p_complete_v2) AS avg_p_complete,
                    SUM(CASE WHEN decision = 'TRIGGER_AI_RESPONSE' THEN 1 ELSE 0 END) AS triggers,
                    SUM(CASE WHEN decision = 'HOLD_THINKING' THEN 1 ELSE 0 END) AS holds
                FROM turn_events
                """
            ).fetchone()
        return {
            "total_events": int(agg["total_events"] or 0),
            "avg_inference_ms": round(float(agg["avg_inference_ms"] or 0.0), 3),
            "avg_p_complete": round(float(agg["avg_p_complete"] or 0.0), 4),
            "triggers": int(agg["triggers"] or 0),
            "holds": int(agg["holds"] or 0),
            "recent": [dict(r) for r in rows],
        }
