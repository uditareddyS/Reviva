"""
SQLite persistence layer for the recovery agent.

Stores processed session classifications and recovery attempts so the
dashboard can read accumulated data without re-running the pipeline.
"""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).parent / "recovery_agent.db"

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_CREATE_SESSIONS = """\
CREATE TABLE IF NOT EXISTS sessions_processed (
    session_id TEXT PRIMARY KEY,
    stage_reached TEXT,
    customer_segment TEXT,
    cart_value REAL,
    payment_method_attempted TEXT,
    predicted_reason TEXT,
    confidence REAL,
    reasoning TEXT,
    processed_at TEXT
);
"""

_CREATE_ATTEMPTS = """\
CREATE TABLE IF NOT EXISTS recovery_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    attempt_number INTEGER NOT NULL,
    channel TEXT,
    message TEXT,
    tone TEXT,
    sent_at TEXT,
    outcome TEXT,
    stopping_rule_reason TEXT,
    FOREIGN KEY (session_id) REFERENCES sessions_processed(session_id)
);
"""


# ---------------------------------------------------------------------------
# DB lifecycle
# ---------------------------------------------------------------------------

def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create tables if they don't exist. Safe to call repeatedly."""
    conn = _connect()
    try:
        conn.execute(_CREATE_SESSIONS)
        conn.execute(_CREATE_ATTEMPTS)
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

def save_session_classification(session: dict, classification: dict) -> None:
    """Insert or update a session's classification in sessions_processed."""
    conn = _connect()
    try:
        conn.execute(
            """\
            INSERT INTO sessions_processed
                (session_id, stage_reached, customer_segment, cart_value,
                 payment_method_attempted, predicted_reason, confidence,
                 reasoning, processed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                predicted_reason = excluded.predicted_reason,
                confidence = excluded.confidence,
                reasoning = excluded.reasoning,
                processed_at = excluded.processed_at
            """,
            (
                session.get("session_id", ""),
                session.get("stage_reached", ""),
                session.get("customer_segment", ""),
                float(session.get("cart_value", 0)),
                session.get("payment_method_attempted", ""),
                classification.get("predicted_reason", ""),
                classification.get("confidence", 0.0),
                classification.get("reasoning", ""),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Attempts
# ---------------------------------------------------------------------------

def get_attempt_history(session_id: str) -> list[dict]:
    """Return past recovery attempts for a session, shaped for can_send_recovery."""
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT session_id, sent_at, channel, outcome "
            "FROM recovery_attempts WHERE session_id = ? ORDER BY sent_at",
            (session_id,),
        ).fetchall()
        return [
            {
                "session_id": r["session_id"],
                "sent_at": datetime.fromisoformat(r["sent_at"]),
                "channel": r["channel"],
                "outcome": r["outcome"],
            }
            for r in rows
        ]
    finally:
        conn.close()


def save_recovery_attempt(
    session_id: str,
    channel: str,
    message: str,
    tone: str,
    stopping_rule_reason: str,
    outcome: str = "pending",
) -> None:
    """Insert a new recovery attempt. Auto-increments attempt_number for the session."""
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT MAX(attempt_number) as max_num FROM recovery_attempts WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        next_num = (row["max_num"] or 0) + 1

        conn.execute(
            """\
            INSERT INTO recovery_attempts
                (session_id, attempt_number, channel, message, tone,
                 sent_at, outcome, stopping_rule_reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                next_num,
                channel,
                message,
                tone,
                datetime.now(timezone.utc).isoformat(),
                outcome,
                stopping_rule_reason,
            ),
        )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Queries (dashboard-facing)
# ---------------------------------------------------------------------------

def get_all_sessions_with_attempts() -> list[dict]:
    """Joined view of sessions and their recovery attempts."""
    conn = _connect()
    try:
        rows = conn.execute(
            """\
            SELECT
                s.session_id, s.stage_reached, s.customer_segment,
                s.cart_value, s.payment_method_attempted,
                s.predicted_reason, s.confidence, s.reasoning,
                s.processed_at,
                r.id as attempt_id, r.attempt_number, r.channel,
                r.message as attempt_message, r.tone as attempt_tone,
                r.sent_at, r.outcome, r.stopping_rule_reason
            FROM sessions_processed s
            LEFT JOIN recovery_attempts r ON s.session_id = r.session_id
            ORDER BY s.session_id, r.attempt_number
            """,
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_summary_stats() -> dict:
    """Summary statistics for the dashboard's top-level metrics."""
    conn = _connect()
    try:
        total_sessions = conn.execute(
            "SELECT COUNT(*) as c FROM sessions_processed"
        ).fetchone()["c"]

        total_attempts = conn.execute(
            "SELECT COUNT(*) as c FROM recovery_attempts"
        ).fetchone()["c"]

        recovered = conn.execute(
            "SELECT COUNT(*) as c FROM recovery_attempts WHERE outcome = 'recovered'"
        ).fetchone()["c"]

        recovery_rate = recovered / total_attempts if total_attempts > 0 else 0.0

        # Breakdown by reason
        by_reason = {}
        rows = conn.execute(
            """\
            SELECT s.predicted_reason,
                   COUNT(*) as attempts,
                   SUM(CASE WHEN r.outcome = 'recovered' THEN 1 ELSE 0 END) as recovered
            FROM recovery_attempts r
            JOIN sessions_processed s ON r.session_id = s.session_id
            GROUP BY s.predicted_reason
            """,
        ).fetchall()
        for r in rows:
            by_reason[r["predicted_reason"]] = {
                "attempts": r["attempts"],
                "recovered": r["recovered"],
                "recovery_rate": r["recovered"] / r["attempts"] if r["attempts"] > 0 else 0,
            }

        return {
            "total_sessions": total_sessions,
            "total_attempts": total_attempts,
            "recovered": recovered,
            "recovery_rate": recovery_rate,
            "by_reason": by_reason,
        }
    finally:
        conn.close()
