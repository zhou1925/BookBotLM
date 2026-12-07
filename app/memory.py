"""SQLite-backed session memory with rolling context compaction."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class MemoryTurn:
    """A single conversational turn stored for a session."""

    role: str  # "user" | "assistant"
    content: str
    created_at: str


class MemoryStore:
    """Persistent conversation memory per session with compaction support."""

    def __init__(
        self,
        db_path: str = "data/harness_memory.db",
        max_recent_turns: int = 8,
        compaction_trigger_turns: int = 16,
    ) -> None:
        self.db_path = db_path
        self.max_recent_turns = max_recent_turns
        self.compaction_trigger_turns = compaction_trigger_turns
        self._memory_conn: sqlite3.Connection | None = (
            sqlite3.connect(":memory:", check_same_thread=False)
            if db_path == ":memory:"
            else None
        )
        if self._memory_conn is not None:
            self._memory_conn.row_factory = sqlite3.Row
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        if self._memory_conn is not None:
            return self._memory_conn
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_session_turns_session
                ON session_turns (session_id, id)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_summaries (
                    session_id TEXT PRIMARY KEY,
                    summary TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS processed_updates (
                    update_id INTEGER PRIMARY KEY,
                    created_at TEXT NOT NULL
                )
                """
            )

    def add_turn(self, session_id: str, role: str, content: str) -> None:
        """Persist a single user or assistant turn."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO session_turns (session_id, role, content, created_at) "
                "VALUES (?, ?, ?, ?)",
                (session_id, role, content, now),
            )

    def get_context(self, session_id: str) -> tuple[str, list[MemoryTurn]]:
        """Return (rolling_summary, recent_turns) for a session."""
        with self._connect() as conn:
            summary_row = conn.execute(
                "SELECT summary FROM session_summaries WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            rows = conn.execute(
                """
                SELECT role, content, created_at
                FROM session_turns
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, self.max_recent_turns),
            ).fetchall()

        summary = str(summary_row["summary"]) if summary_row else ""
        turns = [
            MemoryTurn(
                role=str(r["role"]),
                content=str(r["content"]),
                created_at=str(r["created_at"]),
            )
            for r in reversed(rows)
        ]
        return summary, turns

    def maybe_compact(
        self,
        session_id: str,
        summarizer: Callable[[str, list[MemoryTurn]], str] | None = None,
    ) -> bool:
        """Compact older turns into a rolling summary when turn count exceeds trigger."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, role, content, created_at
                FROM session_turns
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()

            if len(rows) <= self.compaction_trigger_turns:
                return False

            cutoff = len(rows) - self.max_recent_turns
            if cutoff <= 0:
                return False

            older_rows = rows[:cutoff]
            older_turns = [
                MemoryTurn(
                    role=str(r["role"]),
                    content=str(r["content"]),
                    created_at=str(r["created_at"]),
                )
                for r in older_rows
            ]

            summary_row = conn.execute(
                "SELECT summary FROM session_summaries WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            existing_summary = str(summary_row["summary"]) if summary_row else ""

            new_summary = (
                summarizer(existing_summary, older_turns)
                if summarizer is not None
                else _fallback_summarize(existing_summary, older_turns)
            )

            now = datetime.now(timezone.utc).isoformat()
            conn.execute(
                """
                INSERT INTO session_summaries (session_id, summary, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    summary = excluded.summary,
                    updated_at = excluded.updated_at
                """,
                (session_id, new_summary[:2500], now),
            )
            max_id_to_delete = older_rows[-1]["id"]
            conn.execute(
                "DELETE FROM session_turns WHERE session_id = ? AND id <= ?",
                (session_id, max_id_to_delete),
            )
        return True

    def clear_session(self, session_id: str) -> None:
        """Delete all turns and summary for a session."""
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM session_turns WHERE session_id = ?", (session_id,)
            )
            conn.execute(
                "DELETE FROM session_summaries WHERE session_id = ?", (session_id,)
            )

    def mark_update_processed(self, update_id: int) -> bool:
        """Record a Telegram update_id idempotently. Returns False if already seen."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT OR IGNORE INTO processed_updates (update_id, created_at) "
                "VALUES (?, ?)",
                (update_id, now),
            )
            return cursor.rowcount == 1


def _fallback_summarize(existing_summary: str, turns: list[MemoryTurn]) -> str:
    """Deterministic fallback compaction when no LLM summarizer is provided."""
    snippets = [f"{t.role}: {t.content[:140]}" for t in turns[-6:]]
    merged = " | ".join(snippets)
    if existing_summary:
        return f"{existing_summary}\n{merged}"[-2000:]
    return merged[-2000:]
