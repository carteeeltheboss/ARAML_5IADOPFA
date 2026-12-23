# ==============================================================================
# Feedback Capture & SQLite Preference Store (data/twin.db)
# ==============================================================================

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path("data/twin.db")


class InteractionRecord(BaseModel):
    """Structured record of a single user-agent exchange."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    query: str
    response: str
    route: str = "direct"
    tools_used: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class FeedbackRecord(BaseModel):
    """User feedback (+1/-1, comment, or text edit) attached to an interaction."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    interaction_id: str
    rating: int = Field(description="+1 (thumbs up), -1 (thumbs down), 0 (neutral)")
    comment: str | None = None
    corrected_text: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class PreferencePair(BaseModel):
    """Pairwise contrast for Direct Preference Optimization (DPO)."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    interaction_id: str | None = None
    prompt: str
    chosen: str
    rejected: str
    source: str = "user_edit"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def init_db(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Initialize SQLite database with required tables and indexes."""
    path = Path(db_path or DEFAULT_DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")

    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS interactions (
                id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                query TEXT NOT NULL,
                response TEXT NOT NULL,
                route TEXT NOT NULL,
                tools_used TEXT DEFAULT '[]',
                latency_ms REAL DEFAULT 0.0,
                metadata TEXT DEFAULT '{}'
            );
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id TEXT PRIMARY KEY,
                interaction_id TEXT NOT NULL,
                rating INTEGER NOT NULL,
                comment TEXT,
                corrected_text TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (interaction_id) REFERENCES interactions(id) ON DELETE CASCADE
            );
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS preference_pairs (
                id TEXT PRIMARY KEY,
                interaction_id TEXT,
                prompt TEXT NOT NULL,
                chosen TEXT NOT NULL,
                rejected TEXT NOT NULL,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_interactions_timestamp ON interactions(timestamp);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_feedback_interaction ON feedback(interaction_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_preference_prompt ON preference_pairs(prompt);")

    return conn


class FeedbackManager:
    """Manages logging of interactions, feedback, and generation of DPO preference pairs."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path or DEFAULT_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        init_db(self.db_path).close()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def record_interaction(
        self,
        query: str,
        response: str,
        route: str = "direct",
        tools_used: list[str] | None = None,
        latency_ms: float = 0.0,
        metadata: dict[str, Any] | None = None,
        interaction_id: str | None = None,
    ) -> InteractionRecord:
        """Record an interaction between the user and the assistant."""
        rec = InteractionRecord(
            id=interaction_id or str(uuid.uuid4()),
            query=query,
            response=response,
            route=route,
            tools_used=tools_used or [],
            latency_ms=latency_ms,
            metadata=metadata or {},
        )

        with closing(self._get_connection()) as conn, conn:
            conn.execute(
                """
                INSERT INTO interactions (id, timestamp, query, response, route, tools_used, latency_ms, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.id,
                    rec.timestamp,
                    rec.query,
                    rec.response,
                    rec.route,
                    json.dumps(rec.tools_used),
                    rec.latency_ms,
                    json.dumps(rec.metadata),
                ),
            )
            conn.commit()

        logger.info("Recorded interaction %s (route=%s, latency=%.1fms)", rec.id, route, latency_ms)
        return rec

    def record_feedback(
        self,
        interaction_id: str,
        rating: int,
        comment: str | None = None,
        corrected_text: str | None = None,
    ) -> FeedbackRecord:
        """Record thumbs up/down feedback and auto-generate preference pair if corrected."""
        rec = FeedbackRecord(
            interaction_id=interaction_id,
            rating=rating,
            comment=comment,
            corrected_text=corrected_text,
        )

        with closing(self._get_connection()) as conn, conn:
            # Check interaction exists
            cursor = conn.execute("SELECT query, response FROM interactions WHERE id = ?", (interaction_id,))
            row = cursor.fetchone()
            if not row:
                raise ValueError(f"Interaction id '{interaction_id}' not found in database.")

            query, assistant_response = row["query"], row["response"]

            conn.execute(
                """
                INSERT INTO feedback (id, interaction_id, rating, comment, corrected_text, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (rec.id, rec.interaction_id, rec.rating, rec.comment, rec.corrected_text, rec.created_at),
            )

            # Auto-generate DPO preference pair if user provided an edited correction
            if corrected_text and corrected_text.strip() and corrected_text.strip() != assistant_response.strip():
                pref = PreferencePair(
                    interaction_id=interaction_id,
                    prompt=query,
                    chosen=corrected_text.strip(),
                    rejected=assistant_response.strip(),
                    source="user_edit",
                )
                conn.execute(
                    """
                    INSERT INTO preference_pairs (id, interaction_id, prompt, chosen, rejected, source, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (pref.id, pref.interaction_id, pref.prompt, pref.chosen, pref.rejected, pref.source, pref.created_at),
                )
                logger.info("Constructed DPO preference pair %s from user correction", pref.id)

            conn.commit()

        return rec

    def routing_feedback(self) -> list[tuple[str, str, float, int]]:
        """Return the latest rating for each chat or document response."""
        with closing(self._get_connection()) as conn:
            rows = conn.execute(
                """
                SELECT i.query, i.route, i.latency_ms, f.rating
                FROM interactions AS i
                JOIN feedback AS f ON f.rowid = (
                    SELECT MAX(rowid) FROM feedback WHERE interaction_id = i.id
                )
                WHERE i.route IN ('direct', 'rag')
                """
            ).fetchall()
        return [(row["query"], row["route"], row["latency_ms"], row["rating"]) for row in rows]

    def add_preference_pair(
        self,
        prompt: str,
        chosen: str,
        rejected: str,
        source: str = "curated",
        interaction_id: str | None = None,
    ) -> PreferencePair:
        """Directly insert a preference pair for DPO alignment."""
        pair = PreferencePair(
            interaction_id=interaction_id,
            prompt=prompt.strip(),
            chosen=chosen.strip(),
            rejected=rejected.strip(),
            source=source,
        )
        with closing(self._get_connection()) as conn, conn:
            conn.execute(
                """
                INSERT INTO preference_pairs (id, interaction_id, prompt, chosen, rejected, source, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (pair.id, pair.interaction_id, pair.prompt, pair.chosen, pair.rejected, pair.source, pair.created_at),
            )
            conn.commit()
        return pair

    def get_preference_pairs(self, limit: int | None = None) -> list[PreferencePair]:
        """Fetch all stored preference pairs."""
        query = "SELECT id, interaction_id, prompt, chosen, rejected, source, created_at FROM preference_pairs ORDER BY created_at ASC"
        params: tuple[Any, ...] = ()
        if limit is not None:
            query += " LIMIT ?"
            params = (limit,)

        with closing(self._get_connection()) as conn:
            cursor = conn.execute(query, params)
            rows = cursor.fetchall()

        return [
            PreferencePair(
                id=r["id"],
                interaction_id=r["interaction_id"],
                prompt=r["prompt"],
                chosen=r["chosen"],
                rejected=r["rejected"],
                source=r["source"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def export_dpo_jsonl(self, output_path: Path | str | None = None) -> Path:
        """Export all preference pairs as JSONL formatted for HuggingFace TRL DPO training."""
        dest = Path(output_path or "data/prefs.jsonl")
        dest.parent.mkdir(parents=True, exist_ok=True)

        pairs = self.get_preference_pairs()
        with open(dest, "w", encoding="utf-8") as f:
            for p in pairs:
                line = json.dumps(
                    {
                        "prompt": p.prompt,
                        "chosen": p.chosen,
                        "rejected": p.rejected,
                    },
                    ensure_ascii=False,
                )
                f.write(line + "\n")

        logger.info("Exported %d DPO preference pairs to %s", len(pairs), dest)
        return dest

    def get_stats(self) -> dict[str, Any]:
        """Return aggregate telemetry on interactions, feedback, and preferences."""
        with closing(self._get_connection()) as conn:
            total_interactions = conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0]
            total_feedback = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
            positive_feedback = conn.execute("SELECT COUNT(*) FROM feedback WHERE rating > 0").fetchone()[0]
            negative_feedback = conn.execute("SELECT COUNT(*) FROM feedback WHERE rating < 0").fetchone()[0]
            total_pairs = conn.execute("SELECT COUNT(*) FROM preference_pairs").fetchone()[0]

        return {
            "total_interactions": total_interactions,
            "total_feedback": total_feedback,
            "positive_feedback": positive_feedback,
            "negative_feedback": negative_feedback,
            "total_preference_pairs": total_pairs,
            "satisfaction_rate": (positive_feedback / total_feedback) if total_feedback > 0 else 0.0,
        }
