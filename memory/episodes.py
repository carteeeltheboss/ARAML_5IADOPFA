# ==============================================================================
# Episodic Memory: Semantic Retrieval of Past Experiences & Exemplars
# ==============================================================================

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.types import EmbeddingFunction
from pydantic import BaseModel, Field

from learning.feedback import FeedbackManager, init_db
from memory.store import DefaultEmbeddingWrapper

logger = logging.getLogger(__name__)


class Episode(BaseModel):
    """An interaction episode with routing, execution trace, and reward."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    query: str
    response: str
    route: str = "direct"
    tools_used: list[str] = Field(default_factory=list)
    reward: float = 0.0
    user_correction: str | None = None
    similarity_score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class EpisodicMemory:
    """ChromaDB & SQLite dual-backed episodic memory for long-term behavioral adaptation."""

    def __init__(
        self,
        persist_dir: str | Path = "data/chroma",
        sqlite_db_path: str | Path = "data/twin.db",
        collection_name: str = "episodes",
        embedding_function: Any = None,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_db_path = Path(sqlite_db_path)
        self.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)

        self.feedback_manager = FeedbackManager(self.sqlite_db_path)
        self.embed_fn = embedding_function or DefaultEmbeddingWrapper()
        self.collection_name = collection_name

        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def add_episode(
        self,
        query: str,
        response: str,
        route: str = "direct",
        tools_used: list[str] | None = None,
        reward: float = 0.0,
        latency_ms: float = 0.0,
        metadata: dict[str, Any] | None = None,
        episode_id: str | None = None,
    ) -> Episode:
        """Store an interaction episode into ChromaDB and SQLite."""
        ep_id = episode_id or str(uuid.uuid4())
        tools = tools_used or []
        meta = metadata or {}

        # 1. Record in SQLite
        self.feedback_manager.record_interaction(
            query=query,
            response=response,
            route=route,
            tools_used=tools,
            latency_ms=latency_ms,
            metadata=meta,
            interaction_id=ep_id,
        )

        # 2. Store in ChromaDB for semantic retrieval
        # Document text combines query and response for bidirectional matching
        doc_text = f"User: {query.strip()}\nAssistant: {response.strip()}"
        chroma_meta = {
            "episode_id": ep_id,
            "route": route,
            "reward": float(reward),
            "tools_used": ",".join(tools),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "query": query[:500],
            "response": response[:1000],
        }

        self.collection.upsert(
            ids=[ep_id],
            documents=[doc_text],
            metadatas=[chroma_meta],
        )

        logger.info("Indexed episode %s (route=%s, reward=%.1f)", ep_id, route, reward)
        return Episode(
            id=ep_id,
            query=query,
            response=response,
            route=route,
            tools_used=tools,
            reward=reward,
            metadata=meta,
        )

    def update_feedback(
        self,
        episode_id: str,
        rating: int,
        comment: str | None = None,
        corrected_text: str | None = None,
    ) -> None:
        """Record user rating and update Chroma metadata."""
        # 1. Update SQLite and auto-generate preference pairs if corrected
        self.feedback_manager.record_feedback(
            interaction_id=episode_id,
            rating=rating,
            comment=comment,
            corrected_text=corrected_text,
        )

        # 2. Update reward in ChromaDB
        reward_val = float(rating)
        try:
            existing = self.collection.get(ids=[episode_id])
            if existing and existing["ids"]:
                old_meta = existing["metadatas"][0] or {}
                old_meta["reward"] = reward_val
                if corrected_text:
                    old_meta["user_correction"] = corrected_text[:500]
                self.collection.update(
                    ids=[episode_id],
                    metadatas=[old_meta],
                )
        except Exception as e:
            logger.warning("Could not update Chroma metadata for episode %s: %s", episode_id, e)

    def search_similar_episodes(
        self,
        query: str,
        top_k: int = 3,
        min_reward: float | None = None,
    ) -> list[Episode]:
        """Search past episodes semantically, optionally filtering by minimum reward."""
        if self.collection.count() == 0:
            return []

        # Request more if filtering by reward
        fetch_k = min(top_k * 3 if min_reward is not None else top_k, self.collection.count())
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=fetch_k,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            logger.warning("Chroma query failed: %s", e)
            return []

        episodes: list[Episode] = []
        if not results or not results["ids"] or not results["ids"][0]:
            return []

        for ep_id, meta, dist in zip(results["ids"][0], results["metadatas"][0], results["distances"][0]):
            r = float(meta.get("reward", 0.0))
            if min_reward is not None and r < min_reward:
                continue

            similarity = 1.0 - float(dist)
            tools_str = meta.get("tools_used", "")
            tools = [t.strip() for t in tools_str.split(",") if t.strip()]

            episodes.append(
                Episode(
                    id=ep_id,
                    query=meta.get("query", ""),
                    response=meta.get("response", ""),
                    route=meta.get("route", "direct"),
                    tools_used=tools,
                    reward=r,
                    user_correction=meta.get("user_correction"),
                    similarity_score=similarity,
                )
            )
            if len(episodes) >= top_k:
                break

        return episodes

    def get_positive_exemplars(self, query: str, top_k: int = 2) -> list[Episode]:
        """Retrieve highest-reward historical episodes to serve as few-shot style demonstrations."""
        return self.search_similar_episodes(query, top_k=top_k, min_reward=1.0)
