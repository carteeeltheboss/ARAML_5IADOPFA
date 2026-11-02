# ==============================================================================
# Researcher Agent: Memory & Knowledge Discovery Specialist
# ==============================================================================

from __future__ import annotations

import logging
from core.events import EventType, default_event_bus
from memory.store import Citation, KnowledgeStore

logger = logging.getLogger(__name__)


class ResearcherAgent:
    """Specialized agent exploring local notes, documents, and memory vectors."""

    def __init__(self, store: KnowledgeStore | None = None) -> None:
        self.store = store or KnowledgeStore()

    def search_knowledge(self, query: str, top_k: int = 5) -> list[Citation]:
        """Perform grounded hybrid search over episodic knowledge memory."""
        default_event_bus.emit_step(
            EventType.RETRIEVAL,
            source="researcher",
            title=f"Searching memory for: '{query[:50]}...'",
            content={"query": query, "top_k": top_k},
        )

        citations = self.store.hybrid_search(query, top_k=top_k)

        default_event_bus.emit_step(
            EventType.RETRIEVAL,
            source="researcher",
            title=f"Retrieved {len(citations)} citation(s)",
            content=[c.model_dump() for c in citations],
        )
        return citations
