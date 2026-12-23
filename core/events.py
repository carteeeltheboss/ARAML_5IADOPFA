# ==============================================================================
# Typed Event Bus for Personal Assistant MARL
# Emits real-time execution steps, agent reasoning, and tool calls for UI display
# ==============================================================================

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from typing import Any, Callable
from pydantic import BaseModel, Field


class EventType(str, Enum):
    USER_INPUT = "user_input"
    ROUTING = "routing"
    INGESTION = "ingestion"
    RETRIEVAL = "retrieval"
    AGENT_THOUGHT = "agent_thought"
    PLAN = "plan"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    RESPONSE_CHUNK = "response_chunk"
    RESPONSE_COMPLETE = "response_complete"
    FEEDBACK = "feedback"
    ERROR = "error"


class Event(BaseModel):
    """Structured event model emitted across the multi-agent system."""
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = Field(default_factory=time.time)
    type: EventType
    source: str = Field(description="Emitter identifier (e.g. 'router', 'planner', 'executor')")
    title: str = Field(description="Short human-readable summary of the step")
    content: Any = Field(default=None, description="Detailed payload, text or dictionary")
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_log_string(self) -> str:
        """Formatted string for terminal/console logs."""
        t_str = time.strftime("%H:%M:%S", time.localtime(self.timestamp))
        return f"[{t_str}] [{self.source.upper()}] {self.title}"


class EventBus:
    """Thread-safe, observable event bus for agent-trace capture."""

    def __init__(self) -> None:
        self._subscribers: list[Callable[[Event], None]] = []
        self._history: list[Event] = []
        self._capture: ContextVar[list[Event] | None] = ContextVar("event_capture", default=None)

    @contextmanager
    def capture(self):
        """Collect events emitted by the current request without sharing their history."""
        events: list[Event] = []
        token = self._capture.set(events)
        try:
            yield events
        finally:
            self._capture.reset(token)

    def subscribe(self, callback: Callable[[Event], None]) -> None:
        """Register a listener callback receiving every emitted event."""
        if callback not in self._subscribers:
            self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[Event], None]) -> None:
        """Unregister a listener callback."""
        if callback in self._subscribers:
            self._subscribers.remove(callback)

    def emit(self, event: Event) -> None:
        """Broadcast an event to all subscribers and append to internal history."""
        capture = self._capture.get()
        if capture is None:
            self._history.append(event)
        else:
            capture.append(event)
        for subscriber in self._subscribers:
            try:
                subscriber(event)
            except Exception:
                # Event dispatch should never crash the core execution loop
                pass

    def emit_step(
        self,
        event_type: EventType,
        source: str,
        title: str,
        content: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> Event:
        """Convenience method to construct and emit an Event in one call."""
        event = Event(
            type=event_type,
            source=source,
            title=title,
            content=content,
            metadata=metadata or {},
        )
        self.emit(event)
        return event

    def get_history(self, filter_type: EventType | None = None) -> list[Event]:
        """Return the collected event history, optionally filtered by type."""
        if filter_type is None:
            return list(self._history)
        return [e for e in self._history if e.type == filter_type]

    def clear(self) -> None:
        """Reset the internal event history."""
        self._history.clear()


# Default global instance for process-wide tracing
default_event_bus = EventBus()
