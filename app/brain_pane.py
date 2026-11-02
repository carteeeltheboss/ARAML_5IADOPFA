# ==============================================================================
# Streamlit Brain Pane (Left Window: Agent Trace & Reasoning Telemetry)
# ==============================================================================

from __future__ import annotations

import streamlit as st
from core.events import Event, EventType


def get_icon_for_event(event_type: EventType) -> str:
    icons = {
        EventType.USER_INPUT: "👤",
        EventType.ROUTING: "🔀",
        EventType.INGESTION: "📥",
        EventType.RETRIEVAL: "🔍",
        EventType.AGENT_THOUGHT: "🧠",
        EventType.PLAN: "📋",
        EventType.TOOL_CALL: "🛠️",
        EventType.TOOL_RESULT: "⚡",
        EventType.RESPONSE_CHUNK: "💬",
        EventType.RESPONSE_COMPLETE: "✅",
        EventType.FEEDBACK: "👍",
        EventType.ERROR: "🚨",
    }
    return icons.get(event_type, "ℹ️")


def render_brain_pane(events: list[Event]) -> None:
    """Render real-time execution trace, router actions, and reasoning steps."""
    st.subheader("🧠 Agent Brain & Execution Trace")
    st.caption("Live internal state, multi-agent coordination, and memory retrieval telemetry")

    if not events:
        st.info("No active execution trace. Send a message to watch the multi-agent system reason.")
        return

    # Metrics row
    col1, col2, col3 = st.columns(3)
    routing_events = [e for e in events if e.type == EventType.ROUTING]
    retrieval_events = [e for e in events if e.type == EventType.RETRIEVAL]
    tool_events = [e for e in events if e.type in (EventType.TOOL_CALL, EventType.TOOL_RESULT)]

    with col1:
        st.metric("Route Action", routing_events[-1].content.get("action", "none") if routing_events and isinstance(routing_events[-1].content, dict) else "Direct")
    with col2:
        st.metric("Retrieved Chunks", len(retrieval_events))
    with col3:
        st.metric("Tool Executions", len(tool_events))

    st.divider()

    # Chronological Event Timeline
    for idx, event in enumerate(reversed(events)):
        icon = get_icon_for_event(event.type)
        with st.expander(f"{icon} [{event.source.upper()}] {event.title}", expanded=(idx == 0)):
            st.caption(f"Event ID: `{event.event_id[:8]}` | Time: {event.timestamp:.2f}")

            if event.content:
                if isinstance(event.content, (dict, list)):
                    st.json(event.content)
                else:
                    st.code(str(event.content), language="markdown")

            if event.metadata:
                st.caption("Metadata:")
                st.write(event.metadata)
