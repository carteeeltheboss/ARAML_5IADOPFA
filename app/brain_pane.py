"""Activity for the current Streamlit session."""

from datetime import datetime

import streamlit as st

from core.events import Event, EventType


def render_brain_pane(events: list[Event]) -> None:
    st.subheader("Activity")
    visible_events = [
        event for event in events
        if event.type not in (EventType.USER_INPUT, EventType.AGENT_THOUGHT)
    ]
    if not visible_events:
        st.caption("No activity yet.")
    for event in reversed(visible_events):
        timestamp = datetime.fromtimestamp(event.timestamp).strftime("%H:%M:%S")
        with st.expander(f"{timestamp}  {event.title}"):
            if isinstance(event.content, (dict, list)):
                st.json(event.content, expanded=False)
            elif event.content:
                st.text(str(event.content))
