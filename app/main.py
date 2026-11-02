# ==============================================================================
# Streamlit Main App: Personal Assistant MARL Dual-Window System
# ==============================================================================

from __future__ import annotations

import streamlit as st
from app.brain_pane import render_brain_pane
from app.chat_pane import render_chat_pane
from app.settings import render_settings_sidebar
from core.events import EventType, default_event_bus
from core.llm import ChatMessage, MockLLM, OllamaClient

st.set_page_config(
    page_title="Personal Assistant MARL",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_session_state() -> None:
    """Initialize persistent session variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "👋 **Hello Karim & Imane!** I am your **Personal Assistant MARL**.\n\n"
                    "I operate entirely locally with privacy preservation, ingest your notes via OCR/RAG, "
                    "coordinate specialized sub-agents, and adapt to your preferences over time.\n\n"
                    "How can I assist you right now?"
                ),
                "citations": [],
            }
        ]

    if "events" not in st.session_state:
        st.session_state.events = list(default_event_bus.get_history())

    if "feedback_records" not in st.session_state:
        st.session_state.feedback_records = []


def main() -> None:
    init_session_state()

    # Settings Sidebar
    settings = render_settings_sidebar()

    # App Header
    st.title("🤖 Personal Assistant MARL — Autonomous AI Twin")
    st.markdown(
        "*EMSI 5IADO-G2* | **Authors:** Karim HANFAOUI & Imane Kafif | **Supervisor:** Mme. Kaoutar Karboub"
    )

    # Dual-Window Layout: Left = Brain Trace, Right = Clean Chat
    col_brain, col_chat = st.columns([1, 1], gap="medium")

    def handle_send_message(prompt: str) -> None:
        """Process incoming user prompt through event bus and LLM."""
        # 1. Append user message
        st.session_state.messages.append({"role": "user", "content": prompt})

        # 2. Emit user input event
        default_event_bus.emit_step(
            EventType.USER_INPUT,
            source="user",
            title=f"Query: {prompt[:50]}...",
            content=prompt,
        )

        # 3. Simulate routing decision (will be learned bandit policy in M5)
        route_action = "direct"
        if any(w in prompt.lower() for w in ["search", "find", "note", "read", "document", "pdf"]):
            route_action = "rag"
        elif any(w in prompt.lower() for w in ["calculate", "code", "run", "execute", "task"]):
            route_action = "action_plan"

        default_event_bus.emit_step(
            EventType.ROUTING,
            source="router",
            title=f"Coordination Route: {route_action.upper()}",
            content={"action": route_action, "policy": "initial_heuristic"},
        )

        # 4. Agent thought
        default_event_bus.emit_step(
            EventType.AGENT_THOUGHT,
            source="planner",
            title="Formulating response strategy",
            content=f"Selected route '{route_action}'. Synthesizing aligned answer.",
        )

        # 5. Call LLM
        model_name = settings["model"]
        if "mock" in model_name.lower():
            llm = MockLLM(canned_response=f"[Mock Response to: '{prompt}'] Grounded in local twin memory.")
        else:
            llm = OllamaClient(model=model_name, timeout=60)

        chat_history = [
            ChatMessage(role=m["role"], content=m["content"])
            for m in st.session_state.messages
        ]

        try:
            if isinstance(llm, MockLLM) or not llm.check_health():
                # Graceful offline mock response if Ollama is not running
                if not isinstance(llm, MockLLM):
                    default_event_bus.emit_step(
                        EventType.ERROR,
                        source="llm",
                        title="Ollama unavailable — falling back to mock",
                        content="Local Ollama daemon is offline. Answering via fallback generator.",
                    )
                response_text = f"🤖 [Local Response]: I processed your request (`{prompt}`) through the `{route_action}` pipeline."
            else:
                response_text = llm.chat(chat_history, temperature=settings["temperature"])
        except Exception as e:
            response_text = f"⚠️ LLM Error: {e}"
            default_event_bus.emit_step(
                EventType.ERROR,
                source="llm",
                title="LLM Invocation Failed",
                content=str(e),
            )

        # 6. Complete and record assistant response
        st.session_state.messages.append({
            "role": "assistant",
            "content": response_text,
            "citations": [],
        })

        default_event_bus.emit_step(
            EventType.RESPONSE_COMPLETE,
            source="assistant",
            title="Generated final answer",
            content={"length": len(response_text), "route": route_action},
        )

        # Sync events
        st.session_state.events = list(default_event_bus.get_history())
        st.rerun()

    def handle_feedback(msg_idx: int, feedback_type: str, edit_text: str | None) -> None:
        """Record user preference feedback into event bus and session state."""
        record = {
            "message_index": msg_idx,
            "type": feedback_type,
            "edit_text": edit_text,
        }
        st.session_state.feedback_records.append(record)
        default_event_bus.emit_step(
            EventType.FEEDBACK,
            source="user",
            title=f"Feedback: {feedback_type.upper()}",
            content=record,
        )
        st.session_state.events = list(default_event_bus.get_history())

    # Render Both Windows
    with col_brain:
        render_brain_pane(st.session_state.events)

    with col_chat:
        render_chat_pane(
            st.session_state.messages,
            on_send_message=handle_send_message,
            on_feedback=handle_feedback,
        )


if __name__ == "__main__":
    main()
