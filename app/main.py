# ==============================================================================
# Streamlit Main App: Personal Assistant MARL Dual-Window System
# ==============================================================================

from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter

import streamlit as st
from app.brain_pane import render_brain_pane
from app.chat_pane import render_chat_pane
from app.documents import document_store, ingest_document
from app.settings import render_settings_sidebar
from core.events import EventType, default_event_bus
from core.llm import ChatMessage, LlamaServerClient, MockLLM, OllamaClient
from learning.feedback import FeedbackManager

st.set_page_config(
    page_title="Personal Assistant MARL",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_session_state() -> None:
    """Initialize persistent session variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "events" not in st.session_state:
        st.session_state.events = []


def main() -> None:
    init_session_state()
    feedback_path = Path(os.getenv("ARAML_FEEDBACK_DB", "data/twin.db"))

    # Settings Sidebar
    settings = render_settings_sidebar()

    st.title("Personal Assistant MARL")

    # Dual-Window Layout: Left = Brain Trace, Right = Clean Chat
    col_chat, col_brain = st.columns([2, 1], gap="large")

    def send_message(prompt: str) -> None:
        """Process incoming user prompt through event bus and LLM."""
        # 1. Append user message
        st.session_state.messages.append({"role": "user", "content": prompt})

        # 2. Emit user input event
        default_event_bus.emit_step(
            EventType.USER_INPUT,
            source="user",
            title="Message sent",
            content=prompt,
        )

        route_action = settings["route"]
        routing_policy = "user_selected"
        if route_action == "auto":
            route_action = "direct"
            index_file = Path(os.getenv("ARAML_CHROMA_DIR", "data/chroma")) / "chroma.sqlite3"
            if (settings["model"] != "mock-llm (testing)" and index_file.is_file()
                    and document_store().count()):
                from learning.bandit import LinUCBRouter, compute_bandit_reward

                router = LinUCBRouter(actions=["direct", "rag"])
                if feedback_path.exists():
                    for query, route, latency, rating in FeedbackManager(feedback_path).routing_feedback():
                        router.update(query, route, compute_bandit_reward(rating, latency_ms=latency))
                route_action, _ = router.select_action(prompt)
                routing_policy = "linucb"

        default_event_bus.emit_step(
            EventType.ROUTING,
            source="router",
            title={"direct": "Chat", "rag": "Document search", "action_plan": "Workspace task"}[route_action],
            content={"action": route_action, "policy": routing_policy},
        )

        # 5. Call LLM
        model_name = settings["model"]
        if model_name == "mock-llm (testing)":
            llm = MockLLM(canned_response=f"[Mock response] {prompt}")
        elif settings["llama_url"]:
            llm = LlamaServerClient(settings["llama_url"], model_name)
        else:
            llm = OllamaClient(model=model_name, timeout=60)

        chat_history = [ChatMessage(
            role="system",
            content="Answer plainly and directly. Use emojis only if the user asks for them.",
        )] + [
            ChatMessage(role=m["role"], content=m["content"])
            for m in st.session_state.messages if not m.get("error")
        ]

        interaction_id = None
        started = perf_counter()
        tools_used = []
        citations = []
        try:
            if isinstance(llm, OllamaClient) and not llm.check_health():
                raise ConnectionError("Ollama is unavailable. Start the local Ollama service or select the mock model.")
            if route_action == "action_plan" and not isinstance(llm, MockLLM):
                from core.agents.crew import AgentCrew
                from app.workspace import workspace_tools

                crew = AgentCrew(llm, tool_registry=workspace_tools(), max_iterations=1)
                result = crew.execute_task(prompt)
                response_text = result.final_response
                tools_used = [trace.tool_name for trace in result.traces if trace.success and trace.tool_name]
            elif route_action == "rag" and not isinstance(llm, MockLLM):
                store = document_store()
                matches = store.hybrid_search(prompt, top_k=3)
                citations = [match.model_dump(exclude={"full_text"}) for match in matches]
                default_event_bus.emit_step(
                    EventType.RETRIEVAL, "documents", f"Retrieved {len(matches)} chunks", citations
                )
                if matches:
                    grounded_prompt = store.build_rag_prompt(prompt, matches)
                    response_text = llm.chat(
                        [ChatMessage(role="user", content=grounded_prompt)],
                        temperature=settings["temperature"],
                    )
                else:
                    response_text = "I could not find this information in your indexed documents."
            else:
                response_text = llm.chat(chat_history, temperature=settings["temperature"])
            if not isinstance(llm, MockLLM):
                interaction_id = FeedbackManager(feedback_path).record_interaction(
                    prompt, response_text, route=route_action, tools_used=tools_used,
                    latency_ms=(perf_counter() - started) * 1000,
                ).id
        except Exception as e:
            response_text = str(e)
            default_event_bus.emit_step(
                EventType.ERROR,
                source="llm",
                title="Request failed",
                content=str(e),
            )

        # 6. Complete and record assistant response
        st.session_state.messages.append({
            "role": "assistant",
            "content": response_text,
            "citations": citations,
            "interaction_id": interaction_id,
            "error": interaction_id is None and not isinstance(llm, MockLLM),
        })

        if not st.session_state.messages[-1]["error"]:
            default_event_bus.emit_step(
                EventType.RESPONSE_COMPLETE, "assistant", "Reply sent",
                {"mode": route_action},
            )

    def handle_send_message(prompt: str) -> None:
        with default_event_bus.capture() as events:
            send_message(prompt)
        st.session_state.events = (st.session_state.events + events)[-50:]
        st.rerun()

    def handle_ingest(name: str, content: bytes) -> int:
        with default_event_bus.capture() as events:
            result = ingest_document(name, content)
        st.session_state.events = (st.session_state.events + events)[-50:]
        return result

    def handle_feedback(msg_idx: int, feedback_type: str, edit_text: str | None) -> None:
        """Persist user feedback against the response it rates."""
        interaction_id = st.session_state.messages[msg_idx]["interaction_id"]
        FeedbackManager(feedback_path).record_feedback(
            interaction_id,
            rating=1 if feedback_type == "positive" else -1,
            corrected_text=edit_text,
        )
        record = {
            "message_index": msg_idx,
            "type": feedback_type,
            "edit_text": edit_text,
        }
        with default_event_bus.capture() as events:
            default_event_bus.emit_step(EventType.FEEDBACK, "user", "Feedback saved", record)
        st.session_state.events = (st.session_state.events + events)[-50:]

    if feedback_path.exists() and st.sidebar.button("Export preference pairs"):
        output = FeedbackManager(feedback_path).export_dpo_jsonl(feedback_path.with_name("prefs.jsonl"))
        st.sidebar.success(f"Saved to {output}")

    # Render Both Windows
    with col_chat:
        render_chat_pane(
            st.session_state.messages,
            on_send_message=handle_send_message,
            on_feedback=handle_feedback,
            on_ingest=handle_ingest if settings["route"] == "rag" else None,
            placeholder={
                "direct": "Message the assistant",
                "rag": "Ask about your documents",
                "action_plan": "Describe a workspace task",
                "auto": "Ask a question",
            }[settings["route"]],
        )
    with col_brain:
        render_brain_pane(st.session_state.events)


if __name__ == "__main__":
    main()
