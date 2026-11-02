# ==============================================================================
# Streamlit Chat Pane (Right Window: Clean User Interaction & Feedback)
# ==============================================================================

from __future__ import annotations

from typing import Any, Callable
import streamlit as st
from core.events import EventType, default_event_bus


def render_chat_pane(
    messages: list[dict[str, Any]],
    on_send_message: Callable[[str], None],
    on_feedback: Callable[[int, str, str | None], None],
) -> None:
    """Render distraction-free chat interface with citation display and feedback controls."""
    st.subheader("💬 Chat with Personal Digital Twin")
    st.caption("Private local assistant grounded in your notes and personal style")

    # File uploader for instant memory ingestion
    uploaded_files = st.file_uploader(
        "Drop notes, PDFs, or photos of handwriting to ingest into memory",
        type=["pdf", "txt", "md", "docx", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key="chat_file_uploader",
    )
    if uploaded_files:
        st.success(f"{len(uploaded_files)} document(s) uploaded and queued for vector memory ingestion.")
        for f in uploaded_files:
            default_event_bus.emit_step(
                EventType.INGESTION,
                "uploader",
                f"Queued file: {f.name}",
                {"filename": f.name, "size": f.size},
            )

    st.divider()

    # Chat history display
    for idx, msg in enumerate(messages):
        role = msg["role"]
        content = msg["content"]
        avatar = "👤" if role == "user" else "🤖"

        with st.chat_message(role, avatar=avatar):
            st.markdown(content)

            # Display citations if present
            citations = msg.get("citations", [])
            if citations:
                with st.expander("📚 Memory Citations & Sources"):
                    for c in citations:
                        source = c.get("source", "Unknown")
                        score = c.get("score", 0.0)
                        st.markdown(f"- **{source}** (Relevance: `{score:.2f}`): *\"{c.get('snippet', '')}\"*")

            # Feedback buttons for assistant answers
            if role == "assistant":
                col_f1, col_f2, col_f3 = st.columns([1, 1, 8])
                with col_f1:
                    if st.button("👍", key=f"thumbs_up_{idx}"):
                        on_feedback(idx, "positive", None)
                        st.toast("Feedback recorded: +1 (Positive)")
                with col_f2:
                    if st.button("👎", key=f"thumbs_down_{idx}"):
                        on_feedback(idx, "negative", None)
                        st.toast("Feedback recorded: -1 (Negative)")

    # Chat input box
    user_prompt = st.chat_input("Ask a question, request a task, or query your ingested notes...")
    if user_prompt:
        on_send_message(user_prompt)
