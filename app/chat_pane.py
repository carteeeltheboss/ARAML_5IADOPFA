# ==============================================================================
# Streamlit Chat Pane (Right Window: Clean User Interaction & Feedback)
# ==============================================================================

from __future__ import annotations

from typing import Any, Callable
import streamlit as st


def render_chat_pane(
    messages: list[dict[str, Any]],
    on_send_message: Callable[[str], None],
    on_feedback: Callable[[int, str, str | None], None],
    on_ingest: Callable[[str, bytes], int] | None = None,
    placeholder: str = "Message the assistant",
) -> None:
    """Render distraction-free chat interface with citation display and feedback controls."""
    if on_ingest:
        uploaded_files = st.file_uploader(
            "Documents to index", type=["pdf", "txt", "md", "docx", "png", "jpg", "jpeg"],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button("Index documents"):
            for document in uploaded_files:
                try:
                    count = on_ingest(document.name, document.getvalue())
                    if count:
                        st.success(f"{document.name}: indexed {count} chunks")
                    else:
                        st.warning(f"{document.name}: no text found")
                except Exception as exc:
                    st.error(f"{document.name}: {exc}")

    # Chat history display
    for idx, msg in enumerate(messages):
        role = msg["role"]
        content = msg["content"]
        avatar = ":material/person:" if role == "user" else ":material/chat_bubble_outline:"

        with st.chat_message(role, avatar=avatar):
            if msg.get("error"):
                st.error(content)
            else:
                st.markdown(content)

            # Display citations if present
            citations = msg.get("citations", [])
            if citations:
                with st.expander("Sources"):
                    for c in citations:
                        source = c.get("source", "Unknown")
                        score = c.get("score", 0.0)
                        page = c.get("page", 1)
                        st.text(f"{source}, page {page} (relevance {score:.2f})")
                        st.text(c.get("snippet", ""))

            # Feedback buttons for assistant answers
            if role == "assistant" and msg.get("interaction_id"):
                with st.expander("Feedback"):
                    if st.button("Helpful", key=f"thumbs_up_{idx}"):
                        on_feedback(idx, "positive", None)
                        st.toast("Feedback saved")
                    if st.button("Not helpful", key=f"thumbs_down_{idx}"):
                        on_feedback(idx, "negative", None)
                        st.toast("Feedback saved")
                    with st.form(key=f"correction_{idx}", clear_on_submit=True):
                        correction = st.text_area("Your correction")
                        if st.form_submit_button("Save correction") and correction.strip():
                            on_feedback(idx, "negative", correction.strip())
                            st.toast("Correction saved")

    # Chat input box
    user_prompt = st.chat_input(placeholder)
    if user_prompt:
        on_send_message(user_prompt)
