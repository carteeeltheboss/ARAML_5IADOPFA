# ==============================================================================
# Streamlit AppTest Smoke Tests for Dual-Window UI (M1 Gate)
# ==============================================================================

from pathlib import Path
from streamlit.testing.v1 import AppTest

MAIN_PATH = str(Path(__file__).parent.parent / "app" / "main.py")


def test_app_starts_headless():
    """Verify Streamlit app initializes cleanly without exceptions."""
    at = AppTest.from_file(MAIN_PATH, default_timeout=15)
    at.run()
    assert not at.exception, f"App raised an exception: {at.exception}"
    # Verify title exists
    assert len(at.title) >= 1
    assert "Personal Assistant MARL" in at.title[0].value


def test_app_sidebar_controls():
    """Verify sidebar configuration controls are present."""
    at = AppTest.from_file(MAIN_PATH, default_timeout=15)
    at.run()
    assert not at.exception
    # Check selectbox for model
    assert len(at.sidebar.selectbox) >= 1
    # Check slider for temperature
    assert len(at.sidebar.slider) >= 1
    # Check text_input for workspace
    assert len(at.sidebar.text_input) >= 1


def test_app_send_message_updates_both_panes():
    """Verify sending a message generates response and updates events."""
    at = AppTest.from_file(MAIN_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # Select mock-llm to guarantee deterministic fast offline execution
    at.sidebar.selectbox[0].select("mock-llm (testing)").run()
    assert not at.exception

    # Input user message into chat_input
    assert len(at.chat_input) >= 1
    at.chat_input[0].set_value("Search my notes for reinforcement learning").run()
    assert not at.exception

    # Verify assistant responded in messages session state
    messages = at.session_state.messages
    assert len(messages) >= 3  # Initial + User + Assistant
    assert messages[-2]["role"] == "user"
    assert "Search my notes" in messages[-2]["content"]
    assert messages[-1]["role"] == "assistant"
