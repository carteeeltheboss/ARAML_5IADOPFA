# ==============================================================================
# Unit Tests: M1 Core LLM & Event Bus
# ==============================================================================

import json
from core.events import Event, EventBus, EventType
from core.llm import ChatMessage, MockLLM, OllamaClient


def test_event_creation_and_to_log_string():
    """Verify Event models generate IDs, timestamps, and log formatting."""
    event = Event(
        type=EventType.USER_INPUT,
        source="user",
        title="User sent message",
        content="Hello digital twin",
    )
    assert event.event_id is not None
    assert event.timestamp > 0
    assert event.type == EventType.USER_INPUT
    log_str = event.to_log_string()
    assert "[USER]" in log_str
    assert "User sent message" in log_str


def test_event_bus_pub_sub_and_filtering():
    """Verify EventBus subscriber dispatch and history filtering."""
    bus = EventBus()
    received = []

    def on_event(e: Event):
        received.append(e)

    bus.subscribe(on_event)

    e1 = bus.emit_step(EventType.ROUTING, "router", "Route selected: RAG", {"action": "rag"})
    e2 = bus.emit_step(EventType.TOOL_CALL, "executor", "Running python sandbox")

    assert len(received) == 2
    assert received[0].event_id == e1.event_id
    assert received[1].event_id == e2.event_id

    # Filtered history
    routing_events = bus.get_history(EventType.ROUTING)
    assert len(routing_events) == 1
    assert routing_events[0].title == "Route selected: RAG"

    bus.clear()
    assert len(bus.get_history()) == 0


def test_mock_llm_chat_and_stream():
    """Verify MockLLM returns deterministic responses, handles JSON, and streams."""
    llm = MockLLM(canned_response="Hello Karim")
    msgs = [ChatMessage(role="user", content="Ping")]

    # Plain text chat
    resp = llm.chat(msgs)
    assert resp == "Hello Karim"

    # JSON mode chat
    json_resp = llm.chat(msgs, json_mode=True)
    parsed = json.loads(json_resp)
    assert parsed["status"] == "success"
    assert parsed["message"] == "Hello Karim"

    # Streaming
    streamed_chunks = list(llm.stream_chat(msgs))
    assert "".join(streamed_chunks) == "Hello Karim"

    # Embedding
    embeddings = llm.embed(["Hello", "World"])
    assert len(embeddings) == 2
    assert len(embeddings[0]) == 384


def test_ollama_client_initialization_and_offline_handling():
    """Verify OllamaClient fallback and healthcheck when offline."""
    # Point to an unused local port
    client = OllamaClient(base_url="http://localhost:59999", timeout=1, max_retries=1)
    assert client.check_health() is False
    assert client.list_models() == []
