# ==============================================================================
# Unit Tests: M4 Memory & Personalization Layer
# ==============================================================================

import json
from pathlib import Path
import pytest

from core.style import StyleAdapter, StyleProfile, DEFAULT_IMMUTABLE_PERSONA
from learning.feedback import FeedbackManager, init_db, PreferencePair
from memory.episodes import EpisodicMemory, Episode


def test_sqlite_init_and_idempotency(tmp_path: Path):
    """Verify twin.db creates tables idempotently without error."""
    db_file = tmp_path / "twin.db"
    conn = init_db(db_file)
    assert db_file.exists()

    # Re-run init_db (idempotency check)
    conn2 = init_db(db_file)
    cursor = conn2.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = {row[0] for row in cursor.fetchall()}
    assert "interactions" in tables
    assert "feedback" in tables
    assert "preference_pairs" in tables


def test_record_interaction_and_feedback(tmp_path: Path):
    """Verify recording interactions and feedback."""
    db_file = tmp_path / "twin.db"
    mgr = FeedbackManager(db_file)

    inter = mgr.record_interaction(
        query="What is LinUCB?",
        response="LinUCB is a contextual bandit algorithm.",
        route="direct",
        latency_ms=12.5,
    )
    assert inter.id is not None
    assert inter.route == "direct"

    # Add positive feedback
    fb = mgr.record_feedback(
        interaction_id=inter.id,
        rating=1,
        comment="Good answer",
    )
    assert fb.rating == 1

    stats = mgr.get_stats()
    assert stats["total_interactions"] == 1
    assert stats["total_feedback"] == 1
    assert stats["positive_feedback"] == 1
    assert stats["negative_feedback"] == 0


def test_user_correction_auto_generates_preference_pair(tmp_path: Path):
    """Verify negative feedback with correction automatically creates a DPO preference pair."""
    db_file = tmp_path / "twin.db"
    mgr = FeedbackManager(db_file)

    inter = mgr.record_interaction(
        query="Run test suite",
        response="To run the test suite, you may consider opening terminal and typing pytest.",
        route="direct",
    )

    # User gives -1 rating and provides direct correction
    mgr.record_feedback(
        interaction_id=inter.id,
        rating=-1,
        comment="Too verbose",
        corrected_text="pytest -q",
    )

    pairs = mgr.get_preference_pairs()
    assert len(pairs) == 1
    pair = pairs[0]
    assert pair.prompt == "Run test suite"
    assert pair.chosen == "pytest -q"
    assert pair.rejected == "To run the test suite, you may consider opening terminal and typing pytest."
    assert pair.source == "user_edit"


def test_export_dpo_jsonl(tmp_path: Path):
    """Verify exporting preference pairs to HuggingFace TRL DPO format."""
    db_file = tmp_path / "twin.db"
    mgr = FeedbackManager(db_file)

    mgr.add_preference_pair(
        prompt="Explain VRAM budget",
        chosen="RTX 4070 has 8GB VRAM: Qwen2.5-7B INT4 uses ~4.7GB, leaving ~3.3GB free.",
        rejected="VRAM is video memory that is on graphics cards and you need a lot of it for models.",
        source="curated",
    )

    out_file = tmp_path / "prefs.jsonl"
    exported = mgr.export_dpo_jsonl(out_file)
    assert exported.exists()

    with open(exported, "r", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f]

    assert len(lines) == 1
    assert lines[0]["prompt"] == "Explain VRAM budget"
    assert "RTX 4070" in lines[0]["chosen"]
    assert "video memory" in lines[0]["rejected"]


def test_episodic_memory_chroma_and_sqlite(tmp_path: Path):
    """Verify indexing and semantic retrieval in EpisodicMemory."""
    chroma_dir = tmp_path / "chroma"
    sqlite_file = tmp_path / "twin.db"

    memory = EpisodicMemory(
        persist_dir=chroma_dir,
        sqlite_db_path=sqlite_file,
        collection_name="test_episodes",
    )

    # Add 2 episodes
    ep1 = memory.add_episode(
        query="How to configure Ollama port?",
        response="Set OLLAMA_HOST=http://localhost:11434 in environment.",
        route="direct",
        reward=1.0,
    )
    ep2 = memory.add_episode(
        query="What is the Docker compose command?",
        response="Run docker compose up -d to start the stack.",
        route="direct",
        reward=-1.0,
    )

    # Search similar
    results = memory.search_similar_episodes("Ollama network configuration", top_k=2)
    assert len(results) >= 1
    assert results[0].id == ep1.id
    assert "OLLAMA_HOST" in results[0].response

    # Filter by minimum reward (only positive exemplars)
    positives = memory.search_similar_episodes("Docker command", top_k=2, min_reward=0.5)
    # ep2 had reward -1.0 so it should not be returned as positive
    for p in positives:
        assert p.reward >= 0.5


def test_positive_exemplars_retrieval(tmp_path: Path):
    """Verify get_positive_exemplars retrieves high-reward episodes."""
    memory = EpisodicMemory(
        persist_dir=tmp_path / "chroma",
        sqlite_db_path=tmp_path / "twin.db",
        collection_name="exemplars_test",
    )

    memory.add_episode(
        query="Summarize project goal",
        response="Personal Assistant MARL is a local-first digital twin.",
        reward=1.0,
    )
    memory.add_episode(
        query="Unrelated question",
        response="Irrelevant answer.",
        reward=-1.0,
    )

    exemplars = memory.get_positive_exemplars("project goal summary", top_k=1)
    assert len(exemplars) == 1
    assert exemplars[0].reward == 1.0
    assert "Personal Assistant MARL" in exemplars[0].response


def test_style_adapter_prompt_composition():
    """Verify system prompt composition with persona, directives, and few-shot exemplars."""
    adapter = StyleAdapter()
    profile = StyleProfile(conciseness="high", tone="technical", include_code_examples=True)

    exemplar = Episode(
        query="Check GPU VRAM",
        response="Run `nvidia-smi`.",
        reward=1.0,
    )

    prompt = adapter.build_system_prompt(
        base_instructions="Always cite sources.",
        profile_override=profile,
        exemplars=[exemplar],
    )

    assert "IMMUTABLE DIGITAL TWIN IDENTITY" in prompt
    assert "Karim HANFAOUI" in prompt
    assert "STYLE & COMMUNICATION DIRECTIVES" in prompt
    assert "HIGH" in prompt
    assert "GROUNDED EXEMPLARS" in prompt
    assert "Check GPU VRAM" in prompt
    assert "Run `nvidia-smi`" in prompt


def test_style_adapter_inference_from_preferences():
    """Verify adaptive inference of conciseness from user preference pairs."""
    adapter = StyleAdapter()

    pairs = [
        PreferencePair(
            prompt="How to test?",
            chosen="`pytest -q`",  # 11 chars
            rejected="You can run tests using the python pytest library by typing pytest -q in your shell.",  # 83 chars
        ),
        PreferencePair(
            prompt="How to build?",
            chosen="`make build`",
            rejected="Execute the command make build to trigger docker compose compilation.",
        ),
    ]

    inferred_profile = adapter.infer_profile_from_preferences(pairs)
    assert inferred_profile.conciseness == "high"
