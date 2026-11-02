# ==============================================================================
# Unit Tests: M5 Contextual Bandit Router & Multi-Agent RL Policy
# ==============================================================================

from pathlib import Path
import numpy as np
import pytest

from learning.bandit import (
    FeatureExtractor,
    LinUCBRouter,
    ThompsonSamplingRouter,
    compute_bandit_reward,
    FEATURE_DIM,
)
from learning.simulator import run_bandit_simulation


def test_feature_extractor_dimension_and_bounds():
    """Verify feature extractor yields 8-dimensional vector bounded in [0, 1]."""
    fe = FeatureExtractor(dim=FEATURE_DIM)

    # Basic query
    x1 = fe.extract("What is the RTX 4070 VRAM allocation?")
    assert x1.shape == (8,)
    assert np.all(x1 >= 0.0)
    assert np.all(x1 <= 1.0)
    assert x1[0] == 1.0  # Bias intercept
    assert x1[2] == 1.0  # Question word "what"

    # Action / Code query
    x2 = fe.extract("Run python script benchmark.py and execute test suite.")
    assert x2[4] > 0.0   # Action keyword "run", "execute"
    assert x2[5] == 1.0  # File extension ".py"

    # Attached file metadata
    x3 = fe.extract("Process this file", metadata={"has_attachment": True})
    assert x3[7] == 1.0


def test_linucb_initialization_and_prediction():
    """Verify LinUCB computes UCB scores and selects arms."""
    router = LinUCBRouter(alpha=0.5)
    assert router.actions == ["direct", "rag", "action_plan"]

    # Initial state
    chosen, scores = router.select_action("Hello there")
    assert chosen in router.actions
    assert len(scores) == 3

    # Update with reward
    router.update("Hello there", chosen, reward=1.0)
    assert router.pull_counts[chosen] == 1
    assert router.total_pulls == 1

    # Check updated score
    _, scores_updated = router.select_action("Hello there")
    assert scores_updated[chosen].pull_count == 1
    assert scores_updated[chosen].expected_reward > 0.0


def test_linucb_save_and_load(tmp_path: Path):
    """Verify LinUCB serialization and deserialization."""
    policy_file = tmp_path / "policy.json"
    router1 = LinUCBRouter(alpha=0.8)

    # Train a few updates
    router1.update("Calculate 2+2", "action_plan", reward=1.0)
    router1.update("What is RAG?", "rag", reward=0.9)
    router1.save(policy_file)
    assert policy_file.exists()

    # Load in new router
    router2 = LinUCBRouter()
    router2.load(policy_file)
    assert router2.alpha == 0.8
    assert router2.total_pulls == 2
    assert router2.pull_counts["action_plan"] == 1
    assert router2.pull_counts["rag"] == 1

    np.testing.assert_allclose(router1.A["action_plan"], router2.A["action_plan"])
    np.testing.assert_allclose(router1.b["action_plan"], router2.b["action_plan"])


def test_thompson_sampling_action_selection():
    """Verify Thompson Sampling samples valid actions and updates parameters."""
    ts = ThompsonSamplingRouter(v=0.5, seed=123)
    chosen, scores = ts.select_action("Summarize the syllabus note")
    assert chosen in ts.actions
    assert len(scores) == 3

    ts.update("Summarize the syllabus note", chosen, reward=1.0)
    assert ts.pull_counts[chosen] == 1


def test_compute_bandit_reward_formula():
    """Verify unified reward function behavior."""
    # Perfect thumbs up, low latency
    r1 = compute_bandit_reward(user_rating=1, task_success=True, latency_ms=50.0)
    assert 0.9 <= r1 <= 1.0

    # Failed task overrides rating
    r2 = compute_bandit_reward(user_rating=1, task_success=False)
    assert r2 == -1.0

    # Negative feedback with latency
    r3 = compute_bandit_reward(user_rating=-1, task_success=True, latency_ms=1000.0)
    assert r3 == -1.0  # clipped at -1.0


def test_bandit_simulation_learning_convergence(tmp_path: Path):
    """Verify LinUCB achieves lower regret than Random policy in simulation."""
    summary = run_bandit_simulation(num_steps=200, seed=42, out_dir=tmp_path)

    linucb_regret = summary["policies"]["LinUCB"]["final_cumulative_regret"]
    random_regret = summary["policies"]["Random"]["final_cumulative_regret"]
    linucb_acc = summary["policies"]["LinUCB"]["overall_accuracy_pct"]
    random_acc = summary["policies"]["Random"]["overall_accuracy_pct"]

    # LinUCB must learn and outperform pure random guessing
    assert linucb_regret < random_regret
    assert linucb_acc > random_acc

    # Check generated files
    assert (tmp_path / "bandit_eval.json").exists()
    assert (tmp_path / "bandit_eval.csv").exists()
