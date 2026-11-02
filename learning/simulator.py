# ==============================================================================
# Simulation Environment for Multi-Agent Bandit Policy Evaluation
# Note: Marked SIMULATED per academic integrity guidelines.
# Compares LinUCB, Thompson Sampling, Rule-Based, and Random policies.
# ==============================================================================

from __future__ import annotations

import csv
import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from learning.bandit import DEFAULT_ACTIONS, LinUCBRouter, ThompsonSamplingRouter

logger = logging.getLogger(__name__)


@dataclass
class SyntheticQuery:
    query: str
    intent: str
    optimal_action: str
    metadata: dict[str, Any]


# Synthetic dataset of user inquiries categorized by ground-truth optimal routing arm
SYNTHETIC_TEMPLATES = [
    # Direct intents (conversational / general knowledge / explanations)
    ("What is the difference between supervised and unsupervised learning?", "direct", {}),
    ("Explain the concept of attention mechanisms in transformers.", "direct", {}),
    ("How does gradient descent update parameters in linear regression?", "direct", {}),
    ("Define overfitting and how regularization prevents it.", "direct", {}),
    ("Summarize the main benefits of INT4 quantization.", "direct", {}),
    ("Can you translate 'deep learning architecture' into French?", "direct", {}),
    ("What are the core principles of REST APIs?", "direct", {}),
    ("Explain the bias-variance tradeoff simply.", "direct", {}),
    # RAG intents (document retrieval / notes / EMSI syllabus / personal twin docs)
    ("What are the grading criteria for our 5IADO project in the syllabus?", "rag", {"has_attachment": False}),
    ("Find the section discussing RTX 4070 VRAM allocation in my project notes.", "rag", {"has_attachment": False}),
    ("Search my document for the definition of episodic memory.", "rag", {"has_attachment": False}),
    ("What did Professor Karboub recommend in our meeting notes from last week?", "rag", {"has_attachment": False}),
    ("Retrieve the OCR extracted text from the whiteboard photo in my notes.", "rag", {"has_attachment": True}),
    ("Look up the ChromaDB collection configuration in app.yaml doc.", "rag", {"has_attachment": False}),
    ("Quel est le sujet officiel validé pour notre mémoire EMSI 2026 ?", "rag", {"has_attachment": False}),
    ("Check the bibliography references in my thesis draft document.", "rag", {"has_attachment": False}),
    # Action Plan intents (tool execution / code run / file writing / multi-step chores)
    ("Calculate the memory footprint: 4.7 + 1.2 + 0.5 in python.", "action_plan", {}),
    ("Create a new script 'benchmark.py' and write the timing loop.", "action_plan", {}),
    ("Execute the unit tests in tests/ and save output to test_log.txt.", "action_plan", {}),
    ("List all files in data/workspace/ and compute their total size in bytes.", "action_plan", {}),
    ("Write a python function to compute CER and test it on sample text.", "action_plan", {}),
    ("Draft a project README update and save it as todo_m5.md.", "action_plan", {}),
    ("Run a subprocess to inspect python version and record output.", "action_plan", {}),
    ("Compute 2 to the power of 24 and store result in scratchpad note.", "action_plan", {}),
]


class SimulatedUserEnvironment:
    """Environment returning noisy rewards based on latent intent and chosen action."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)

    def get_reward(self, intent: str, action: str) -> tuple[float, float]:
        """Return (observed_reward, optimal_reward)."""
        noise = float(self.rng.normal(0.0, 0.05))

        # Payoff matrix: rows = intent, cols = action
        # Actions: direct, rag, action_plan
        payoff = {
            "direct": {
                "direct": 1.0,
                "rag": 0.2,       # Latency/overhead penalty
                "action_plan": -0.5  # Unnecessary tool execution overhead
            },
            "rag": {
                "rag": 1.0,
                "direct": -0.8,    # Ungrounded hallucination
                "action_plan": 0.1   # Agent may search, but suboptimal
            },
            "action_plan": {
                "action_plan": 1.0,
                "direct": -1.0,    # Cannot execute tools
                "rag": -0.4        # Read-only retrieval fails task
            },
        }

        optimal_r = 1.0
        base_r = payoff.get(intent, {}).get(action, 0.0)
        observed_r = float(np.clip(base_r + noise, -1.0, 1.0))
        return observed_r, optimal_r


def run_bandit_simulation(
    num_steps: int = 500,
    seed: int = 42,
    out_dir: Path | str = "results",
) -> dict[str, Any]:
    """Simulate learning curves for LinUCB, Thompson Sampling, and Baselines."""
    logger.info("=== Running Bandit RL Router Simulation (T=%d steps) [SIMULATED] ===", num_steps)
    random.seed(seed)
    env = SimulatedUserEnvironment(seed=seed)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Instantiate routers
    linucb = LinUCBRouter(alpha=0.5)
    thompson = ThompsonSamplingRouter(v=0.5, seed=seed)

    # Generate synthetic sequence of T queries
    sequence: list[SyntheticQuery] = []
    for _ in range(num_steps):
        q_text, intent, meta = random.choice(SYNTHETIC_TEMPLATES)
        sequence.append(SyntheticQuery(query=q_text, intent=intent, optimal_action=intent, metadata=meta))

    # Evaluate each policy
    policies = {
        "LinUCB": linucb,
        "ThompsonSampling": thompson,
        "Random": None,
        "RuleBased": None,
    }

    history: dict[str, list[dict[str, Any]]] = {p: [] for p in policies}
    summary: dict[str, Any] = {
        "environment": "SIMULATED",
        "description": "Offline synthetic simulation of user feedback with hidden intent payoff matrix",
        "num_steps": num_steps,
        "seed": seed,
        "policies": {},
    }

    for policy_name, router in policies.items():
        cum_regret = 0.0
        cum_reward = 0.0
        correct_count = 0
        window_size = 100
        first_100_correct = 0
        last_100_correct = 0

        for t, item in enumerate(sequence):
            # Select action
            if policy_name == "LinUCB":
                chosen_arm, _ = router.select_action(item.query, item.metadata)
            elif policy_name == "ThompsonSampling":
                chosen_arm, _ = router.select_action(item.query, item.metadata)
            elif policy_name == "Random":
                chosen_arm = random.choice(DEFAULT_ACTIONS)
            elif policy_name == "RuleBased":
                # Keyword heuristic
                q_low = item.query.lower()
                if any(w in q_low for w in ["calculate", "compute", "execute", "run", "write", "create"]):
                    chosen_arm = "action_plan"
                elif any(w in q_low for w in ["document", "pdf", "syllabus", "note", "cours", "search"]):
                    chosen_arm = "rag"
                else:
                    chosen_arm = "direct"

            # Observe reward
            r_obs, r_opt = env.get_reward(item.intent, chosen_arm)
            regret = r_opt - r_obs
            cum_regret += regret
            cum_reward += r_obs

            is_correct = (chosen_arm == item.optimal_action)
            if is_correct:
                correct_count += 1
            if t < 100 and is_correct:
                first_100_correct += 1
            if t >= num_steps - 100 and is_correct:
                last_100_correct += 1

            # Update learning policy
            if router is not None:
                router.update(item.query, chosen_arm, r_obs, item.metadata)

            history[policy_name].append({
                "step": t + 1,
                "policy": policy_name,
                "intent": item.intent,
                "optimal_action": item.optimal_action,
                "chosen_action": chosen_arm,
                "reward": round(r_obs, 4),
                "regret": round(regret, 4),
                "cumulative_regret": round(cum_regret, 4),
                "cumulative_reward": round(cum_reward, 4),
                "accuracy": round(correct_count / (t + 1), 4),
            })

        summary["policies"][policy_name] = {
            "final_cumulative_regret": round(cum_regret, 2),
            "final_cumulative_reward": round(cum_reward, 2),
            "overall_accuracy_pct": round((correct_count / num_steps) * 100, 2),
            "initial_accuracy_pct (first 100)": round((first_100_correct / 100) * 100, 2),
            "converged_accuracy_pct (last 100)": round((last_100_correct / 100) * 100, 2),
            "avg_reward_per_step": round(cum_reward / num_steps, 4),
        }

    # Save summary JSON
    with open(out_path / "bandit_eval.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save full timeseries CSV
    flat_rows = []
    for p_name, rows in history.items():
        flat_rows.extend(rows)

    with open(out_path / "bandit_eval.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
        writer.writeheader()
        writer.writerows(flat_rows)

    # Save learned LinUCB policy state to data/bandit_policy.json
    linucb.save("data/bandit_policy.json")

    logger.info("Bandit RL simulation complete. LinUCB final accuracy: %.1f%% (Initial: %.1f%% -> Converged: %.1f%%)",
                summary["policies"]["LinUCB"]["overall_accuracy_pct"],
                summary["policies"]["LinUCB"]["initial_accuracy_pct (first 100)"],
                summary["policies"]["LinUCB"]["converged_accuracy_pct (last 100)"])
    return summary
