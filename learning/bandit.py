# ==============================================================================
# Contextual Bandit Routing Policy (LinUCB & Thompson Sampling)
# Real Multi-Agent RL: Learned Coordination over {direct, rag, action_plan}
# ==============================================================================

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

DEFAULT_ACTIONS = ["direct", "rag", "action_plan"]
FEATURE_DIM = 8


class BanditActionInfo(BaseModel):
    """Detailed score breakdown for a single routing action."""
    action: str
    expected_reward: float
    confidence_bound: float = 0.0
    total_score: float
    pull_count: int = 0


class FeatureExtractor:
    """Extracts an 8-dimensional normalized context vector x in [0, 1]^8 from query and metadata."""

    def __init__(self, dim: int = FEATURE_DIM) -> None:
        self.dim = dim
        self.question_pattern = re.compile(
            r"\b(what|how|why|who|where|when|which|quel|quelle|quels|quelles|comment|pourquoi|qui|est-ce)\b|\?",
            re.IGNORECASE,
        )
        self.rag_keywords = {
            "document", "doc", "pdf", "file", "note", "cours", "emsi", "rapport", "resume",
            "search", "lookup", "retrieve", "knowledge", "find", "chercher", "trouver", "mémoire",
        }
        self.action_keywords = {
            "run", "execute", "calculate", "compute", "write", "save", "create", "script",
            "code", "python", "test", "build", "sandbox", "calculer", "exécuter", "écrire", "lister",
        }
        self.extensions = {".py", ".pdf", ".txt", ".md", ".docx", ".json", ".csv"}
        self.multistep_keywords = {"and", "then", "after", "next", "ensuite", "puis", "après", "step"}

    def extract(self, query: str, metadata: dict[str, Any] | None = None) -> np.ndarray:
        """Extract normalized feature vector x in R^8."""
        q_lower = query.lower()
        words = set(re.findall(r"\w+", q_lower))
        meta = metadata or {}

        # 1. Bias intercept (always 1.0)
        f0 = 1.0

        # 2. Query length normalized: min(len / 200, 1.0)
        f1 = min(len(query) / 200.0, 1.0)

        # 3. Question indicator
        f2 = 1.0 if bool(self.question_pattern.search(q_lower)) else 0.0

        # 4. RAG keywords density
        rag_hits = len(words.intersection(self.rag_keywords))
        f3 = min(rag_hits / 3.0, 1.0)

        # 5. Action / Coding keywords density
        action_hits = len(words.intersection(self.action_keywords))
        f4 = min(action_hits / 3.0, 1.0)

        # 6. File extensions indicator
        has_ext = any(ext in q_lower for ext in self.extensions)
        f5 = 1.0 if has_ext else 0.0

        # 7. Multi-step indicator
        multistep_hits = len(words.intersection(self.multistep_keywords))
        f6 = min(multistep_hits / 2.0, 1.0)

        # 8. Attachment or explicit context flag
        f7 = 1.0 if (meta.get("has_attachment") or meta.get("file_present")) else 0.0

        feat = np.array([f0, f1, f2, f3, f4, f5, f6, f7], dtype=np.float64)
        return feat


class LinUCBRouter:
    """Disjoint Linear Upper Confidence Bound (LinUCB) contextual bandit."""

    def __init__(
        self,
        actions: list[str] | None = None,
        alpha: float = 0.5,
        feature_dim: int = FEATURE_DIM,
    ) -> None:
        self.actions = actions or DEFAULT_ACTIONS.copy()
        self.alpha = float(alpha)
        self.d = feature_dim
        self.feature_extractor = FeatureExtractor(dim=self.d)

        # Initialize ridge regression statistics for each action arm
        # A_a = I_d, b_a = 0_d
        self.A: dict[str, np.ndarray] = {a: np.eye(self.d, dtype=np.float64) for a in self.actions}
        self.b: dict[str, np.ndarray] = {a: np.zeros(self.d, dtype=np.float64) for a in self.actions}
        self.pull_counts: dict[str, int] = {a: 0 for a in self.actions}
        self.total_pulls: int = 0

    def get_action_scores(self, x: np.ndarray) -> dict[str, BanditActionInfo]:
        """Compute expected reward and UCB score for all arms given context x."""
        scores: dict[str, BanditActionInfo] = {}

        for a in self.actions:
            A_inv = np.linalg.inv(self.A[a])
            theta_hat = A_inv @ self.b[a]
            expected_r = float(theta_hat @ x)

            # Confidence radius = alpha * sqrt(x^T A_inv x)
            variance = float(x @ A_inv @ x)
            confidence_bound = self.alpha * math.sqrt(max(variance, 0.0))
            ucb_score = expected_r + confidence_bound

            scores[a] = BanditActionInfo(
                action=a,
                expected_reward=round(expected_r, 4),
                confidence_bound=round(confidence_bound, 4),
                total_score=round(ucb_score, 4),
                pull_count=self.pull_counts[a],
            )

        return scores

    def select_action(self, query: str, metadata: dict[str, Any] | None = None) -> tuple[str, dict[str, BanditActionInfo]]:
        """Predict optimal arm with highest upper confidence bound."""
        x = self.feature_extractor.extract(query, metadata)
        scores = self.get_action_scores(x)

        # Select arm maximizing UCB score; tie-break deterministically
        best_action = max(self.actions, key=lambda a: (scores[a].total_score, -self.actions.index(a)))
        return best_action, scores

    def update(
        self,
        query: str,
        action: str,
        reward: float,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Update ridge regression parameters: A_a += x x^T, b_a += r x."""
        if action not in self.actions:
            logger.warning("Attempted bandit update for unknown action: %s", action)
            return

        x = self.feature_extractor.extract(query, metadata)
        self.A[action] += np.outer(x, x)
        self.b[action] += float(reward) * x
        self.pull_counts[action] += 1
        self.total_pulls += 1
        logger.debug("Updated LinUCB arm '%s' with reward %.2f (pulls=%d)", action, reward, self.pull_counts[action])

    def save(self, filepath: Path | str) -> None:
        """Serialize bandit state to JSON."""
        dest = Path(filepath)
        dest.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "algorithm": "LinUCB",
            "alpha": self.alpha,
            "feature_dim": self.d,
            "actions": self.actions,
            "pull_counts": self.pull_counts,
            "total_pulls": self.total_pulls,
            "A": {a: self.A[a].tolist() for a in self.actions},
            "b": {a: self.b[a].tolist() for a in self.actions},
        }

        with open(dest, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        logger.info("Saved LinUCB policy to %s", dest)

    def load(self, filepath: Path | str) -> None:
        """Load bandit state from JSON."""
        src = Path(filepath)
        if not src.exists():
            raise FileNotFoundError(f"Bandit policy file not found: {src}")

        with open(src, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.alpha = float(data.get("alpha", self.alpha))
        self.actions = list(data.get("actions", self.actions))
        self.pull_counts = data.get("pull_counts", self.pull_counts)
        self.total_pulls = int(data.get("total_pulls", 0))

        self.A = {a: np.array(matrix, dtype=np.float64) for a, matrix in data["A"].items()}
        self.b = {a: np.array(vec, dtype=np.float64) for a, vec in data["b"].items()}
        logger.info("Loaded LinUCB policy from %s (total_pulls=%d)", src, self.total_pulls)


class ThompsonSamplingRouter:
    """Linear Thompson Sampling contextual bandit with Gaussian posterior sampling."""

    def __init__(
        self,
        actions: list[str] | None = None,
        v: float = 0.5,
        feature_dim: int = FEATURE_DIM,
        seed: int = 42,
    ) -> None:
        self.actions = actions or DEFAULT_ACTIONS.copy()
        self.v = float(v)
        self.d = feature_dim
        self.rng = np.random.default_rng(seed)
        self.feature_extractor = FeatureExtractor(dim=self.d)

        # Posterior statistics: B_a = I_d, f_a = 0_d
        self.B: dict[str, np.ndarray] = {a: np.eye(self.d, dtype=np.float64) for a in self.actions}
        self.f: dict[str, np.ndarray] = {a: np.zeros(self.d, dtype=np.float64) for a in self.actions}
        self.pull_counts: dict[str, int] = {a: 0 for a in self.actions}
        self.total_pulls: int = 0

    def select_action(self, query: str, metadata: dict[str, Any] | None = None) -> tuple[str, dict[str, BanditActionInfo]]:
        """Sample theta_tilde from posterior distribution and choose arm with maximum dot product."""
        x = self.feature_extractor.extract(query, metadata)
        scores: dict[str, BanditActionInfo] = {}

        for a in self.actions:
            B_inv = np.linalg.inv(self.B[a])
            mu = B_inv @ self.f[a]
            cov = (self.v ** 2) * B_inv

            # Sample theta ~ N(mu, cov)
            # Ensure cov is symmetric positive semi-definite
            cov = 0.5 * (cov + cov.T) + 1e-6 * np.eye(self.d)
            theta_sample = self.rng.multivariate_normal(mu, cov)
            sampled_score = float(theta_sample @ x)
            expected_r = float(mu @ x)

            scores[a] = BanditActionInfo(
                action=a,
                expected_reward=round(expected_r, 4),
                confidence_bound=round(sampled_score - expected_r, 4),
                total_score=round(sampled_score, 4),
                pull_count=self.pull_counts[a],
            )

        best_action = max(self.actions, key=lambda a: scores[a].total_score)
        return best_action, scores

    def update(
        self,
        query: str,
        action: str,
        reward: float,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Update posterior: B_a += x x^T, f_a += r x."""
        if action not in self.actions:
            return

        x = self.feature_extractor.extract(query, metadata)
        self.B[action] += np.outer(x, x)
        self.f[action] += float(reward) * x
        self.pull_counts[action] += 1
        self.total_pulls += 1


def compute_bandit_reward(
    user_rating: int,
    task_success: bool = True,
    latency_ms: float = 0.0,
    cost_penalty: float = 0.0,
) -> float:
    """Unified reward formula r in [-1.0, 1.0] combining feedback, task outcome, and latency."""
    base_r = float(user_rating)

    # If task completely failed regardless of user rating
    if not task_success:
        base_r = -1.0

    # Mild latency penalty: 0.05 per 1000ms up to 0.2
    lat_pen = min((latency_ms / 1000.0) * 0.05, 0.2)
    final_reward = base_r - lat_pen - cost_penalty

    # Clip to standard range [-1.0, 1.0]
    return float(np.clip(final_reward, -1.0, 1.0))
