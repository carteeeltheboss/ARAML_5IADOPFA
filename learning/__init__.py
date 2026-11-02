"""Learning package for Personal Assistant MARL.
Includes feedback logging, SQLite preference store, contextual bandit routing, and DPO training.
"""

from learning.bandit import (
    BanditActionInfo,
    FeatureExtractor,
    LinUCBRouter,
    ThompsonSamplingRouter,
    compute_bandit_reward,
)
from learning.feedback import (
    FeedbackManager,
    FeedbackRecord,
    InteractionRecord,
    PreferencePair,
    init_db,
)
from learning.simulator import run_bandit_simulation

__all__ = [
    "BanditActionInfo",
    "compute_bandit_reward",
    "FeatureExtractor",
    "FeedbackManager",
    "FeedbackRecord",
    "init_db",
    "InteractionRecord",
    "LinUCBRouter",
    "PreferencePair",
    "run_bandit_simulation",
    "ThompsonSamplingRouter",
]
