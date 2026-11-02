# ==============================================================================
# Critic Agent: Outcome Validation & Quality Evaluation
# ==============================================================================

from __future__ import annotations

import json
import logging
from pydantic import BaseModel

from core.agents.executor import ExecutionTrace
from core.events import EventType, default_event_bus
from core.llm import BaseLLMClient, ChatMessage

logger = logging.getLogger(__name__)


class CriticEvaluation(BaseModel):
    is_satisfied: bool
    score: float
    critique: str
    needs_replanning: bool = False


CRITIC_SYSTEM_PROMPT = """You are the Critic agent in an autonomous multi-agent system.
Your job is to objectively evaluate whether the executed steps satisfied the user's initial goal.
Respond ONLY with a JSON object conforming to:
{
  "is_satisfied": true or false,
  "score": float between 0.0 and 1.0,
  "critique": "brief assessment of result quality",
  "needs_replanning": true or false
}
"""


class CriticAgent:
    """Verifies that the executed tool actions fulfill the user's initial request."""

    def __init__(self, llm: BaseLLMClient) -> None:
        self.llm = llm

    def evaluate(self, goal: str, traces: list[ExecutionTrace]) -> CriticEvaluation:
        """Assess task completion quality from traces."""
        all_success = all(t.success for t in traces) if traces else False

        messages = [
            ChatMessage(role="system", content=CRITIC_SYSTEM_PROMPT),
            ChatMessage(
                role="user",
                content=(
                    f"User Goal: {goal}\n"
                    f"Execution Traces: {[t.model_dump() for t in traces]}\n"
                    "Evaluate outcome JSON:"
                ),
            ),
        ]

        try:
            raw_json = self.llm.chat(messages, temperature=0.1, json_mode=True)
            data = json.loads(raw_json)
            eval_result = CriticEvaluation(
                is_satisfied=bool(data.get("is_satisfied", all_success)),
                score=float(data.get("score", 0.9 if all_success else 0.4)),
                critique=data.get("critique", "Outcome verified."),
                needs_replanning=bool(data.get("needs_replanning", not all_success)),
            )
        except Exception as e:
            logger.debug("Critic LLM fallback: %s", e)
            eval_result = CriticEvaluation(
                is_satisfied=all_success,
                score=0.95 if all_success else 0.3,
                critique="Rule-based validation passed." if all_success else "One or more steps reported execution errors.",
                needs_replanning=not all_success,
            )

        default_event_bus.emit_step(
            EventType.AGENT_THOUGHT,
            source="critic",
            title=f"Critic Verdict: {'SATISFIED' if eval_result.is_satisfied else 'NEEDS WORK'} ({eval_result.score:.2f})",
            content=eval_result.model_dump(),
        )
        return eval_result
