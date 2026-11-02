# ==============================================================================
# Planner Agent: Goal Decomposition & Structured Plan Generation
# ==============================================================================

from __future__ import annotations

import json
import logging
from typing import Any
from pydantic import BaseModel, Field

from core.events import EventType, default_event_bus
from core.llm import BaseLLMClient, ChatMessage

logger = logging.getLogger(__name__)


class PlanStep(BaseModel):
    """Atomic step in a multi-agent plan."""
    step_id: int
    description: str
    tool_name: str | None = None
    tool_arguments: dict[str, Any] = Field(default_factory=dict)
    status: str = "pending"  # pending, running, completed, failed


class Plan(BaseModel):
    """Structured execution plan validated by Pydantic."""
    goal: str
    thought: str = ""
    steps: list[PlanStep] = Field(default_factory=list)


PLANNER_SYSTEM_PROMPT = """You are the Planner agent in a local multi-agent system.
Your job is to break down the user's task into clear, minimal sequential steps.
You have access to the following tools:
- python_sandbox: {code: "str"}
- file_reader: {filename: "str"}
- file_writer: {filename: "str", content: "str"}
- file_lister: {}
- add_note: {title: "str", text: "str"}
- get_note: {title: "str"}

You MUST respond strictly with valid JSON conforming to this schema:
{
  "thought": "your brief reasoning",
  "steps": [
    {
      "step_id": 1,
      "description": "what this step does",
      "tool_name": "name of tool or null",
      "tool_arguments": {"arg1": "val1"}
    }
  ]
}
"""


class PlannerAgent:
    """Decomposes complex requests into validated sequential execution plans."""

    def __init__(self, llm: BaseLLMClient) -> None:
        self.llm = llm

    def create_plan(self, goal: str, available_tools: list[dict[str, Any]]) -> Plan:
        """Generate and validate a structured Plan from user goal."""
        default_event_bus.emit_step(
            EventType.AGENT_THOUGHT,
            source="planner",
            title=f"Planning: {goal[:60]}...",
            content={"goal": goal},
        )

        messages = [
            ChatMessage(role="system", content=PLANNER_SYSTEM_PROMPT),
            ChatMessage(role="user", content=f"User Goal: {goal}\nProduce JSON plan:"),
        ]

        try:
            raw_json = self.llm.chat(messages, temperature=0.1, json_mode=True)
            data = json.loads(raw_json)

            steps_data = data.get("steps", [])
            steps = []
            for s in steps_data:
                steps.append(
                    PlanStep(
                        step_id=int(s.get("step_id", len(steps) + 1)),
                        description=s.get("description", "Execute step"),
                        tool_name=s.get("tool_name"),
                        tool_arguments=s.get("tool_arguments", {}),
                    )
                )

            plan = Plan(goal=goal, thought=data.get("thought", "Plan synthesized"), steps=steps)

        except Exception as e:
            logger.warning("Planner LLM fallback triggered (%s)", e)
            # Safe deterministic heuristic fallback
            plan = Plan(
                goal=goal,
                thought="Heuristic decomposition fallback",
                steps=[
                    PlanStep(
                        step_id=1,
                        description="Inspect current workspace state",
                        tool_name="file_lister",
                        tool_arguments={},
                    ),
                    PlanStep(
                        step_id=2,
                        description="Synthesize user response",
                        tool_name=None,
                        tool_arguments={},
                    ),
                ],
            )

        default_event_bus.emit_step(
            EventType.PLAN,
            source="planner",
            title=f"Plan generated ({len(plan.steps)} steps)",
            content=plan.model_dump(),
        )
        return plan
