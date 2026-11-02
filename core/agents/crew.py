# ==============================================================================
# Agent Crew Coordinator (Planner -> Executor -> Critic Loop)
# ==============================================================================

from __future__ import annotations

import logging
from typing import Any
from pydantic import BaseModel, Field

from core.agents.critic import CriticAgent, CriticEvaluation
from core.agents.executor import ExecutionTrace, ExecutorAgent
from core.agents.planner import Plan, PlannerAgent
from core.agents.researcher import ResearcherAgent
from core.events import EventType, default_event_bus
from core.llm import BaseLLMClient, ChatMessage
from core.tools.registry import ToolRegistry, default_tool_registry

logger = logging.getLogger(__name__)


class CrewExecutionResult(BaseModel):
    """Aggregate result from a multi-agent autonomous execution cycle."""
    success: bool
    final_response: str
    plan: Plan
    traces: list[ExecutionTrace]
    evaluation: CriticEvaluation
    iterations: int = 1
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentCrew:
    """Coordinates autonomous multi-agent problem-solving with Critic validation."""

    def __init__(
        self,
        llm: BaseLLMClient,
        tool_registry: ToolRegistry | None = None,
        max_iterations: int = 3,
    ) -> None:
        self.llm = llm
        self.registry = tool_registry or default_tool_registry
        self.max_iterations = max_iterations

        self.researcher = ResearcherAgent()
        self.planner = PlannerAgent(llm)
        self.executor = ExecutorAgent(self.registry)
        self.critic = CriticAgent(llm)

    def execute_task(self, goal: str) -> CrewExecutionResult:
        """Run the Planner -> Executor -> Critic loop until satisfied or limit reached."""
        default_event_bus.emit_step(
            EventType.AGENT_THOUGHT,
            source="crew",
            title=f"Coordinating Crew for: {goal[:50]}...",
            content={"goal": goal},
        )

        all_traces: list[ExecutionTrace] = []
        current_plan: Plan | None = None
        evaluation: CriticEvaluation | None = None

        for iteration in range(1, self.max_iterations + 1):
            # 1. Plan
            available_tools = self.registry.list_tools()
            current_plan = self.planner.create_plan(goal, available_tools)

            # 2. Execute
            traces = self.executor.execute_plan(current_plan)
            all_traces.extend(traces)

            # 3. Critic Evaluation
            evaluation = self.critic.evaluate(goal, traces)

            if evaluation.is_satisfied or not evaluation.needs_replanning:
                logger.info("Crew satisfied on iteration %d (score=%.2f)", iteration, evaluation.score)
                break
            else:
                logger.info("Crew replanning iteration %d: %s", iteration, evaluation.critique)

        # 4. Synthesize final clean answer
        outputs_summary = "\n".join(
            f"- Step {t.step_id} ({t.tool_name}): {t.output if t.success else t.error}"
            for t in all_traces
        )
        synthesis_prompt = [
            ChatMessage(
                role="system",
                content="You are Karim & Imane's Personal Assistant MARL. Summarize the task execution results concisely.",
            ),
            ChatMessage(
                role="user",
                content=(
                    f"Goal: {goal}\n"
                    f"Execution Traces:\n{outputs_summary}\n"
                    f"Critic Assessment: {evaluation.critique if evaluation else 'Completed'}\n\n"
                    "Provide a clean, helpful final answer to the user:"
                ),
            ),
        ]
        final_answer = self.llm.chat(synthesis_prompt, temperature=0.2)

        result = CrewExecutionResult(
            success=evaluation.is_satisfied if evaluation else True,
            final_response=final_answer,
            plan=current_plan or Plan(goal=goal),
            traces=all_traces,
            evaluation=evaluation or CriticEvaluation(is_satisfied=True, score=1.0, critique="Done"),
            iterations=iteration,
        )

        default_event_bus.emit_step(
            EventType.RESPONSE_COMPLETE,
            source="crew",
            title="Task execution finished",
            content={"success": result.success, "iterations": result.iterations},
        )
        return result
