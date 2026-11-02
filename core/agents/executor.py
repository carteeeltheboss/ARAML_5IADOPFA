# ==============================================================================
# Executor Agent: Step Dispatcher & Tool Execution Orchestrator
# ==============================================================================

from __future__ import annotations

import logging
from typing import Any
from pydantic import BaseModel

from core.agents.planner import Plan, PlanStep
from core.tools.registry import ToolRegistry, default_tool_registry

logger = logging.getLogger(__name__)


class ExecutionTrace(BaseModel):
    step_id: int
    description: str
    tool_name: str | None
    success: bool
    output: Any
    error: str | None = None


class ExecutorAgent:
    """Executes validated plan steps using whitelisted sandboxed tools."""

    def __init__(self, registry: ToolRegistry | None = None) -> None:
        self.registry = registry or default_tool_registry

    def execute_step(self, step: PlanStep) -> ExecutionTrace:
        """Execute a single atomic step."""
        step.status = "running"

        if not step.tool_name:
            # Internal thought / synthesis step
            step.status = "completed"
            return ExecutionTrace(
                step_id=step.step_id,
                description=step.description,
                tool_name=None,
                success=True,
                output="Synthesized internal step",
            )

        result = self.registry.execute(step.tool_name, step.tool_arguments)
        step.status = "completed" if result.success else "failed"

        return ExecutionTrace(
            step_id=step.step_id,
            description=step.description,
            tool_name=step.tool_name,
            success=result.success,
            output=result.output,
            error=result.error,
        )

    def execute_plan(self, plan: Plan) -> list[ExecutionTrace]:
        """Execute all steps sequentially and return detailed traces."""
        traces: list[ExecutionTrace] = []
        for step in plan.steps:
            trace = self.execute_step(step)
            traces.append(trace)
            if not trace.success:
                logger.warning("Step %d failed: %s", step.step_id, trace.error)
                # Continue or halt depending on step criticality
        return traces
