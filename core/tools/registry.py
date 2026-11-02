# ==============================================================================
# Whitelisted Tool Registry & Permission Guardrails
# ==============================================================================

from __future__ import annotations

import logging
import time
from typing import Any, Callable
from pathlib import Path
import yaml
from pydantic import BaseModel, Field

from core.events import EventType, default_event_bus

logger = logging.getLogger(__name__)


class ToolResult(BaseModel):
    """Normalized output from a sandboxed tool execution."""
    success: bool
    output: Any = None
    error: str | None = None
    execution_time_ms: float = 0.0


class ToolDefinition(BaseModel):
    """Specification of an allowed capability."""
    name: str
    description: str
    parameters_schema: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True
    require_confirmation: bool = False
    handler: Callable[..., Any] = Field(exclude=True)


class ToolRegistry:
    """Central registry enforcing tool whitelist, permissions, and audit logging."""

    def __init__(self, config_path: str = "configs/tools.yaml") -> None:
        self.config_path = Path(config_path)
        self._tools: dict[str, ToolDefinition] = {}
        self._permissions: dict[str, Any] = {}
        self.load_permissions()

    def load_permissions(self) -> None:
        """Load enabled states and constraints from tools.yaml."""
        if self.config_path.exists():
            with open(self.config_path, "r", encoding="utf-8") as f:
                self._permissions = yaml.safe_load(f) or {}

    def register(
        self,
        name: str,
        description: str,
        handler: Callable[..., Any],
        parameters_schema: dict[str, Any] | None = None,
        require_confirmation: bool = False,
    ) -> None:
        """Register a tool with strict whitelist checks."""
        # Check permissions in config
        tool_cfg = self._permissions.get("tools", {}).get(name, {})
        enabled = tool_cfg.get("enabled", True)
        req_confirm = tool_cfg.get("require_confirmation", require_confirmation)

        defn = ToolDefinition(
            name=name,
            description=description,
            parameters_schema=parameters_schema or {},
            enabled=enabled,
            require_confirmation=req_confirm,
            handler=handler,
        )
        self._tools[name] = defn
        logger.info("Registered tool: %s (enabled=%s)", name, enabled)

    def get_tool(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def list_tools(self) -> list[dict[str, Any]]:
        """Return schema descriptions of all active enabled tools."""
        return [
            {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters_schema,
                "require_confirmation": t.require_confirmation,
            }
            for t in self._tools.values()
            if t.enabled
        ]

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        """Audit and execute a tool invocation."""
        tool = self._tools.get(tool_name)
        if not tool:
            err_msg = f"Security Error: Tool '{tool_name}' is not in the allowed whitelist."
            logger.warning(err_msg)
            return ToolResult(success=False, error=err_msg)

        if not tool.enabled:
            err_msg = f"Permission Error: Tool '{tool_name}' is disabled in tools.yaml."
            logger.warning(err_msg)
            return ToolResult(success=False, error=err_msg)

        # Emit TOOL_CALL event to live bus
        default_event_bus.emit_step(
            EventType.TOOL_CALL,
            source="executor",
            title=f"Invoking tool: {tool_name}",
            content={"tool": tool_name, "arguments": arguments},
        )

        t0 = time.perf_counter()
        try:
            raw_output = tool.handler(**arguments)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            result = ToolResult(success=True, output=raw_output, execution_time_ms=round(dt_ms, 2))
        except Exception as e:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            logger.error("Execution failed for tool '%s': %s", tool_name, e)
            result = ToolResult(success=False, error=str(e), execution_time_ms=round(dt_ms, 2))

        # Emit TOOL_RESULT event
        default_event_bus.emit_step(
            EventType.TOOL_RESULT,
            source="executor",
            title=f"Result from {tool_name} ({'OK' if result.success else 'FAILED'})",
            content={"success": result.success, "output": result.output, "error": result.error},
        )
        return result


def init_default_tools(registry: ToolRegistry | None = None) -> ToolRegistry:
    """Register all standard whitelisted tools."""
    from core.tools.files import list_workspace_files, read_workspace_file, write_workspace_file
    from core.tools.notes import add_scratchpad_note, get_scratchpad_note
    from core.tools.python_sandbox import execute_python_code
    from core.tools.web import web_search

    reg = registry or default_tool_registry

    reg.register(
        name="python_sandbox",
        description="Execute Python code in an isolated subprocess with timeout",
        handler=execute_python_code,
        parameters_schema={"code": "str"},
    )
    reg.register(
        name="file_reader",
        description="Read file contents within workspace",
        handler=read_workspace_file,
        parameters_schema={"filename": "str"},
    )
    reg.register(
        name="file_writer",
        description="Write text into a file within workspace",
        handler=write_workspace_file,
        parameters_schema={"filename": "str", "content": "str"},
    )
    reg.register(
        name="file_lister",
        description="List files in workspace",
        handler=list_workspace_files,
        parameters_schema={},
    )
    reg.register(
        name="add_note",
        description="Save volatile scratchpad note",
        handler=add_scratchpad_note,
        parameters_schema={"title": "str", "text": "str"},
    )
    reg.register(
        name="get_note",
        description="Get volatile scratchpad note",
        handler=get_scratchpad_note,
        parameters_schema={"title": "str"},
    )
    reg.register(
        name="web_search",
        description="Search external web (disabled by default)",
        handler=web_search,
        parameters_schema={"query": "str"},
        require_confirmation=True,
    )
    return reg


# Process-level tool registry
default_tool_registry = init_default_tools(ToolRegistry())
