# ==============================================================================
# Unit Tests: M3 Multi-Agent Crew & Sandboxed Tool Guardrails
# ==============================================================================

import pytest
from pathlib import Path
from core.agents.crew import AgentCrew
from core.agents.executor import ExecutorAgent
from core.agents.planner import PlanStep
from core.llm import MockLLM
from core.tools.files import read_workspace_file, write_workspace_file
from core.tools.python_sandbox import execute_python_code
from core.tools.registry import ToolRegistry, init_default_tools


def test_python_sandbox_safe_execution():
    """Verify safe code executes cleanly and returns stdout."""
    output = execute_python_code("print('Hello from sandbox!')")
    assert "Hello from sandbox!" in output

    math_output = execute_python_code("print(2 ** 10)")
    assert "1024" in math_output


def test_python_sandbox_security_refusal():
    """Verify dangerous operations (sockets, system calls) are blocked."""
    with pytest.raises(PermissionError) as exc_sock:
        execute_python_code("import socket\ns = socket.socket()")
    assert "Security Policy Violation" in str(exc_sock.value)

    with pytest.raises(PermissionError) as exc_os:
        execute_python_code("import os\nos.system('echo hacked')")
    assert "Security Policy Violation" in str(exc_os.value)


def test_workspace_files_and_path_traversal(tmp_path: Path):
    """Verify file read/write jailed in workspace and traversal blocked."""
    workspace = tmp_path / "test_ws"

    # Valid write and read
    write_workspace_file("test.txt", "Autonomous Agent Note", workspace_root=workspace)
    content = read_workspace_file("test.txt", workspace_root=workspace)
    assert content == "Autonomous Agent Note"

    # Path traversal attack
    with pytest.raises(PermissionError) as exc_trav:
        write_workspace_file("../outside.txt", "Malicious", workspace_root=workspace)
    assert "Path traversal attempt blocked" in str(exc_trav.value)

    with pytest.raises(PermissionError) as exc_trav2:
        read_workspace_file("../../etc/passwd", workspace_root=workspace)
    assert "Path traversal attempt blocked" in str(exc_trav2.value)


def test_tool_registry_permissions_and_execution():
    """Verify disabled tools cannot be executed."""
    reg = init_default_tools(ToolRegistry())

    # python_sandbox is enabled
    res1 = reg.execute("python_sandbox", {"code": "print(123)"})
    assert res1.success is True
    assert "123" in res1.output

    # web_search is disabled by default
    res2 = reg.execute("web_search", {"query": "AI"})
    assert res2.success is False
    assert "disabled" in res2.error.lower()

    # Unknown tool blocked
    res3 = reg.execute("malicious_unregistered_tool", {})
    assert res3.success is False
    assert "not in the allowed whitelist" in res3.error.lower()


def test_agent_crew_execution_loop():
    """Verify end-to-end multi-agent crew execution with MockLLM."""
    mock_llm = MockLLM(canned_response="Task complete. Analyzed workspace.")
    reg = init_default_tools(ToolRegistry())
    crew = AgentCrew(llm=mock_llm, tool_registry=reg, max_iterations=2)

    result = crew.execute_task("List files in workspace and compute sum of 10 and 20")
    assert result.success is True
    assert len(result.traces) >= 1
    assert result.final_response is not None
    assert result.evaluation.is_satisfied is True
