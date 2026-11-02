# ==============================================================================
# Restricted Python Sandbox Tool
# Executes code in an isolated subprocess with timeout and forbidden module checks
# ==============================================================================

from __future__ import annotations

import logging
import subprocess
import sys
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

# Disallowed module names and dangerous operations
FORBIDDEN_KEYWORDS = [
    "import socket",
    "from socket",
    "import urllib",
    "from urllib",
    "import requests",
    "from requests",
    "import subprocess",
    "from subprocess",
    "os.system",
    "os.popen",
    "os.exec",
    "os.spawn",
    "shutil.rmtree",
    "__import__('socket')",
    "__import__('subprocess')",
]


def execute_python_code(code: str, timeout_seconds: int = 15) -> str:
    """Execute Python code in an isolated subprocess.

    Args:
        code: Python script snippet.
        timeout_seconds: Hard execution cutoff in seconds.

    Returns:
        Combined stdout and stderr or security refusal message.
    """
    # 1. Static security check
    for forbidden in FORBIDDEN_KEYWORDS:
        if forbidden in code:
            raise PermissionError(f"Security Policy Violation: '{forbidden}' is strictly blocked in the sandbox.")

    # 2. Wrap script with safe preamble
    safe_wrapper = (
        "import sys, os\n"
        "# Disable network sockets at runtime\n"
        "import socket\n"
        "def _blocked(*a, **k): raise PermissionError('Network access is disabled in sandbox')\n"
        "socket.socket = _blocked\n"
        "socket.create_connection = _blocked\n"
        "# Execute user payload\n"
        f"{code}\n"
    )

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(safe_wrapper)
        tmp_path = Path(tmp.name)

    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        stdout = proc.stdout.strip()
        stderr = proc.stderr.strip()

        if proc.returncode != 0:
            return f"[Execution Error (code {proc.returncode})]:\n{stderr or stdout}"

        return stdout if stdout else "[Code executed successfully with no stdout output]"

    except subprocess.TimeoutExpired:
        raise TimeoutError(f"Execution timed out after {timeout_seconds} seconds.")
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
