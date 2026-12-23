# ==============================================================================
# Sandboxed Workspace File Tools (Reader, Writer, Lister)
# Enforces strict jail inside data/workspace/ with path traversal blocking
# ==============================================================================

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_WORKSPACE_ROOT = Path("data/workspace").resolve()
ALLOWED_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".py"}


def _resolve_safe_path(rel_path: str, workspace_root: Path | None = None) -> Path:
    """Resolve and validate that the target path remains strictly within workspace."""
    root = (workspace_root or DEFAULT_WORKSPACE_ROOT).resolve()
    root.mkdir(parents=True, exist_ok=True)

    target = (root / rel_path).resolve()

    # Path traversal check
    try:
        target.relative_to(root)
    except ValueError:
        raise PermissionError(f"Security Alert: Path traversal attempt blocked ('{rel_path}' escapes workspace).")

    return target


def read_workspace_file(filename: str, workspace_root: Path | None = None) -> str:
    """Read contents of an existing file inside the workspace."""
    target = _resolve_safe_path(filename, workspace_root)

    if not target.exists():
        raise FileNotFoundError(f"File '{filename}' does not exist in workspace.")

    if not target.is_file():
        raise IsADirectoryError(f"Target '{filename}' is a directory, not a file.")

    return target.read_text(encoding="utf-8", errors="replace")


def write_workspace_file(
    filename: str, content: str, workspace_root: Path | None = None, *, overwrite: bool = True,
) -> str:
    """Create or overwrite a file strictly inside the workspace."""
    target = _resolve_safe_path(filename, workspace_root)

    ext = target.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise PermissionError(f"File extension '{ext}' is not permitted in workspace.")

    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w" if overwrite else "x", encoding="utf-8") as stream:
        stream.write(content)
    return f"Successfully wrote {len(content)} characters to '{filename}'."


def list_workspace_files(workspace_root: Path | None = None) -> list[str]:
    """List all user files present in the active workspace."""
    root = (workspace_root or DEFAULT_WORKSPACE_ROOT).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return [
        str(p.relative_to(root)).replace("\\", "/")
        for p in root.rglob("*")
        if p.is_file() and p.name != ".gitkeep"
    ]
