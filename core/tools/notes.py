# ==============================================================================
# Volatile Notes & Scratchpad Tool
# ==============================================================================

from __future__ import annotations

import time

_scratchpad: dict[str, dict[str, str]] = {}


def add_scratchpad_note(title: str, text: str) -> str:
    """Add a temporary volatile note to the agent scratchpad."""
    _scratchpad[title] = {
        "text": text,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return f"Saved volatile note '{title}' ({len(text)} chars)."


def get_scratchpad_note(title: str) -> str:
    """Retrieve an active note from volatile memory."""
    note = _scratchpad.get(title)
    if not note:
        raise KeyError(f"Note '{title}' not found in scratchpad.")
    return note["text"]


def list_scratchpad_notes() -> list[str]:
    """List all currently active volatile scratchpad notes."""
    return list(_scratchpad.keys())


def clear_scratchpad() -> str:
    """Flush all temporary volatile notes upon task completion."""
    count = len(_scratchpad)
    _scratchpad.clear()
    return f"Cleared {count} notes from volatile scratchpad."
