# ==============================================================================
# Web Search Tool (Disabled by default per local-first/privacy rules)
# ==============================================================================

from __future__ import annotations


def web_search(query: str) -> str:
    """Simulated web search tool — strictly disabled by default."""
    raise PermissionError(
        "Local-First Policy: External web access is disabled in configs/tools.yaml. "
        "The Personal Assistant MARL operates entirely offline to guarantee data privacy."
    )
