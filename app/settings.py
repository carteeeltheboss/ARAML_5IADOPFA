# ==============================================================================
# Streamlit Settings Sidebar
# ==============================================================================

from __future__ import annotations

from typing import Any
import streamlit as st
import yaml
from pathlib import Path


def load_yaml_config(path: str) -> dict[str, Any]:
    p = Path(path)
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def render_settings_sidebar() -> dict[str, Any]:
    """Render configuration controls and diagnostics in Streamlit sidebar."""
    st.sidebar.title("⚙️ System Control")

    models_cfg = load_yaml_config("configs/models.yaml")
    tools_cfg = load_yaml_config("configs/tools.yaml")

    default_model = models_cfg.get("llm", {}).get("default_model", "qwen2.5:7b-instruct")

    st.sidebar.subheader("Local LLM Runtime")
    model_choice = st.sidebar.selectbox(
        "Active Model",
        options=[
            default_model,
            "qwen2.5:3b-instruct",
            "qwen3.8:27b",
            "gemma4:latest",
            "mock-llm (testing)",
        ],
        index=0,
        help="Model served via local Ollama daemon",
    )

    temperature = st.sidebar.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=float(models_cfg.get("llm", {}).get("temperature", 0.2)),
        step=0.05,
    )

    st.sidebar.divider()
    st.sidebar.subheader("Safety & Workspaces")
    workspace_path = st.sidebar.text_input(
        "Workspace Directory",
        value=tools_cfg.get("security", {}).get("workspace_root", "data/workspace"),
        help="All tool executions and file operations are strictly jailed here",
    )

    web_tool_enabled = tools_cfg.get("tools", {}).get("web_search", {}).get("enabled", False)
    st.sidebar.caption(
        f"🌐 Web Access: {'🟢 Enabled' if web_tool_enabled else '🔴 Disabled (Local-First)'}"
    )

    st.sidebar.divider()
    st.sidebar.subheader("Hardware Telemetry")
    st.sidebar.info(
        "Target: NVIDIA RTX 4070 (8 GB VRAM)\n"
        "Quantization: 4-bit (Q4_K_M)\n"
        "VRAM Budget: ~4.7 GB (3.3 GB Headroom)"
    )

    return {
        "model": model_choice,
        "temperature": temperature,
        "workspace": workspace_path,
        "web_tool_enabled": web_tool_enabled,
    }
