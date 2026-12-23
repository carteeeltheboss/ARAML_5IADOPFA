# ==============================================================================
# Streamlit Settings Sidebar
# ==============================================================================

from __future__ import annotations

import os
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
    st.sidebar.header("Settings")
    routes = {"Chat": "direct", "Ask documents": "rag", "Workspace task": "action_plan",
              "Auto (chat or documents)": "auto"}
    mode = st.sidebar.radio("Mode", list(routes))

    models_cfg = load_yaml_config("configs/models.yaml")

    default_model = models_cfg.get("llm", {}).get("default_model", "qwen2.5:7b-instruct")
    llama_url = os.getenv("LLAMA_SERVER_URL")
    if llama_url:
        default_model = os.getenv("LLAMA_SERVER_MODEL", "qwen2.5-coder-7b-instruct")
    models = [default_model]
    if not llama_url:
        models.extend(["qwen2.5:3b-instruct", "qwen3.8:27b", "gemma4:latest"])
    models.append("mock-llm (testing)")

    model_choice = st.sidebar.selectbox(
        "Model",
        options=models,
        index=0,
        help="Model served by llama-server" if llama_url else "Model served by Ollama",
    )

    temperature = st.sidebar.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=float(models_cfg.get("llm", {}).get("temperature", 0.2)),
        step=0.05,
    )
    if mode == "Workspace task":
        st.sidebar.caption("Workspace: data/workspace")

    return {
        "model": model_choice,
        "llama_url": llama_url,
        "route": routes[mode],
        "temperature": temperature,
    }
