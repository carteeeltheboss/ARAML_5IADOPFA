# ==============================================================================
# Pytest Configuration & Global Fixtures
# ==============================================================================

from pathlib import Path
import pytest


@pytest.fixture
def temp_workspace(tmp_path: Path) -> Path:
    """Provide an isolated temporary workspace directory for file tools."""
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    return workspace


@pytest.fixture
def temp_chroma_dir(tmp_path: Path) -> Path:
    """Provide an isolated temporary directory for ChromaDB storage."""
    chroma_dir = tmp_path / "chroma"
    chroma_dir.mkdir(parents=True, exist_ok=True)
    return chroma_dir
