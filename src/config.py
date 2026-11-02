# ==============================================================================
# Personal Assistant MARL — Central Configuration
# All settings loaded from environment variables with sensible defaults.
# ==============================================================================

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- Project Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
AUTHORIZED_DOCS_DIR = DATA_DIR / "authorized_docs"

# Ensure the watched folder exists at import time
AUTHORIZED_DOCS_DIR.mkdir(parents=True, exist_ok=True)

# --- ChromaDB ---
CHROMADB_HOST: str = os.getenv("CHROMADB_HOST", "localhost")
CHROMADB_PORT: int = int(os.getenv("CHROMADB_PORT", "8000"))
CHROMA_COLLECTION: str = os.getenv("CHROMA_COLLECTION", "marl_docs")

# --- Ollama ---
OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b")

# --- Tesseract OCR ---
TESSERACT_CMD: str = os.getenv("TESSERACT_CMD", "/usr/bin/tesseract")
TESSERACT_LANG: str = os.getenv("TESSERACT_LANG", "eng+fra+ara")

# --- Embedding Model (local, CPU-friendly) ---
EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL", "all-MiniLM-L6-v2"
)  # ~80 MB, runs on CPU

# --- RAG Chunking Parameters ---
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "64"))

# --- Watchdog ---
WATCHDOG_POLL_INTERVAL: float = float(
    os.getenv("WATCHDOG_POLL_INTERVAL", "2.0")
)  # seconds

# --- Supported File Extensions ---
TEXT_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt", ".md"})
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tiff"})
SUPPORTED_EXTENSIONS: frozenset[str] = TEXT_EXTENSIONS | IMAGE_EXTENSIONS
