"""Document indexing and retrieval used by the Streamlit app."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st


@st.cache_resource
def document_store():
    try:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
        from memory.store import KnowledgeStore
    except ImportError as exc:
        raise RuntimeError("Document search requires the optional document dependencies.") from exc

    return KnowledgeStore(
        persist_dir=os.getenv("ARAML_CHROMA_DIR", "data/chroma"),
        collection_name="ui_knowledge_onnx",
        embedding_function=DefaultEmbeddingFunction(),
    )


def ingestion_pipeline(store=None):
    from memory.ingest import DocumentIngestionPipeline

    executable = os.getenv("TESSERACT_CMD")
    if not executable and os.name == "nt":
        install_dir = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tesseract-OCR"
        candidates = [Path(sys.prefix) / "Tesseract-OCR", install_dir]
        executable = next(
            (str(directory / "tesseract.exe") for directory in candidates
             if (directory / "tesseract.exe").is_file()), None,
        )
    local_data = Path(sys.prefix) / "tessdata"
    if not local_data.is_dir():
        local_data = Path(__file__).resolve().parents[1] / ".venv" / "tessdata"
    return DocumentIngestionPipeline(
        store=store,
        tesseract_cmd=executable or "tesseract",
        tesseract_data=local_data if local_data.is_dir() else None,
    )


def ingest_document(name: str, contents: bytes) -> int:
    pipeline = ingestion_pipeline(document_store())
    with TemporaryDirectory() as directory:
        file = Path(directory) / Path(name).name
        file.write_bytes(contents)
        return pipeline.ingest_file(file)
