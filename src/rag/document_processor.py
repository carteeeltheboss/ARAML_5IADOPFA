# ==============================================================================
# Document Processor — Load, chunk, and prepare documents for vectorization
# ==============================================================================

from __future__ import annotations

import logging
from pathlib import Path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    IMAGE_EXTENSIONS,
)
from src.rag.ocr_processor import extract_text_from_image

logger = logging.getLogger(__name__)

# Shared splitter — thread-safe, reusable
_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    length_function=len,
    separators=["\n\n", "\n", ". ", " ", ""],
)


# ---------------------------------------------------------------------------
# Loaders for each file type
# ---------------------------------------------------------------------------

def _load_pdf(path: Path) -> str:
    """Extract text from a PDF using pypdf (lightweight, no Java)."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: list[str] = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)
    return "\n\n".join(pages)


def _load_text(path: Path) -> str:
    """Read a plain-text or markdown file."""
    return path.read_text(encoding="utf-8", errors="replace")


def _load_image(path: Path) -> str:
    """Route an image through the Tesseract OCR pipeline."""
    return extract_text_from_image(path)


# Extension → loader mapping
_LOADERS: dict[str, callable] = {
    ".pdf": _load_pdf,
    ".txt": _load_text,
    ".md": _load_text,
}
# All image extensions share the same loader
for _ext in IMAGE_EXTENSIONS:
    _LOADERS[_ext] = _load_image


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def process_file(file_path: Path) -> list[Document]:
    """Load a file, extract its text, chunk it, and return LangChain Documents.

    Each returned Document carries metadata:
        - source: original file name
        - source_path: absolute path string
        - file_type: extension (e.g. ".pdf")
        - chunk_index: 0-based position within the document

    Args:
        file_path: Path to the file to process.

    Returns:
        List of chunked ``Document`` objects ready for embedding.
        Empty list if the file type is unsupported or extraction fails.
    """
    ext = file_path.suffix.lower()

    if ext not in _LOADERS:
        logger.warning("Unsupported file type: %s (%s)", ext, file_path.name)
        return []

    logger.info("Processing %s (%s)", file_path.name, ext)

    raw_text = _LOADERS[ext](file_path)
    if not raw_text or not raw_text.strip():
        logger.warning("No text extracted from %s — skipping.", file_path.name)
        return []

    # Chunk the raw text
    chunks = _splitter.split_text(raw_text)
    logger.info("Split %s into %d chunks.", file_path.name, len(chunks))

    docs: list[Document] = []
    for idx, chunk in enumerate(chunks):
        docs.append(
            Document(
                page_content=chunk,
                metadata={
                    "source": file_path.name,
                    "source_path": str(file_path.resolve()),
                    "file_type": ext,
                    "chunk_index": idx,
                },
            )
        )
    return docs
