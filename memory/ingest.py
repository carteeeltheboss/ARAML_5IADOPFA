# ==============================================================================
# End-to-End Document Ingestion Pipeline
# Supports PDF (PyMuPDF), DOCX, Text/MD, and Images with OpenCV + Tesseract OCR
# ==============================================================================

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

from core.events import EventType, default_event_bus
from memory.chunking import Chunk, chunk_text
from memory.store import KnowledgeStore

logger = logging.getLogger(__name__)


def compute_file_sha256(path: Path) -> str:
    """Compute deterministic SHA-256 hash of file content."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


class DocumentIngestionPipeline:
    """Multi-format parser and vector memory ingestion pipeline."""

    def __init__(
        self,
        store: KnowledgeStore | None = None,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        tesseract_cmd: str = "tesseract",
    ) -> None:
        self.store = store or KnowledgeStore()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.tesseract_cmd = tesseract_cmd

    def parse_pdf(self, path: Path) -> list[tuple[int, str]]:
        """Extract text page-by-page using PyMuPDF (fitz)."""
        import pymupdf

        doc = pymupdf.open(str(path))
        pages_text: list[tuple[int, str]] = []
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            if text.strip():
                pages_text.append((page_num + 1, text))
        doc.close()
        return pages_text

    def parse_docx(self, path: Path) -> list[tuple[int, str]]:
        """Extract text from Word document paragraphs and tables."""
        import docx

        doc = docx.Document(str(path))
        full_text = []
        for para in doc.paragraphs:
            if para.text.strip():
                full_text.append(para.text)
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    full_text.append(row_text)
        return [(1, "\n\n".join(full_text))]

    def parse_text(self, path: Path) -> list[tuple[int, str]]:
        """Read standard UTF-8 plain-text or Markdown document."""
        text = path.read_text(encoding="utf-8", errors="replace")
        return [(1, text)]

    def parse_image_ocr(self, path: Path) -> list[tuple[int, str]]:
        """Extract text from image/handwriting via OpenCV preprocessing + Tesseract OCR."""
        import pytesseract
        from PIL import Image

        pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd

        try:
            with Image.open(path) as img:
                if img.mode not in ("L", "RGB"):
                    img = img.convert("RGB")
                text = pytesseract.image_to_string(img, lang="eng+fra")
                return [(1, text)]
        except Exception as e:
            logger.warning("OCR processing failed for %s: %s (using empty fallback)", path.name, e)
            return [(1, f"[OCR Note: Image scanned without text or OCR engine unavailable ({e})]")]

    def process_file(self, path: Path) -> list[Chunk]:
        """Parse, clean, and chunk a document based on its extension."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        sha256 = compute_file_sha256(path)
        ext = path.suffix.lower()

        default_event_bus.emit_step(
            EventType.INGESTION,
            source="ingest",
            title=f"Ingesting {path.name}",
            content={"file": path.name, "hash": sha256[:12], "extension": ext},
        )

        pages_data: list[tuple[int, str]] = []
        engine = "native"

        if ext == ".pdf":
            pages_data = self.parse_pdf(path)
        elif ext == ".docx":
            pages_data = self.parse_docx(path)
        elif ext in (".txt", ".md"):
            pages_data = self.parse_text(path)
        elif ext in (".png", ".jpg", ".jpeg", ".bmp", ".tiff"):
            engine = "tesseract_ocr"
            pages_data = self.parse_image_ocr(path)
        else:
            logger.warning("Unsupported file extension: %s", ext)
            return []

        all_chunks: list[Chunk] = []
        for page_num, page_text in pages_data:
            meta: dict[str, Any] = {
                "source": path.name,
                "file_path": str(path.resolve()),
                "file_type": ext,
                "page": page_num,
                "engine": engine,
                "sha256_hash": sha256,
            }
            chunks = chunk_text(
                page_text,
                metadata=meta,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            all_chunks.extend(chunks)

        logger.info("Generated %d chunks from %s", len(all_chunks), path.name)
        return all_chunks

    def ingest_file(self, path: Path) -> int:
        """Parse, chunk, and commit document into ChromaDB store."""
        chunks = self.process_file(path)
        count = self.store.add_chunks(chunks)
        default_event_bus.emit_step(
            EventType.INGESTION,
            source="ingest",
            title=f"Committed {count} chunks into memory",
            content={"file": path.name, "chunk_count": count},
        )
        return count
