# ==============================================================================
# End-to-End Document Ingestion Pipeline
# Supports PDF (PyMuPDF), DOCX, Text/MD, and Images with Tesseract OCR
# ==============================================================================

from __future__ import annotations

import hashlib
import logging
import os
import subprocess
from io import BytesIO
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
        tesseract_data: Path | None = None,
    ) -> None:
        self.store = store
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.tesseract_cmd = tesseract_cmd
        self.tesseract_data = tesseract_data

    def parse_pdf(self, path: Path) -> list[tuple[int, str]]:
        """Extract native text, or recognize scanned pages with no text layer."""
        import pymupdf

        pages_text: list[tuple[int, str]] = []
        with pymupdf.open(path) as doc:
            for page in doc:
                text = page.get_text()
                if not text.strip() and page.get_image_info():
                    from PIL import Image

                    bitmap = page.get_pixmap(dpi=300, colorspace=pymupdf.csGRAY, alpha=False)
                    with Image.frombytes("L", (bitmap.width, bitmap.height), bitmap.samples) as image:
                        text = self._recognize_image(image)
                if text.strip():
                    pages_text.append((page.number + 1, text))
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
        """Extract text from an uploaded image."""
        from PIL import Image
        from PIL.ImageOps import exif_transpose

        with Image.open(path) as original, exif_transpose(original) as image:
            with image.convert("RGB") as rgb:
                return [(1, self._recognize_image(rgb))]

    def _recognize_image(self, image: Any) -> str:
        command = [self.tesseract_cmd, "stdin", "stdout", "-l", "eng+fra"]
        if self.tesseract_data:
            command.extend(["--tessdata-dir", str(self.tesseract_data)])
        with BytesIO() as raster:
            image.save(raster, format="PNG")
            try:
                result = subprocess.run(
                    command, input=raster.getvalue(), capture_output=True, timeout=30,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
            except FileNotFoundError as exc:
                raise RuntimeError("Install Tesseract OCR or set TESSERACT_CMD to its executable.") from exc
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("Tesseract OCR timed out processing a page.") from exc
        if result.returncode:
            details = result.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Tesseract OCR failed: {details}")
        return result.stdout.decode("utf-8")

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
        if self.store is None:
            self.store = KnowledgeStore()
        count = self.store.add_chunks(chunks)
        default_event_bus.emit_step(
            EventType.INGESTION,
            source="ingest",
            title=f"Committed {count} chunks into memory",
            content={"file": path.name, "chunk_count": count},
        )
        return count
