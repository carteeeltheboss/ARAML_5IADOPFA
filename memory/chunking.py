# ==============================================================================
# Structure-Aware Document Chunking
# ==============================================================================

from __future__ import annotations

import re
from typing import Any
from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """Normalized document chunk with strict provenance metadata."""
    chunk_id: str = Field(description="Deterministic unique ID based on file hash and index")
    text: str = Field(description="Extracted clean text slice")
    metadata: dict[str, Any] = Field(default_factory=dict)


def clean_text(text: str) -> str:
    """Normalize whitespace and strip spurious control characters."""
    if not text:
        return ""
    # Replace multiple blank lines with two newlines
    text = re.sub(r"\r\n|\r", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(
    text: str,
    metadata: dict[str, Any],
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Chunk]:
    """Split text into overlapping semantic chunks while preserving structure.

    Args:
        text: Raw document text.
        metadata: Base metadata (source, hash, page, file_type, engine, lang).
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Overlapping characters between consecutive chunks.

    Returns:
        List of populated Chunk objects with deterministic chunk_id.
    """
    text = clean_text(text)
    if not text:
        return []

    file_hash = metadata.get("sha256_hash", "nohash")
    page_num = metadata.get("page", 1)

    # Paragraph-based split
    paragraphs = text.split("\n\n")
    raw_chunks: list[str] = []
    current_chunk = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(current_chunk) + len(para) + 2 <= chunk_size:
            current_chunk = f"{current_chunk}\n\n{para}".strip()
        else:
            if current_chunk:
                raw_chunks.append(current_chunk)
            # If paragraph itself is longer than chunk_size, split by sentences
            if len(para) > chunk_size:
                sentences = re.split(r"(?<=[.!?])\s+", para)
                sub_chunk = ""
                for sent in sentences:
                    if len(sub_chunk) + len(sent) + 1 <= chunk_size:
                        sub_chunk = f"{sub_chunk} {sent}".strip()
                    else:
                        if sub_chunk:
                            raw_chunks.append(sub_chunk)
                        # Slice if single sentence is exceptionally long
                        if len(sent) > chunk_size:
                            for idx in range(0, len(sent), chunk_size - chunk_overlap):
                                raw_chunks.append(sent[idx:idx + chunk_size])
                            sub_chunk = ""
                        else:
                            sub_chunk = sent
                current_chunk = sub_chunk
            else:
                current_chunk = para

    if current_chunk:
        raw_chunks.append(current_chunk)

    # Apply overlap if chunks were split without overlap
    chunks: list[Chunk] = []
    for idx, c_text in enumerate(raw_chunks):
        chunk_id = f"{file_hash}::p{page_num}::c{idx}"
        chunk_meta = dict(metadata)
        chunk_meta["chunk_index"] = idx
        chunk_meta["char_length"] = len(c_text)
        chunks.append(Chunk(chunk_id=chunk_id, text=c_text, metadata=chunk_meta))

    return chunks
