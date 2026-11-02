# ==============================================================================
# Vector Store Client — ChromaDB wrapper using LangChain-Chroma integration
# ==============================================================================

from __future__ import annotations

import logging

import chromadb
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

from src.config import (
    CHROMA_COLLECTION,
    CHROMADB_HOST,
    CHROMADB_PORT,
    EMBEDDING_MODEL,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Singleton-ish helpers (lazy initialization, one per process)
# ---------------------------------------------------------------------------

_chroma_client: chromadb.HttpClient | None = None
_vectorstore: Chroma | None = None
_embeddings: HuggingFaceEmbeddings | None = None


def _get_embeddings() -> HuggingFaceEmbeddings:
    """Return a shared embedding model instance (CPU, ~80 MB)."""
    global _embeddings  # noqa: PLW0603
    if _embeddings is None:
        logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
        )
    return _embeddings


def _get_chroma_client() -> chromadb.HttpClient:
    """Return a shared ChromaDB HTTP client."""
    global _chroma_client  # noqa: PLW0603
    if _chroma_client is None:
        logger.info("Connecting to ChromaDB at %s:%s", CHROMADB_HOST, CHROMADB_PORT)
        _chroma_client = chromadb.HttpClient(
            host=CHROMADB_HOST, port=CHROMADB_PORT
        )
    return _chroma_client


def get_vectorstore() -> Chroma:
    """Return a shared LangChain Chroma vectorstore bound to the project collection."""
    global _vectorstore  # noqa: PLW0603
    if _vectorstore is None:
        _vectorstore = Chroma(
            client=_get_chroma_client(),
            collection_name=CHROMA_COLLECTION,
            embedding_function=_get_embeddings(),
        )
        logger.info("Vectorstore ready — collection: %s", CHROMA_COLLECTION)
    return _vectorstore


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def add_documents(docs: list[Document]) -> int:
    """Embed and upsert a list of LangChain Documents into ChromaDB.

    Duplicate detection is based on the ``source_path + chunk_index`` pair
    stored in each document's metadata, so re-processing the same file
    will overwrite (not duplicate) its chunks.

    Args:
        docs: Pre-chunked documents from ``document_processor.process_file``.

    Returns:
        Number of documents successfully added.
    """
    if not docs:
        return 0

    store = get_vectorstore()

    # Build deterministic IDs to allow idempotent upserts
    ids = [
        f"{d.metadata['source_path']}::chunk{d.metadata['chunk_index']}"
        for d in docs
    ]

    store.add_documents(documents=docs, ids=ids)
    logger.info("Upserted %d chunks into ChromaDB.", len(docs))
    return len(docs)


def similarity_search(query: str, k: int = 5) -> list[Document]:
    """Retrieve the top-k most relevant chunks for a natural-language query.

    Args:
        query: Search query string.
        k: Number of results to return.

    Returns:
        List of matching ``Document`` objects, sorted by relevance.
    """
    store = get_vectorstore()
    results = store.similarity_search(query, k=k)
    logger.debug("Search for '%s' returned %d results.", query[:60], len(results))
    return results
