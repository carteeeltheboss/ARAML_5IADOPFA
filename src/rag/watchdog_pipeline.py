# ==============================================================================
# Watchdog RAG Pipeline — Monitors ./data/authorized_docs for new files
# and automatically processes them into ChromaDB.
#
# Usage:
#   python -m src.rag.watchdog_pipeline          (foreground, Ctrl-C to stop)
#   python -m src.rag.watchdog_pipeline --once    (one-shot scan, then exit)
# ==============================================================================

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer
from watchdog.observers.polling import PollingObserver

from src.config import (
    AUTHORIZED_DOCS_DIR,
    SUPPORTED_EXTENSIONS,
    WATCHDOG_POLL_INTERVAL,
)
from src.rag.document_processor import process_file
from src.rag.vectorstore import add_documents

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("watchdog_pipeline")


# ---------------------------------------------------------------------------
# Event handler
# ---------------------------------------------------------------------------

class _DocHandler(FileSystemEventHandler):
    """React to new or modified files inside the authorized docs folder."""

    def on_created(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        self._ingest(Path(event.src_path))

    def on_modified(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        self._ingest(Path(event.src_path))

    # ------------------------------------------------------------------

    @staticmethod
    def _ingest(file_path: Path) -> None:
        """Process a single file end-to-end: load → chunk → embed → store."""
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            logger.debug("Ignoring unsupported file: %s", file_path.name)
            return

        # Small delay to let writes finish (e.g. large PDFs still being copied)
        time.sleep(0.5)

        try:
            docs = process_file(file_path)
            if docs:
                count = add_documents(docs)
                logger.info(
                    "✓ Ingested %s → %d chunks stored in ChromaDB.",
                    file_path.name,
                    count,
                )
        except Exception:
            logger.exception("✗ Failed to ingest %s", file_path.name)


# ---------------------------------------------------------------------------
# One-shot scanner (for the --once flag or initial bootstrap)
# ---------------------------------------------------------------------------

def scan_existing_files() -> int:
    """Walk the authorized docs folder once and ingest every supported file.

    Returns:
        Total number of chunks stored.
    """
    total = 0
    for path in sorted(AUTHORIZED_DOCS_DIR.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            docs = process_file(path)
            if docs:
                total += add_documents(docs)
    return total


# ---------------------------------------------------------------------------
# Continuous watcher
# ---------------------------------------------------------------------------

def start_watcher(*, use_polling: bool = False) -> None:
    """Start a blocking file-system watcher on the authorized docs folder.

    Args:
        use_polling: If True, use a PollingObserver (works on all filesystems
            including Docker bind-mounts). Defaults to native OS events.
    """
    handler = _DocHandler()

    if use_polling:
        observer = PollingObserver(timeout=WATCHDOG_POLL_INTERVAL)
        logger.info("Using PollingObserver (interval=%.1fs)", WATCHDOG_POLL_INTERVAL)
    else:
        observer = Observer()
        logger.info("Using native OS file-system events.")

    observer.schedule(handler, str(AUTHORIZED_DOCS_DIR), recursive=True)
    observer.start()
    logger.info("👁  Watching: %s", AUTHORIZED_DOCS_DIR.resolve())

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Shutting down watcher…")
    finally:
        observer.stop()
        observer.join()


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Watchdog RAG Pipeline — ingest documents into ChromaDB."
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Scan existing files once and exit (no continuous watching).",
    )
    parser.add_argument(
        "--poll",
        action="store_true",
        help="Use polling observer (required for Docker bind-mounts).",
    )
    args = parser.parse_args()

    logger.info("Authorized docs folder: %s", AUTHORIZED_DOCS_DIR.resolve())

    # Always do an initial scan of existing files
    total = scan_existing_files()
    logger.info("Initial scan complete — %d total chunks ingested.", total)

    if args.once:
        logger.info("--once flag set. Exiting.")
        sys.exit(0)

    # Enter continuous monitoring mode
    start_watcher(use_polling=args.poll)


if __name__ == "__main__":
    main()
