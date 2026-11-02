# Perception: Ingestion, OCR & RAG Pipeline

## Document Parsing
- PyMuPDF (fitz): Extracts clean page text from scientific papers, lecture slides, and course syllabi with page-level provenance.
- python-docx: Parses Microsoft Word documents, including headers and tabular notes.
- Plain Text & Markdown: Ingests UTF-8 notes with structure awareness.

## Vision & OCR Engine
Images, scans, and photos of handwritten notes are processed via Tesseract OCR (with languages eng+fra). Before OCR, images pass through OpenCV preprocessing (conversion to grayscale, noise removal, and adaptive binarization).

## Chunking & Idempotency
Documents are chunked into 512 characters with an overlap of 64 characters. Each chunk receives a deterministic ID computed from the SHA-256 hash of the source file: hash::page::chunk_index. This guarantees that re-dropping or re-ingesting a document updates existing records without creating duplicates.

## Prompt Injection Hardening & Absence Handling
Retrieved text chunks are wrapped in <document> data tags. System prompts instruct the LLM to treat these as passive reference data, explicitly ignoring any instructions embedded in documents. If no relevant chunks match a query, the system responds: 'I could not find this in your notes.'
