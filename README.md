#  Personal Assistant MARL: Your Autonomous AI Twin

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model%20Hub-yellow?logo=huggingface)](https://huggingface.co/carteeeltheboss)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker)](https://docs.docker.com/compose/)

Personal Assistant MARL is a local assistant for chat, document questions, and workspace tasks. It runs in Streamlit and shows request activity alongside the conversation.

**Authors:** Karim Hanfaoui and Imane Kafif (EMSI, 5IADO-G2)

Start with the [Windows setup](#local-development-without-docker). The [defense slides](tex/presentation.pdf) and [demo script](docs/DEMO.md) cover the tested workflows.

## What runs locally

| Mode or feature | Behavior |
|---|---|
| Chat | Sends the conversation to the selected local model. The Windows rehearsal used llama-server with Qwen2.5-Coder-7B-Instruct. |
| Ask documents | Indexes uploaded PDFs, Word files, text, and images. Answers can include file and page citations. Scanned pages and images use Tesseract. |
| Workspace task | Runs a planner, executor, and critic with access to workspace files and scratchpad notes. File creation preserves existing files. |
| Auto | Uses LinUCB and saved ratings to choose between chat and document search. |
| Feedback | Stores ratings and corrections in SQLite and exports JSONL preference pairs. |

## Evaluation scope

The local rehearsal verified chat, PDF citations, English and French OCR fixtures, workspace file creation, automatic route selection from feedback, and preference export. The OCR fixtures do not establish handwriting accuracy for real notes.

The archived retrieval report uses an earlier ranking configuration and a text-overlap grounding proxy. The OCR report uses synthetic text noise, the agent report calls preselected tools, and the bandit report compares policies in simulation. The DPO script runs a loss simulation. Its old win rate was a preset value, and its VRAM figure was an estimate. This checkout contains no trained DPO adapter.

## Docker Compose Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                     Docker Compose Stack                            │
│                                                                     │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────────────────────┐ │
│  │   ChromaDB   │  │    Ollama    │  │        marl-app            │ │
│  │  :8000       │  │   :11434    │  │  Streamlit :8501           │ │
│  │  (Vectors)   │  │  RTX 4070   │  │  Tesseract OCR (eng/fra/ara)│ │
│  └──────┬───────┘  │  Qwen2.5    │  │  LangChain + AutoGen      │ │
│         │          │  Coder 7B   │  │  Watchdog (authorized_docs) │ │
│         │          │  INT4       │  │                            │ │
│         └──────────┴──────┬──────┘  └────────────────────────────┘ │
│                           │                                         │
└───────────────────────────┴─────────────────────────────────────────┘
```

### Tiered Memory System

| Tier | Purpose | Backend |
|---|---|---|
| **Immutable Memory** | Static knowledge graph / system prompt (identity, hardware, academic status) | System prompt + JSON config |
| **Episodic Memory** | Long-term interaction history; LoRA/DPO-tuned periodically | ChromaDB + HuggingFace TRL |
| **Volatile Memory** | Short-term scratchpad for active tasks; cleared on completion | In-memory dict |

### Watchdog RAG & OCR Pipeline

```
 ./data/authorized_docs/
         │
    ┌────┴────┐
    │ Watchdog │ (filesystem events)
    └────┬────┘
         │
    ┌────┴────────────────┐
    │ Is it an image?     │
    │ (.png/.jpg/.bmp...) │
    └────┬──────────┬─────┘
        YES         NO
         │          │
    ┌────┴────┐  ┌──┴──────────┐
    │Tesseract│  │ pypdf /     │
    │  OCR    │  │ text loader │
    └────┬────┘  └──┬──────────┘
         │          │
    ┌────┴──────────┴────┐
    │ RecursiveCharText   │
    │ Splitter (512/64)   │
    └────────┬────────────┘
             │
    ┌────────┴────────┐
    │ all-MiniLM-L6-v2│ (CPU embeddings, ~80 MB)
    └────────┬────────┘
             │
    ┌────────┴────────┐
    │    ChromaDB     │ (idempotent upsert)
    └─────────────────┘
```

---

##  Technology Stack

| Layer | Technology |
|---|---|
| **Frontend / UI** | [Streamlit](https://streamlit.io/) (dual-window layout) |
| **Agent Orchestration** | [AutoGen](https://github.com/microsoft/autogen) (MIT) / [LangChain](https://python.langchain.com/) |
| **Memory & Vector Store** | [ChromaDB](https://www.trychroma.com/) (Docker service, persistent) |
| **Vision & OCR** | [Tesseract](https://github.com/tesseract-ocr/tesseract) + [pytesseract](https://pypi.org/project/pytesseract/) (eng/fra/ara) |
| **LLM Engine** | [Ollama](https://ollama.com/) — Qwen2.5-Coder 7B INT4 (GPU-accelerated) |
| **Embeddings** | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (~80 MB, CPU) |
| **Reinforcement Learning** | Hugging Face `TRL` (LoRA/DPO — Phase 4) |
| **File Monitoring** | [Watchdog](https://pypi.org/project/watchdog/) (background folder watcher) |
| **Containerization** | Docker + Docker Compose (managed via Portainer) |

---

## Docker Compose Setup

### Prerequisites

| Requirement | Version |
|---|---|
| Docker Engine + Docker Compose | 24+ / v2+ |
| NVIDIA Container Toolkit | Latest (for GPU passthrough) |
| Debian Server | 13 (Trixie) |
| GPU | RTX 4070 (8 GB VRAM) |

### 1. Clone the repository

```bash
git clone https://github.com/carteeeltheboss/ARAML_5IADOPFA.git
cd ARAML_5IADOPFA
```

### 2. Configure environment variables

```bash
cp .env.example .env
# Edit .env to adjust model names, ports, or chunking parameters
```

### 3. Launch the Docker stack

```bash
docker compose up -d --build
```

This starts three services:

| Service | Port | Purpose |
|---|---|---|
| `marl-chromadb` | `8000` | Persistent vector store |
| `marl-ollama` | `11434` | GPU-accelerated LLM inference (Qwen2.5-Coder 7B INT4) |
| `marl-app` | `8501` | Streamlit app + Tesseract OCR + Watchdog pipeline |

### 4. Pull the LLM model (first-time only)

```bash
docker exec -it marl-ollama ollama pull qwen2.5-coder:7b
```

### 5. Verify the stack

```bash
# ChromaDB heartbeat
curl http://localhost:8000/api/v1/heartbeat

# Ollama health
curl http://localhost:11434/

# Streamlit UI
# Open http://localhost:8501 in your browser
```

---

### Using the Watchdog RAG Pipeline

Drop files into `./data/authorized_docs/` and they are automatically ingested:

```bash
# Copy a PDF into the watched folder
cp my_notes.pdf ./data/authorized_docs/

# Copy a photo of handwritten notes
cp lecture_photo.jpg ./data/authorized_docs/

# Run the pipeline manually (one-shot scan)
python -m src.rag.watchdog_pipeline --once

# Run the pipeline in continuous watch mode
python -m src.rag.watchdog_pipeline

# Use polling mode (required for Docker bind-mounts)
python -m src.rag.watchdog_pipeline --poll
```

**Supported file types:**

| Type | Extensions | Processing |
|---|---|---|
| PDF | `.pdf` | pypdf text extraction → chunk → embed |
| Plain text | `.txt`, `.md` | Direct read → chunk → embed |
| Images | `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tiff` | Tesseract OCR (eng+fra+ara) → chunk → embed |

---

### Local Development (without Docker)

On Windows, install the local app dependencies and run the launcher:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-local.txt
.\.venv\Scripts\python.exe scripts/run_local.py
```

The launcher uses the existing Qwen GGUF in Downloads. It reuses a
llama-server serving the matching alias or starts one. Use `--server-exe`
and `--model-file` for other locations. The UI and model server bind to
loopback. The local index and feedback database are stored in `data/chroma`
and `data/twin.db` and survive a restart.

#### Starting both processes manually

For local chat with an existing llama.cpp installation on Windows, start
`llama-server` with your GGUF. Use the same model alias in the server and app.
The following PowerShell commands assume `llama-server.exe` is on your PATH.

```powershell
llama-server.exe -m "$env:USERPROFILE\Downloads\qwen2.5-coder-7b-instruct-q4_k_m.gguf" --host 127.0.0.1 --port 8080 --alias qwen2.5-coder-7b-instruct -ngl 99 -c 4096
```

From the repository, in a second PowerShell window:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "streamlit>=1.38,<2" "requests>=2.31,<3" "pydantic>=2.7,<3" "pyyaml>=6,<7"
$env:LLAMA_SERVER_URL = "http://127.0.0.1:8080/v1"
.\.venv\Scripts\python.exe -m streamlit run app/main.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501. Select **Workspace task** to create a new
text file under `data/workspace`. Use **Feedback** to save an
edited response to SQLite and **Export preference pairs** to export JSONL.
The DPO script demonstrates the loss with simulated inputs. The 88% figure
in the archived DPO report is a preset value, and 5.98 GB is an estimate.
**Auto (chat or documents)** uses LinUCB and saved feedback to select chat
or document search. The archived policy comparison used simulated feedback.

For **Ask documents** on Windows with Python 3.13, install the native wheels:

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: "chromadb>=1,<2" "tokenizers>=0.13.2,<1" "pymupdf>=1.24,<2" "python-docx>=1.1,<2"
```

Chroma downloads its MiniLM ONNX embedding files on first indexing. The
index is stored under `data/chroma` by default. OCR handles images and
scanned PDF pages that lack a text layer. Install Tesseract, then put English
and French data in the project's virtual environment:

```powershell
winget install --exact --id UB-Mannheim.TesseractOCR --source winget
$ocrData = New-Item -ItemType Directory -Force .venv/tessdata
Copy-Item "$env:ProgramFiles\Tesseract-OCR\tessdata\eng.traineddata" $ocrData.FullName
Invoke-WebRequest https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/fra.traineddata -OutFile (Join-Path $ocrData.FullName "fra.traineddata")
```

The app detects the standard Windows installation. Set `TESSERACT_CMD` for
another executable path. On other platforms it uses `tesseract` on PATH.

#### Local evaluation

With llama-server running, verify the live app in two fresh processes:

```powershell
.\.venv\Scripts\python.exe scripts/check_local.py
```

This check uses a temporary index and feedback database. It exercises chat,
PDF citations, OCR, workspace file creation, and Auto routing from saved
feedback after a restart.

Run retrieval against the repository question set with the same ONNX
embedding backend used by the app:

```powershell
.\.venv\Scripts\python.exe -m eval.run_eval --suite rag --rag-local --rag-output "$env:TEMP/araml-retrieval"
```

To measure Tesseract on your own scans, put a JSON manifest next to the images.
Each entry has a relative `filename` and the correct reference `text`.
For example, `[{"filename":"note.png","text":"The meeting is on Thursday."}]`.

```powershell
.\.venv\Scripts\python.exe -m eval.run_eval --suite ocr --ocr-images path/to/manifest.json --ocr-output "$env:TEMP/araml-ocr"
```

The image report includes per-image character error rate and processing time.
The default OCR suite runs the archived synthetic-text experiment.

For the full development and evaluation dependency set:

```bash
python -m venv venv
source venv/bin/activate         # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

You must also install Tesseract system-wide:
*   **Ubuntu/Debian:** `sudo apt-get install tesseract-ocr tesseract-ocr-fra tesseract-ocr-ara`
*   **Windows:** Download from [UB-Mannheim/tesseract](https://github.com/UB-Mannheim/tesseract/wiki) and add to system PATH.

---

##  Environment Variables

| Variable | Default | Description |
|---|---|---|
| `CHROMADB_HOST` | `chromadb` | Hostname of the ChromaDB server |
| `CHROMADB_PORT` | `8000` | ChromaDB API port |
| `CHROMA_COLLECTION` | `marl_docs` | Name of the ChromaDB collection |
| `OLLAMA_HOST` | `http://ollama:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `qwen2.5-coder:7b` | Default model to load |
| `TESSERACT_CMD` | `/usr/bin/tesseract` | Path to the Tesseract binary |
| `TESSERACT_LANG` | `eng+fra+ara` | Tesseract language packs |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformer for embeddings |
| `CHUNK_SIZE` | `512` | Characters per chunk |
| `CHUNK_OVERLAP` | `64` | Overlap between consecutive chunks |
| `WATCHDOG_INBOX` | `/app/data/authorized_docs` | Folder monitored for new documents |
| `WATCHDOG_POLL_INTERVAL` | `2.0` | Polling interval in seconds |

---

##  Project Structure

```
ARAML_5IADOPFA/
├── ARAML_tex/
│   ├── logo.png
│   └── presentation.tex            # LaTeX Beamer presentation
├── data/
│   └── authorized_docs/            # ← DROP FILES HERE for RAG ingestion
│       └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── config.py                    # Central configuration (env vars)
│   └── rag/
│       ├── __init__.py
│       ├── ocr_processor.py         # Tesseract OCR wrapper
│       ├── document_processor.py    # PDF/text/image → chunked Documents
│       ├── vectorstore.py           # ChromaDB client (embed + upsert + search)
│       └── watchdog_pipeline.py     # File watcher (continuous or one-shot)
├── .env.example                     # Environment variable template
├── .gitignore
├── docker-compose.yml               # Full stack: ChromaDB + Ollama + App
├── Dockerfile                       # Application container (Python + Tesseract)
├── requirements.txt                 # Python dependencies
├── README.md
└── LICENSE
```

---

##  Model Weights

The custom LoRA adapters and fine-tuned model weights for this project will be hosted on Hugging Face.
Check out the repository here: [carteeeltheboss on Hugging Face](https://huggingface.co/carteeeltheboss)

---

##  Authors

*   **Karim HANFAOUI** - [carteeeltheboss](https://github.com/carteeeltheboss)
*   **Imane Kafif**

*Project supervised by Mme. Kaoutar Karboub (EMSI, Academic Year 2026-2027).*
