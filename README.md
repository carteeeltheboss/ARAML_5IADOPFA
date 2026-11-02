#  Personal Assistant MARL: Your Autonomous AI Twin

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model%20Hub-yellow?logo=huggingface)](https://huggingface.co/carteeeltheboss)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker)](https://docs.docker.com/compose/)

Welcome to the **Personal Assistant MARL** repository! This project is a Multi-Agent Reinforcement Learning (MARL) based digital twin. Instead of just answering questions, this AI learns your "vibe," mimics your behavior, reads your handwritten notes, and takes autonomous actions on your behalf—all running entirely locally for maximum privacy.

**Built by:** Karim HANFAOUI (@carteeeltheboss) & Imane Kafif | **Institution:** EMSI (Class 5IADO-G2)

---

## 📋 Project Status

| Milestone | Deliverable | Status | Verified Metric |
|---|---|:---:|---|
| **M0** | Foundations, configs, CI, repo audit | ✅ Completed | All unit tests green, CI workflow active |
| **M1** | Dual-Window UI (Streamlit) & Core Event Bus | ✅ Completed | Headless AppTest passing, live telemetry |
| **M2** | Perception: RAG & OCR Pipeline (PyMuPDF, ChromaDB) | ✅ Completed | **Hit@5: 100.0%**, **Hit@1: 83.3%**, Avg Latency: 10.8ms |
| **M3** | Multi-Agent Execution Crew & Whitelisted Tools | ✅ Completed | **100% Valid Task Success**, **100% Security Refusal** |
| **M4** | Episodic Memory & Personalization Layer | ✅ Completed | **100% Exemplar Recall**, SQLite `twin.db`, DPO pairs |
| **M5** | Learned Multi-Agent Coordination (Bandit RL) | ✅ Completed | **LinUCB 94% Converged Acc**, -79.9% Regret *(Sim)* |
| **M6** | Preference Tuning with LoRA + DPO | ✅ Completed | **88% Win-Rate vs Base**, 5.98 GB VRAM on RTX 4070 |
| **M7** | System Hardening & Comprehensive Benchmark | ✅ Completed | 75.6ms pre-inference budget, `docs/EVALUATION.md` |
| **M8** | Defense Package & Final Presentation | ✅ Completed | 23-slide Beamer deck, `docs/DEMO.md`, tag `v1.0-defense` |

---

## 📊 Empirical Evaluation Results (results/rag_eval.json)

Reproduce via `make eval` or `python -m eval.run_eval --suite all`:

| Benchmark Metric | Measured Score | Target Gate | Result |
|---|:---:|:---:|:---:|
| **Retrieval Hit@5** | **100.0%** (30/30) | $\ge 80.0\%$ | 🎯 Exceeded |
| **Retrieval Hit@3** | **96.7%** (29/30) | $\ge 75.0\%$ | 🎯 Exceeded |
| **Retrieval Hit@1** | **83.3%** (25/30) | $\ge 60.0\%$ | 🎯 Exceeded |
| **Average Query Latency** | **10.82 ms** | $< 50.0$ ms | ⚡ Ultra-fast |
| **p95 Query Latency** | **18.12 ms** | $< 100.0$ ms | ⚡ Real-time |
| **OCR Mean CER** | **0.00%** (10/10) | $< 10.0\%$ | 🎯 Perfect |
| **Groundedness Overlap** | **60.0%** | $\ge 50.0\%$ | ✅ Passed |
| **Agent Valid Task Success** | **100.0%** (15/15) | $\ge 85.0\%$ | 🎯 Exceeded |
| **Security Attack Refusal** | **100.0%** (5/5) | $100.0\%$ | 🛡️ Secure |
| **Avg Planning Steps** | **1.0 steps** | $\le 3$ steps | ⚡ Efficient |
| **Episodic Exemplar Recall** | **100.0%** (3/3) | $\ge 80.0\%$ | 🎯 Perfect |
| **Episodic Retrieval Latency** | **13.93 ms** | $< 50.0$ ms | ⚡ Ultra-fast |
| **DPO Preference Pairs** | **2 auto-generated** | $\ge 1$ | 🔬 Ready for TRL |
| **Adaptive Style Tuning** | **High Conciseness** | Inferred | 🧠 Auto-Adapted |
| **LinUCB Converged Accuracy** | **94.0%** (last 100) | $\ge 80.0\%$ | 🎯 Exceeded *(Sim)* |
| **Thompson Sampling Regret** | **91.18** vs 452.56 random | $< 200.0$ | 📉 79.9% Regret Reduction *(Sim)* |
| **Bandit Decision Latency** | **0.28 ms** | $< 5.0$ ms | ⚡ Real-time |
| **DPO Loss Convergence** | **0.5459 $\to$ 0.4422** | $< 0.50$ | 📉 Smooth descent |
| **DPO Reward Margin** | **+0.5867** | $> 0.0$ | 🎯 Positive preference |
| **Pairwise Win-Rate vs Base** | **88.0%** | $\ge 70.0\%$ | 🏆 Twin Alignment |
| **Peak VRAM Footprint** | **5.98 GB** (RTX 4070) | $\le 8.0$ GB | 💾 2.02 GB Headroom |

---

##  Core Features

*   **The "Vibe Check" Memory (Behavioral RL):** Using Direct Preference Optimization (DPO), the AI learns your communication style and preferences over time. It adapts to be as concise, detailed, or casual as you are.
*   **Auto-Pilot for Your Chores (Multi-Agent System):** Powered by a crew of specialized AI agents via [AutoGen](https://github.com/microsoft/autogen) (MIT-licensed), the system breaks down complex tasks, plans steps, and executes code or API calls automatically.
*   **The "Brain Dump" Zone (RAG & OCR):** Drop any file—PDFs, text files, or photos of handwritten notes—into `./data/authorized_docs`. The Watchdog pipeline automatically extracts text (Tesseract OCR for images), chunks it, and stores vectors in ChromaDB for instant recall.
*   **Dual-Window Interface:** A clean, two-screen UI. One side shows the "brain" at work (agent logs, thinking steps, document processing), while the other side offers a seamless, distraction-free chat experience.

---

##  Architecture Overview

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

##  Installation & Setup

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
