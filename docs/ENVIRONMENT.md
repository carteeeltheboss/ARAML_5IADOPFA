# Environment Detection & Hardware Specification

**Generated on:** 2026-11-02  
**Project:** Personal Assistant MARL (EMSI 5IADO-G2)

---

## 1. Host Hardware & Operating System

| Component | Detected Specification |
|---|---|
| **Operating System** | Windows 11 (Dev Host) / Debian 13 "Trixie" (Deployment Target) |
| **CPU Architecture** | x86_64 |
| **System RAM** | 32 GB (34,045,112,320 bytes) |
| **Primary GPU** | NVIDIA GeForce RTX 4070 Laptop GPU |
| **VRAM Capacity** | 8,188 MiB (~8 GB) |
| **NVIDIA Driver** | 596.20 |
| **CUDA Runtime** | 13.2 (Driver API) / 12.6 (PyTorch cu126) |

---

## 2. Runtimes & Toolchains

| Tool | Status / Version | Path |
|---|---|---|
| **Python** | 3.12.10 | `C:\Users\Karim\AppData\Local\Programs\Python\Python312\python.exe` |
| **pip** | 25.0.1 | Python 3.12 site-packages |
| **PyTorch** | 2.14.1+cu126 | GPU acceleration verified (CUDA available) |
| **Ollama** | Installed | `C:\Users\Karim\AppData\Local\Programs\Ollama\ollama.exe` |
| **LaTeX** | TeXLive 2026 | `pdflatex`, `xelatex`, `latexmk` verified functional |
| **Tesseract OCR** | Supported via Docker (`/usr/bin/tesseract`, eng+fra+ara) & configurable host binary path |
| **Git** | Working tree clean, SSH remote authenticated (`origin: carteeeltheboss/ARAML_5IADOPFA.git`) |

---

## 3. Detected Local Ollama Models

| Model Tag | Size | Role / Compatibility |
|---|---|---|
| `qwen2.5:7b-instruct` | 4.7 GB | **Primary Generation LLM** (Fits within 8 GB VRAM budget with ~3.4 GB headroom for context/KV cache) |
| `bge-m3:latest` | 1.2 GB | **Primary Embedding Model** (Multilingual, dense+sparse support) |
| `gemma4:latest` | 6.6 GB | Alternative reasoning/evaluation judge |
| `qwen3.8:27b` | 17 GB | Offloaded/quantized evaluation model |

---

## 4. Model Size Selection Strategy

1. **Generation (Default):** `qwen2.5:7b-instruct` (or `qwen2.5:3b` for ultra-low latency tests). At ~4.7 GB VRAM, it leaves ample headroom for concurrent ChromaDB operations and vector distance calculations.
2. **Embeddings (Configurable):** 
   - Ollama `bge-m3` or local `sentence-transformers` (`all-MiniLM-L6-v2` / `BAAI/bge-small-en-v1.5`).
   - Embedding inference runs on CPU or fast batch GPU without competing for LLM VRAM.
3. **Configuration:** All model names, context windows, temperatures, and timeouts are externalized into `configs/models.yaml` (never hard-coded in Python source).
