# Architectural & Technical Decision Records (ADR)

**Project:** Personal Assistant MARL  
**Authors:** Karim HANFAOUI & Imane Kafif (EMSI 5IADO-G2)  
**Supervisor:** Mme. Kaoutar Karboub  

---

## ADR-001: Academic Framing of Multi-Agent Reinforcement Learning (MARL)
- **Status:** Accepted
- **Context:** The project title references MARL. Often, LLM multi-agent systems claim "reinforcement learning" loosely without having an actual policy update loop, or confuse offline preference optimization (DPO) with online policy optimization.
- **Decision:** Explicitly separate and implement two distinct learning loops:
  1. **Learned Multi-Agent Coordination Policy (Real RL):** An online contextual bandit (LinUCB / Thompson Sampling) that observes query/document/history context features and selects routing actions (`direct`, `rag`, `action_plan`) or sub-agent execution paths, updated from logged reward signals ($r = f(\text{feedback}, \text{success}, \text{latency})$).
  2. **Behavioral Alignment (RLHF family / DPO):** Direct Preference Optimization with LoRA adapters for personal tone and style adaptation.
- **Alternatives Considered:** 
  - Pure static prompt routing (no learning, fails academic MARL criteria).
  - Full multi-agent PPO from scratch (unrealistic to converge reliably on an 8 GB VRAM local machine during an interactive session).
- **Consequences:** Accurate academic claim, verifiable learning curves (regret reduction), and feasible local convergence.

---

## ADR-002: LLM Runtime & Model Sizing for 8 GB VRAM
- **Status:** Accepted
- **Context:** Development and target deployment rely on an NVIDIA RTX 4070 (8 GB VRAM) running locally. Loading unquantized 7B/13B models causes CUDA OOM during context generation or leaves zero memory for vector embeddings and UI.
- **Decision:** Standardize on **Ollama** running `qwen2.5:7b-instruct` (4-bit quantized ~4.7 GB). All model choices, temperatures, and timeouts are externalized into `configs/models.yaml`.
- **Alternatives Considered:** 
  - `vLLM` or raw Hugging Face `transformers` inference (higher baseline VRAM overhead).
  - Cloud APIs (violates strict local-first privacy rule).
- **Consequences:** Fast local token generation (<30 ms TTFT), predictable memory footprint leaving >3 GB VRAM free, and reproducible environment.

---

## ADR-003: Agent Orchestration Engine
- **Status:** Accepted
- **Context:** Frameworks like CrewAI or AutoGen can introduce heavy dependencies, telemetry, breaking API shifts, or brittle function-calling loops when paired with smaller local quantized LLMs.
- **Decision:** Build a typed, resilient agent layer in `core/agents/` implementing the 4 core academic roles (**Researcher**, **Planner**, **Executor**, **Critic**) with an explicit `EventBus`, tool whitelist, and step limit, while keeping compatibility with AutoGen/CrewAI conceptual abstractions.
- **Alternatives Considered:** Unconstrained AutoGen group chat (frequently loops on 7B models without converging on structured outputs).
- **Consequences:** Deterministic error handling, auditability in the UI "brain" pane, and rock-solid unit testing with `MockLLM`.

---

## ADR-004: Ingestion Pipeline & Safe Document Parsing
- **Status:** Accepted
- **Context:** User notes arrive in diverse formats: structured PDFs, Word documents, text/markdown, and handwritten photos.
- **Decision:** Use PyMuPDF (`fitz`) for fast PDF parsing, `python-docx` for Word documents, and Tesseract with image preprocessing (denoising, grayscale, deskew) for scans/images. Compute SHA-256 hashes of input files to guarantee idempotent re-ingestion. Ensure retrieved text is tagged strictly as data (never executable instructions) to prevent indirect prompt injection.
- **Alternatives Considered:** Cloud OCR or heavyweight OCR pipelines (unsuitable for private local runs).
- **Consequences:** Zero external dependencies, fast document ingestion, and hardened RAG security.
