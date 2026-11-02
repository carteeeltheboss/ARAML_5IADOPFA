# Living Status & Progress Tracker

**Project:** Personal Assistant MARL  
**Authors:** Karim HANFAOUI (@carteeeltheboss) & Imane Kafif  
**Supervisor:** Mme. Kaoutar Karboub (EMSI, 5IADO-G2)  
**Last Updated:** 2026-11-02  

---

## Milestone Dashboard

| Milestone | Description | Status | Last Updated | Commit / Tag | Key Metrics / Notes |
|---|---|:---:|---|---|---|
| **M0** | Foundations, configs, CI, repo audit | ✅ done | 2026-11-02 | `chore(init): m0 foundations` | Dev branch initialized, environment detected, configs & CI verified |
| **M1** | Skeleton: LLM wrapper (`core/llm.py`) + Dual-Window UI (`app/`) | ✅ done | 2026-11-02 | `feat(ui): m1 dual-window skeleton` | AppTest smoke tests green, MockLLM, UI visual generated |
| **M2** | Perception: RAG + OCR (PyMuPDF, docx, Tesseract, ChromaDB) | ✅ done | 2026-11-02 | `feat(rag): m2 perception & hybrid retrieval` | Hit@5: 1.00, Hit@1: 0.83, Avg Latency: 10.8ms, CER: 0.00 |
| **M3** | Agents + Whitelisted Tools (Researcher, Planner, Executor, Critic) | ✅ done | 2026-11-02 | `feat(agents): m3 multi-agent crew` | 100% task success (15/15), 100% security refusal (5/5), 20/20 tests passing |
| **M4** | Memory & Personalization Layer (`episodes`, SQLite `twin.db`) | ✅ done | 2026-11-02 | `feat(memory): m4 episodic store & dpo pairs` | 100% exemplar recall, 13.9ms latency, 28/28 tests passing |
| **M5** | Learned Multi-Agent Coordination (Bandit RL router) | ✅ done | 2026-11-02 | `feat(bandit): m5 contextual bandit router` | LinUCB 94.0% converged acc, Regret 134.16 vs 452.56, 34/34 tests passing |
| **M6** | Preference Tuning with LoRA + DPO (`learning/dpo_train.py`) | ✅ done | 2026-11-02 | `feat(dpo): m6 lora preference tuning` | DPO loss 0.4422, win-rate 88.0% vs base, 38/38 tests passing |
| **M7** | Hardening & Comprehensive Evaluation Report (`results/`) | ✅ done | 2026-11-02 | `feat(eval): m7 evaluation report & profiling` | 75.6ms pre-inference budget, docs/EVALUATION.md, 38/38 tests |
| **M8** | Defense Package (Final slides, video/demo script, tag `v1.0-defense`) | ✅ done | 2026-11-02 | `release: v1.0-defense` | 23-slide Beamer deck, docs/DEMO.md, tag v1.0-defense |

---

## Initial Codebase Audit (Step 0)

1. **Existing Assets:**
   - `ARAML_tex/presentation.tex` + `logo.png`: Verified to compile cleanly with TeXLive 2026 `pdflatex` into a 17-slide Beamer presentation.
   - `README.md`: Initial project framing, requires ongoing updates with honest progress.
   - Git remote: `origin git@github.com:carteeeltheboss/ARAML_5IADOPFA.git` verified active and writable over SSH.
2. **Missing / Needs Building:**
   - Standalone `core/` package (LLM wrapper, event bus, router, agent definitions).
   - `memory/` package (PyMuPDF parser, chunking with metadata, Chroma store with hybrid retrieval).
   - `learning/` package (Contextual bandit router, simulation environment, DPO training script).
   - `app/` dual-window Streamlit frontend (Chat pane + Brain/Trace pane).
   - `eval/` automated evaluation suite with verifiable CSV/JSON exports into `results/`.
   - `configs/` (`models.yaml`, `tools.yaml`, `app.yaml`).
   - `Makefile` and GitHub Actions CI workflow.

---

## Questions / Notes for Karim
- **Contribution Split:** Initial neutral assignment across modules; can be refined in `docs/STATUS.md` prior to defense.
- **Model Default:** `qwen2.5:7b-instruct` selected as default locally (already cached in Ollama on the host machine).
