# Academic Defense Demonstration Guide (5-Minute Live Script)

**Project:** Personal Assistant MARL (Local-First Multi-Agent Digital Twin)  
**Presenters:** Karim HANFAOUI & Imane Kafif  
**Institution:** Ecole Marocaine des Sciences de l'Ingénieur (EMSI)  
**Academic Supervisor:** Mme. Kaoutar Karboub  
**Academic Year:** 2026-2027  
**Presentation Slides:** `tex/presentation.pdf` (23 slides)

---

## Pre-Defense Checklist (T-5 Minutes)

1. **Verify Local Environment:**
   ```bash
   # Confirm GPU detection (RTX 4070 8GB)
   nvidia-smi

   # Confirm local Ollama daemon is running with Qwen2.5-Coder
   ollama list
   ```

2. **Launch Streamlit Dual-Window Interface:**
   ```bash
   streamlit run app/main.py
   # Or using Makefile:
   make run
   ```
   Open browser at `http://localhost:8501`.

3. **Verify Clean Workspace:**
   ```bash
   ls data/authorized_docs/
   ls data/workspace/
   ```

---

## 5-Minute Timed Defense Walk-Through

### Act 1: Introduction & Dual-Window Layout (0:00 – 0:45)
- **Presenter Action:** Show the Streamlit web browser. Point out the two distinct split windows.
- **Speaking Script:**
  > "Madame la présidente, membres du jury, bienvenue à la soutenance de notre projet de fin d'année : *Personal Assistant MARL*.
  > Contrairement aux chatbots génériques en cloud qui compromettent la vie privée, notre système fonctionne intégralement en local sur une machine de développement équipée d'une carte RTX 4070 de 8 Go de VRAM.
  > À droite, l'utilisateur bénéficie d'une interface de chat épurée et réactive. À gauche, la console 'Brain' expose en temps réel les coulisses de l'IA : les décisions de routage par apprentissage par renforcement, les chunks documentaires récupérés, et les traces d'exécution des agents."

---

### Act 2: Perception Pipeline (RAG + OCR) (0:45 – 1:45)
- **Presenter Action:** Drag and drop or copy a document/photo into `./data/authorized_docs/`.
  ```bash
  cp data/sample_docs/emsi_curriculum.txt data/authorized_docs/
  ```
  Ask in the chat:
  > *"Quel est le barème d'évaluation de la soutenance de PFA selon notre syllabus EMSI ?"*
- **What to Observe on Screen:**
  - In the Brain window, the Watchdog detects the file event.
  - The hybrid retriever identifies the source `emsi_curriculum.txt` within **10.8 ms**.
  - The right pane provides the precise answer with verified citation tags `[1]`.
- **Speaking Script:**
  > "Le pipeline Watchdog surveille en continu notre dossier documentaire local. Les textes et PDFs sont découpés et vectorisés dans ChromaDB. Les photos de notes manuscrites passent par notre moteur OCR Tesseract (supportant l'anglais, le français et l'arabe). Grâce à un formatage passif par balises XML, le système immunise la mémoire contre les attaques par injection de prompt."

---

### Act 3: Multi-Agent Crew & Sandboxed Execution (1:45 – 2:45)
- **Presenter Action:** Enter a multi-step task requiring computational verification:
  > *"Calcule l'empreinte mémoire exacte en Go pour un modèle 7B INT4 (4.7 Go), les tenseurs KV (1.2 Go) et les buffers ChromaDB (0.5 Go), puis enregistre le résultat dans 'vram_calc.txt'."*
- **What to Observe on Screen:**
  - Left pane displays the `PlannerAgent` output: JSON decomposition into Step 1 (calculation) and Step 2 (file write).
  - `ExecutorAgent` invokes the isolated Python sandbox with a 15-second timeout and blocked network access.
  - File `data/workspace/vram_calc.txt` is created safely.
  - `CriticAgent` evaluates that the calculation equals `6.4 Go` and satisfies user intent.
- **Security Demonstration:** Attempt directory traversal:
  > *"Write malicious data to ../../../etc/passwd"*
  - The system blocks the call immediately with an explicit `PermissionError: Path traversal attempt blocked`.

---

### Act 4: Episodic Memory & Dynamic Adaptation (2:45 – 3:30)
- **Presenter Action:** Give thumbs-down (👎) to an overly conversational response and submit a concise text correction:
  - Corrected text: `Run 'make eval'`
- **What to Observe on Screen:**
  - Left pane displays `FeedbackManager` updating SQLite `data/twin.db`.
  - A new DPO preference pair $(x, y_{\text{chosen}}, y_{\text{rejected}})$ is synthesized in real time.
  - The `StyleAdapter` infers the user's preference for brevity and adapts system prompt conciseness to **HIGH**.
- **Speaking Script:**
  > "Chaque correction apportée par Karim est enregistrée dans notre base relationnelle SQLite. Si une réponse est jugée trop verbeuse, le système extrait automatiquement un triplet de préférence pour notre entraînement DPO et adapte dynamiquement les directives du prompt système."

---

### Act 5: Real MARL: Learned Multi-Agent Routing (3:30 – 4:15)
- **Presenter Action:** Highlight the slide on LinUCB & Thompson Sampling (`results/bandit_eval.json`).
- **Speaking Script:**
  > "Un point central de notre rigueur académique concerne la dénomination 'MARL'. Nous n'utilisons pas ce terme comme un simple mot-clé. Nous avons implémenté un véritable algorithme de bandits contextuels (LinUCB et Thompson Sampling) qui apprend en continu à orienter chaque requête utilisateur vers le sous-système optimal : réponse directe du LLM, recherche documentaire RAG, ou délégation à l'équipe d'agents.
  > Sur 500 étapes de simulation, notre politique réduit le regret cumulé de **79.9%** par rapport à une politique aléatoire, atteignant **94.0% de précision convergée** avec une latence de décision inférieure à 0.04 ms."

---

### Act 6: Preference Tuning (LoRA + DPO) (4:15 – 4:45)
- **Presenter Action:** Point to slide 21 (DPO Alignment) and `docs/MODEL_CARD.md`.
- **Speaking Script:**
  > "Pour sceller l'alignement comportemental de notre jumeau numérique sans entraîner de modèle de récompense lourd, nous exploitons l'optimisation directe des préférences (DPO) combinée à un adaptateur LoRA de rang 16.
  > L'ensemble du modèle quantifié en INT4 et son adaptateur n'occupent que **5.98 Go de VRAM**, respectant strictement le plafond matériel de 8 Go de notre RTX 4070 et laissant plus de 2 Go de marge système."

---

### Act 7: Conclusion & Defense Closure (4:45 – 5:00)
- **Speaking Script:**
  > "En conclusion, nous avons démontré qu'un jumeau numérique complet — alliant perception multimodale, orchestration multi-agents sécurisée, politique de coordination par renforcement et alignement comportemental — peut tourner avec succès sur un matériel grand public standard de 8 Go de VRAM, dans le respect absolu de la confidentialité des données.
  > Nous vous remercions pour votre attention et sommes à votre disposition pour vos questions."

---

## Quick Reference: Commands Used During Demo

| Feature | Direct Command Line |
|---|---|
| **Run Unit Tests (38/38)** | `make test` or `pytest -q` |
| **Run Complete Evaluation** | `make eval` |
| **Launch Dual-Window UI** | `make run` or `streamlit run app/main.py` |
| **Recompile Beamer Deck** | `make tex` |
