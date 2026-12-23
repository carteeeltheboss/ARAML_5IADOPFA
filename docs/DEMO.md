# Academic Defense Demonstration (5 minutes)

**Project:** Personal Assistant MARL

**Presenters:** Karim Hanfaoui and Imane Kafif

**Institution:** EMSI, 5IADO-G2

**Supervisor:** Mme. Kaoutar Karboub

Open the [defense slides](../tex/presentation.pdf). The [Beamer source](../tex/presentation.tex)
can be rebuilt with `make tex` or Tectonic.

## Before the defense

- Start llama-server with the existing Qwen2.5-Coder-7B-Instruct GGUF and start Streamlit as described in the [Windows setup](../README.md). Open http://127.0.0.1:8501.
- Send a short prompt in **Chat** to confirm that the active model is Qwen.
- Prepare the project presentation PDF and an anonymized note you can read yourself. Include one question with a known answer and one whose answer is absent. For handwritten text, compare the extracted snippet with the original beforehand.
- Choose a fresh workspace filename for the demo. The workspace file tool creates new files and preserves existing ones.

## 0:00–0:45 · Local chat and trace

Send a question in **Chat**. Point to the response on the right and the route and completion events on the left.

> « Nous exécutons Qwen localement sur ce PC. Le panneau de gauche affiche les événements observables de la requête, tels que le mode sélectionné, la recherche documentaire et les appels d’outils. »

## 0:45–2:15 · Document search and OCR

Select **Ask documents**, upload the PDF, and click **Index documents**. Ask “Who is the academic supervisor listed on the title page of the presentation?” Open **Sources** and compare the filename and page with the original.

Upload and index the note. Ask for a detail present only in the note and verify it against the source. Then ask for a detail absent from the indexed files. The expected behavior is an explicit statement that the information could not be found.

> « On extrait le texte des PDF et on utilise Tesseract pour les images et les pages numérisées. La réponse est produite à partir de passages récupérés dans ChromaDB. Ici, nous vérifions le passage et la page de la source. »

## 2:15–3:25 · Workspace agent

Select **Workspace task** and ask “Create the workspace file soutenance_demo.txt. Write exactly the text ARAML-DEFENSE-2026.” Use a fresh filename if that one exists. Show the plan and tool result in the trace, then open the actual file under `data/workspace/` and confirm its contents.

> « Le modèle propose un plan, l’exécuteur appelle un outil du dossier de travail, puis le critique vérifie le résultat. La trace et le fichier permettent de contrôler l’action. »

## 3:25–4:15 · Persistent feedback

Open **Feedback** below a real response and enter your correction. Save the correction, open a fresh app session, and choose **Export preference pairs**. Inspect the new line in `data/prefs.jsonl` and point out its `prompt`, `chosen`, and `rejected` fields.

> « La correction est conservée dans SQLite et exportée comme paire de préférences. Cette étape constitue un jeu de données pour un futur entraînement DPO. »

## 4:15–5:00 · Evidence and remaining work

- The Windows rehearsal indexed the full presentation and found its supervisor on page 1. It also returned the expected facts from a rendered handwriting-style JPEG and a French raster-only PDF page. The image fixtures demonstrate the OCR path. Test the note you plan to show before presenting.
- The live demo exercises local generation, file indexing, OCR, page citations, scoped workspace actions, and persisted preference export.
- The saved retrieval benchmark measures retrieval and uses a text-overlap proxy for grounding. The OCR benchmark applies synthetic noise to text. A representative handwritten-note error rate remains to be measured.
- The agent benchmark invokes preselected tools directly. The live file-creation exercise checks the planner-to-tool path separately.
- LinUCB and Thompson Sampling were compared in a synthetic environment. The live **Auto (chat or documents)** mode uses LinUCB with saved ratings. Workspace actions are available through **Workspace task**.
- The LoRA/DPO script simulates the loss with synthetic log probabilities. The VRAM figure is an estimate. Trained adapter weights, measured VRAM, and a held-out win rate remain future work.
