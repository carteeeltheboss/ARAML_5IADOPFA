#  Personal Assistant MARL: Your Autonomous AI Twin

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model%20Hub-yellow?logo=huggingface)](https://huggingface.co/carteeeltheboss)

Welcome to the **Personal Assistant MARL** repository! This project is a Multi-Agent Reinforcement Learning (MARL) based digital twin. Instead of just answering questions, this AI learns your "vibe," mimics your behavior, reads your handwritten notes, and takes autonomous actions on your behalf—all running entirely locally for maximum privacy.

**Built by:** Karim HANFAOUI (@carteeeltheboss) & Imane Kafif | **Institution:** EMSI (Class 5IADO-G2)

---

##  Core Features

*   **The "Vibe Check" Memory (Behavioral RL):** Using Direct Preference Optimization (DPO), the AI learns your communication style and preferences over time. It adapts to be as concise, detailed, or casual as you are.
*   **Auto-Pilot for Your Chores (Multi-Agent System):** Powered by a crew of specialized AI agents, the system breaks down complex tasks, plans steps, and executes code or API calls automatically to achieve your goals.
*   **The "Brain Dump" Zone (RAG & OCR):** Drop any file—Word documents, PDFs, or even photos of messy handwritten notes. The system uses local OCR and Vector Databases to read, understand, and recall this information instantly.
*   **Dual-Window Interface:** A clean, two-screen UI. One side shows the "brain" at work (agent logs, thinking steps, document processing), while the other side offers a seamless, distraction-free chat experience.

##  Technology Stack

*   **Frontend / UI:** [Streamlit](https://streamlit.io/) (for the dual-window layout)
*   **Agent Orchestration:** [CrewAI](https://www.crewai.com/) / [LangChain](https://python.langchain.com/)
*   **Memory & Vector Store:** [ChromaDB](https://www.trychroma.com/)
*   **Vision & OCR:** Tesseract / Qwen-VL (for reading images)
*   **LLM Engine:** Local Quantized Models (Qwen2.5 / DeepSeek-R1)
*   **Reinforcement Learning:** Hugging Face `TRL` (LoRA/DPO for behavior tuning)

##  Installation & Setup

Ensure you have Python 3.10+ installed and a machine with a dedicated GPU (minimum 8GB VRAM recommended for local inference).

**1. Clone the repository:**
```bash
git clone https://github.com/your-repo/marl-assistant.git
cd marl-assistant
```

**2. Create a virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`
```

**3. Install dependencies:**
```bash
pip install -r requirements.txt
```

**4. Set up OCR (Tesseract):**
*   **Ubuntu/Debian:** `sudo apt-get install tesseract-ocr`
*   **Windows:** Download from [UB-Mannheim/tesseract](https://github.com/UB-Mannheim/tesseract/wiki) and add to system PATH.

##  Running the Application

To launch the dual-window interface, simply run the Streamlit app:

```bash
streamlit run app.py
```

##  Model Weights

The custom LoRA adapters and fine-tuned model weights for this project will be hosted on Hugging Face. 
Check out the repository here: [carteeeltheboss on Hugging Face](https://huggingface.co/carteeeltheboss)

##  Authors

*   **Karim HANFAOUI** - [carteeeltheboss](https://github.com/carteeeltheboss)
*   **Imane Kafif** 

*Project supervised by Mme. Kaoutar Karboub (EMSI, Academic Year 2026-2027).*