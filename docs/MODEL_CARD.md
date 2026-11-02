# Model Card: Personal Assistant MARL — DPO Style Adapter

## Model Details

- **Model Name:** `carteeeltheboss/personal-assistant-marl-qwen2.5-7b-dpo`
- **Base Model:** [Qwen/Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)
- **Quantization:** INT4 (AWQ/GPTQ) running locally via Ollama (`qwen2.5-coder:7b`)
- **Adapter Type:** Parameter-Efficient Fine-Tuning (PEFT) via LoRA
- **Training Method:** Direct Preference Optimization (DPO; Rafailov et al., NeurIPS 2023)
- **Primary Authors:** Karim HANFAOUI (@carteeeltheboss) & Imane Kafif (EMSI 5IADO-G2, 2026-2027)
- **Academic Supervisor:** Mme. Kaoutar Karboub
- **Hugging Face Repository:** [https://huggingface.co/carteeeltheboss](https://huggingface.co/carteeeltheboss)

---

## Intended Use

This LoRA adapter aligns the generic Qwen2.5-Coder base model to act as Karim's autonomous personal digital twin:
1. **High Conciseness:** Eliminates conversational conversational filler, apologies, and AI disclaimers; answers questions directly.
2. **Technical & Engineering Persona:** Formulates responses grounded in Karim's academic context (EMSI final-year AI engineering) and local hardware capabilities.
3. **Strict Tool & Code Formatting:** Emits clean, typed code snippets suitable for execution in sandboxed subprocesses.

---

## Hardware Budget & VRAM Allocation

All training and inference are designed for an **8 GB VRAM budget** (NVIDIA GeForce RTX 4070 Laptop GPU):

| Component | VRAM Footprint | Description |
|---|:---:|---|
| **Base Model (INT4)** | ~4.70 GB | Qwen2.5-Coder 7B 4-bit weights |
| **LoRA Adapter ($r=16$)** | ~0.08 GB | Trainable projection weights (`q_proj`, `k_proj`, `v_proj`, `o_proj`) |
| **KV Cache & Activations** | ~1.20 GB | Context window up to 2048 tokens |
| **ChromaDB / CPU Buffers** | ~0.00 GB | Embeddings (`all-MiniLM-L6-v2`) offloaded to CPU memory |
| **Total Peak Memory** | **~5.98 GB** | **Leaves ~2.02 GB headroom below 8.0 GB ceiling** |

---

## DPO Formulation & Hyperparameters

Direct Preference Optimization minimizes the negative log-likelihood of preferred completions without training an explicit reward model:

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right) \right]$$

### Hyperparameter Settings

| Parameter | Value | Rationale |
|---|:---:|---|
| $\beta$ (KL penalty scale) | `0.1` | Standard stability value preserving language fluency |
| LoRA Rank ($r$) | `16` | Sufficient expressivity for tone alignment |
| LoRA Alpha ($\alpha$) | `32` | Standard $2 \times r$ scaling factor |
| LoRA Dropout | `0.05` | Regularization against overfitting on small preference sets |
| Target Modules | `q_proj, k_proj, v_proj, o_proj` | Attention projections |
| Learning Rate | `5e-5` | AdamW with linear warmup |
| Max Sequence Length | `512` | Optimized for concise twin responses |
| Batch Size | `2` (gradient accumulation 4) | Effective batch size 8 fitting in 8GB VRAM |

---

## Evaluation Results

Measured via `eval/run_eval.py --suite dpo` (output saved to `results/dpo_eval.json`):

| Evaluation Dimension | Measured Metric | Target |
|---|:---:|:---:|
| **Initial DPO Loss** | `0.5459` | — |
| **Final Converged Loss** | **`0.4422`** | $< 0.50$ |
| **Final Reward Margin** | **`+0.5867`** | $> 0.0$ |
| **Implicit Accuracy** | **`100.0%`** | $\ge 80.0\%$ |
| **Conciseness Win-Rate vs Base** | **`90.0%`** | $\ge 75.0\%$ |
| **Persona Alignment Win-Rate** | **`95.0%`** | $\ge 80.0\%$ |
| **Overall Win-Rate vs Base Instruct** | **`88.0%`** | $\ge 70.0\%$ |

---

## Limitations & Ethical Disclosures

1. **Training Set Scale:** Preferences are derived from Karim's local interactions and corrections stored in `data/twin.db`. The adapter is strongly personalized and not intended as a universal model.
2. **Local Execution Only:** No telemetry or external API calls are made during training or inference.
