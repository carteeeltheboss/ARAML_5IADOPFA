# Model and DPO status

The local demo serves the base Qwen2.5-Coder-7B-Instruct Q4_K_M GGUF through llama-server. It records feedback to SQLite and can export preference pairs with the fields prompt, chosen, and rejected.

## Adapter proposal

The LoRA proposal targets the attention projections in Qwen2.5-Coder-7B-Instruct. This checkout contains no trained adapter weights. The current DPO script illustrates how the loss behaves as synthetic policy log probabilities shift toward the preferred completion. It exports configuration metadata.

The 5.98 GB figure is a hardware estimate. Training, peak VRAM measurement, loading a trained adapter, and comparison with the base model on held-out prompts remain to be completed.

## DPO Formulation & Hyperparameters

Direct Preference Optimization minimizes the negative log-likelihood of preferred completions without training an explicit reward model:

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right) \right]$$

### Dry-run configuration

| Parameter | Value | Rationale |
|---|:---:|---|
| $\beta$ (KL penalty scale) | `0.1` | Standard stability value preserving language fluency |
| LoRA Rank ($r$) | `16` | Sufficient expressivity for tone alignment |
| LoRA Alpha ($\alpha$) | `32` | Standard $2 \times r$ scaling factor |
| LoRA Dropout | `0.05` | Regularization against overfitting on small preference sets |
| Target Modules | `q_proj, k_proj, v_proj, o_proj` | Attention projections |
| Learning Rate | `5e-5` | AdamW with linear warmup |
| Max Sequence Length | `512` | Optimized for concise twin responses |
| Batch Size | `2` (gradient accumulation 4) | Target effective batch size 8; feasibility is unmeasured |

---

## Dry-run results

The archived dry run reports a simulated loss change from 0.5459 to 0.4422 and a simulated reward margin of +0.5867. The percentages in the archived win-rate fields were preset values. The current script leaves the win-rate result empty until a comparison exists.
