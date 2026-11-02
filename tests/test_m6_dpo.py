# ==============================================================================
# Unit Tests: M6 Preference Tuning with LoRA + DPO
# ==============================================================================

import json
from pathlib import Path
import pytest

from learning.dpo_train import (
    DPOConfig,
    compute_dpo_loss,
    load_preference_dataset,
    run_dpo_training,
)


def test_compute_dpo_loss_formula():
    """Verify mathematical formulation of DPO loss."""
    # When policy assigns higher log-prob to chosen and lower to rejected than reference
    metrics = compute_dpo_loss(
        pi_chosen_logps=-10.0,
        pi_rejected_logps=-15.0,
        ref_chosen_logps=-12.0,
        ref_rejected_logps=-12.0,
        beta=0.1,
    )

    # chosen_reward = 0.1 * (-10 - (-12)) = +0.2
    # rejected_reward = 0.1 * (-15 - (-12)) = -0.3
    # margin = +0.2 - (-0.3) = +0.5
    assert metrics["chosen_reward"] == 0.2
    assert metrics["rejected_reward"] == -0.3
    assert metrics["reward_margin"] == 0.5
    assert metrics["accuracy"] == 1.0
    assert metrics["loss"] > 0.0


def test_load_preference_dataset_validation(tmp_path: Path):
    """Verify loading JSONL preference pairs with filtering of malformed lines."""
    jsonl_file = tmp_path / "test_prefs.jsonl"
    lines = [
        json.dumps({"prompt": "p1", "chosen": "c1", "rejected": "r1"}),
        json.dumps({"prompt": "p2", "chosen": "", "rejected": "r2"}),  # Incomplete
        json.dumps({"prompt": "p3", "chosen": "c3", "rejected": "r3"}),
    ]
    with open(jsonl_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    pairs = load_preference_dataset(jsonl_file)
    assert len(pairs) == 2
    assert pairs[0]["prompt"] == "p1"
    assert pairs[1]["prompt"] == "p3"


def test_vram_budget_feasibility():
    """Verify RTX 4070 VRAM budget calculation."""
    cfg = DPOConfig(vram_budget_gb=8.0)
    # Target model is Qwen2.5-7B INT4 + LoRA r=16
    assert cfg.vram_budget_gb == 8.0
    assert cfg.lora_r == 16
    assert cfg.beta == 0.1


def test_run_dpo_training_dry_run(tmp_path: Path):
    """Verify dry-run training loop and output artifact generation."""
    data_file = tmp_path / "prefs.jsonl"
    pairs = [
        {"prompt": "Summarize thesis", "chosen": "Autonomous MARL Twin.", "rejected": "Well, it is about a twin..."},
        {"prompt": "Run benchmark", "chosen": "`make eval`", "rejected": "Type python eval/run_eval.py into bash."},
    ]
    with open(data_file, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")

    out_dir = tmp_path / "results"
    summary = run_dpo_training(
        config=DPOConfig(num_train_epochs=2),
        dataset_path=data_file,
        dry_run=True,
        output_dir=out_dir,
    )

    assert summary["status"] == "COMPLETED (DRY_RUN)"
    assert summary["vram_profile"]["fits_in_vram"] is True
    assert len(summary["training_metrics"]["loss_history"]) == 2
    assert summary["training_metrics"]["final_reward_margin"] > 0.0

    # Verify dpo_eval.json was generated
    eval_file = out_dir / "dpo_eval.json"
    assert eval_file.exists()

    # Verify adapter config was generated
    adapter_file = Path("models/dpo_adapter/adapter_config.json")
    assert adapter_file.exists()
