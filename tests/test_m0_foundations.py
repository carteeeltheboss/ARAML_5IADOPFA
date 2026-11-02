# ==============================================================================
# Unit Tests: M0 Foundations & Configurations
# ==============================================================================

from pathlib import Path
import yaml


def test_configs_exist_and_parse():
    """Verify all YAML configs in configs/ exist and parse cleanly."""
    config_dir = Path("configs")
    assert config_dir.exists() and config_dir.is_dir()

    for config_name in ["models.yaml", "tools.yaml", "app.yaml"]:
        config_path = config_dir / config_name
        assert config_path.exists(), f"Missing config: {config_name}"

        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
            assert isinstance(data, dict), f"Config {config_name} did not parse into a dictionary"


def test_models_config_structure():
    """Check required keys in configs/models.yaml."""
    with open("configs/models.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert "llm" in cfg
    assert "embeddings" in cfg
    assert "ocr" in cfg
    assert cfg["llm"]["default_model"] == "qwen2.5:7b-instruct"


def test_tools_config_structure():
    """Check required keys and safety rules in configs/tools.yaml."""
    with open("configs/tools.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert "tools" in cfg
    assert "security" in cfg
    assert cfg["tools"]["web_search"]["enabled"] is False  # Local-first safety rule
    assert cfg["security"]["prevent_path_traversal"] is True
