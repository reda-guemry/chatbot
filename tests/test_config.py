from pathlib import Path

from chatbot.config import load_config, _resolve, PROJECT_ROOT


def test_load_config_defaults_when_missing(tmp_path):
    cfg = load_config(tmp_path / "nope.toml")
    assert cfg["project"]["base_model_name"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert cfg["paths"]["final_model_dir"] == "models/final"


def test_load_config_overrides(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text(
        """[project]
base_model_name = 'X'
max_new_tokens = 64

[paths]
final_model_dir = 'models/my-final'
""",
        encoding="utf-8",
    )
    cfg = load_config(p)
    assert cfg["project"]["base_model_name"] == "X"
    assert cfg["project"]["max_new_tokens"] == 64
    assert cfg["paths"]["final_model_dir"] == "models/my-final"
    # default preserved
    assert cfg["paths"]["lora_adapter_dir"] == "models/lora/adapters"


def test_resolve_relative():
    p = _resolve("models/final")
    assert p == PROJECT_ROOT / "models/final"
