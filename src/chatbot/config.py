from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.toml"

_DEFAULTS: dict[str, Any] = {
    "project": {
        "base_model_name": "Qwen/Qwen2.5-1.5B-Instruct",
        "dataset_name": "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
        "dataset_processed_name": "bitext_customer_support_conversational",
        "system_prompt": (
            "You are SupportMind AI, a professional "
            "e-commerce customer support assistant. "
            "Provide helpful, accurate and polite responses. "
            "Do not invent customer or order information."
        ),
        "max_new_tokens": 128,
    },
    "paths": {
        "data_raw_dir": "data/raw",
        "data_interim_dir": "data/interim",
        "data_processed_dir": "data/processed",
        "data_splits_dir": "data/splits",
        "models_dir": "models",
        "base_model_dir": "models/base",
        "lora_adapter_dir": "models/lora/adapters",
        "qlora_adapter_dir": "models/qlora/adapters",
        "final_model_dir": "models/final",
        "merged_model_dir": "models/merged_final",
    },
    "training": {"seed": 42, "test_size": 0.1},
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load TOML config; fall back to defaults when file is missing."""
    config = dict(_DEFAULTS)
    if config_path.exists():
        with open(config_path, "rb") as f:
            file_cfg = tomllib.load(f)
        config = _deep_merge(config, file_cfg)
    return config


def _resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


CONFIG = load_config()

# Base model / project defaults
BASE_MODEL_NAME = CONFIG["project"]["base_model_name"]
DATASET_NAME = CONFIG["project"]["dataset_name"]
DATASET_PROCESSED_NAME = CONFIG["project"]["dataset_processed_name"]

# Paths
DATA_RAW_DIR = _resolve(CONFIG["paths"]["data_raw_dir"])
DATA_INTERIM_DIR = _resolve(CONFIG["paths"]["data_interim_dir"])
DATA_PROCESSED_DIR = _resolve(CONFIG["paths"]["data_processed_dir"])
DATA_SPLITS_DIR = _resolve(CONFIG["paths"]["data_splits_dir"])
MODELS_DIR = _resolve(CONFIG["paths"]["models_dir"])
BASE_MODEL_DIR = _resolve(CONFIG["paths"]["base_model_dir"])
LORA_ADAPTER_DIR = _resolve(CONFIG["paths"]["lora_adapter_dir"])
QLORA_ADAPTER_DIR = _resolve(CONFIG["paths"]["qlora_adapter_dir"])
FINAL_MODEL_DIR = _resolve(CONFIG["paths"]["final_model_dir"])   # chosen model for app
MERGED_MODEL_DIR = _resolve(CONFIG["paths"]["merged_model_dir"])

# Prompts / generation
SYSTEM_PROMPT = CONFIG["project"]["system_prompt"]
DEFAULT_MAX_NEW_TOKENS = int(CONFIG["project"]["max_new_tokens"])

# Training
SEED = int(CONFIG["training"]["seed"])
TEST_SIZE = float(CONFIG["training"]["test_size"])


def get_processed_dataset_dir(name: str | None = None) -> Path:
    """Return the default processed dataset path."""
    return DATA_PROCESSED_DIR / (name or DATASET_PROCESSED_NAME)
