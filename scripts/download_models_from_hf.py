#!/usr/bin/env python3
"""Download fine-tuned LoRA/QLoRA adapters from Hugging Face Hub.

Places files where the project notebooks expect them:
- models/lora/adapters/
- models/qlora/adapters/
- models/lora/checkpoints/checkpoint-hf/trainer_state.json (if available)
- models/qlora/checkpoints/checkpoint-hf/trainer_state.json (if available)

Usage:
  uv run python scripts/download_models_from_hf.py

Configuration (env vars or .env at project root):
  HF_TOKEN          # optional for public repos, required for private repos
  HF_LORA_REPO_ID   # e.g. your-username/supportmind-qwen2.5-1.5b-lora
  HF_QLORA_REPO_ID  # e.g. your-username/supportmind-qwen2.5-1.5b-qlora
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download, snapshot_download


ROOT = Path(__file__).resolve().parents[1]


def download_adapters(repo_id: str, local_dir: Path, token: str | None) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nDownloading adapters: {repo_id}")
    print(f"  -> {local_dir}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        token=token,
    )
    print("  done.")


def download_trainer_state(repo_id: str, checkpoints_dir: Path, token: str | None) -> None:
    """Download training/trainer_state.json if it exists in the repo."""
    dst = checkpoints_dir / "checkpoint-hf" / "trainer_state.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        src = hf_hub_download(
            repo_id=repo_id,
            filename="training/trainer_state.json",
            token=token,
        )
        shutil.copy(src, dst)
        print(f"  trainer_state.json -> {dst}")
    except Exception as e:
        print(f"  trainer_state.json not found on Hub ({e.__class__.__name__}).")
        print("  (Notebook 05 can still run metrics, but training-loss comparison needs this file.)")


def main() -> None:
    load_dotenv(ROOT / ".env")

    token = os.getenv("HF_TOKEN") or None
    lora_repo = os.getenv("HF_LORA_REPO_ID", "").strip()
    qlora_repo = os.getenv("HF_QLORA_REPO_ID", "").strip()

    if not lora_repo or "your-username" in lora_repo:
        print("HF_LORA_REPO_ID is missing or still a placeholder.")
    else:
        download_adapters(lora_repo, ROOT / "models" / "lora" / "adapters", token)
        download_trainer_state(lora_repo, ROOT / "models" / "lora" / "checkpoints", token)

    if not qlora_repo or "your-username" in qlora_repo:
        print("HF_QLORA_REPO_ID is missing or still a placeholder.")
    else:
        download_adapters(qlora_repo, ROOT / "models" / "qlora" / "adapters", token)
        download_trainer_state(qlora_repo, ROOT / "models" / "qlora" / "checkpoints", token)

    print("\nDone.")
    print("Expected locations:")
    print(f"  - {ROOT / 'models/lora/adapters'}")
    print(f"  - {ROOT / 'models/qlora/adapters'}")
    print(f"  - {ROOT / 'models/lora/checkpoints/checkpoint-hf/trainer_state.json'}")
    print(f"  - {ROOT / 'models/qlora/checkpoints/checkpoint-hf/trainer_state.json'}")


if __name__ == "__main__":
    main()
