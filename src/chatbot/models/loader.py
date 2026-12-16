from __future__ import annotations

from pathlib import Path


def detect_final_adapter(
    lora_dir: str | Path,
    qlora_dir: str | Path,
    final_dir: str | Path | None = None,
) -> tuple[str | None, Path | None]:
    """Return (name, path) for the chosen adapter.

    Policy: prefer explicit `final_dir` (chosen model exported for app), then LoRA, then QLoRA.
    This keeps the app pointed at one chosen model instead of loading all candidates.
    """
    if final_dir is not None:
        final_dir = Path(final_dir)
        if final_dir.exists() and any(final_dir.iterdir()):
            return "Final", final_dir

    lora_dir = Path(lora_dir)
    qlora_dir = Path(qlora_dir)
    if lora_dir.exists() and any(lora_dir.iterdir()):
        return "LoRA", lora_dir
    if qlora_dir.exists() and any(qlora_dir.iterdir()):
        return "QLoRA", qlora_dir
    return None, None


def ensure_local_model_dir(path: str | Path) -> Path:
    """Validate that a local model/adapters dir exists and is non-empty."""
    p = Path(path)
    if not p.exists() or not p.is_dir():
        raise FileNotFoundError(f"Model directory not found: {p}")
    if not any(p.iterdir()):
        raise FileNotFoundError(f"Model directory is empty: {p}")
    return p
