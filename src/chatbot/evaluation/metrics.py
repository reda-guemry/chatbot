from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

SUSPICIOUS_PATTERNS = [
    r"\border\s*(number|#|id)\s*[:#]?\s*\d{3,}",
    r"\b\$\d+",
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    r"\bi (have|already) (cancelled|refunded|processed|updated)\b",
    r"\byour account (has been|was)\b",
]


def flag_possible_hallucinations(text: str, patterns: list[str] | None = None) -> list[str]:
    """Return regex patterns that matched (simple heuristic, not a ground-truth label)."""
    patterns = SUSPICIOUS_PATTERNS if patterns is None else patterns
    flags: list[str] = []
    for pat in patterns:
        if re.search(pat, text or "", flags=re.IGNORECASE):
            flags.append(pat)
    return flags


def load_trainer_state(checkpoints_dir: str | Path) -> dict[str, Any] | None:
    """Load the latest trainer_state.json from a checkpoints directory."""
    checkpoints = sorted(Path(checkpoints_dir).glob("checkpoint-*/trainer_state.json"))
    if not checkpoints:
        return None
    with open(checkpoints[-1], "r", encoding="utf-8") as f:
        return json.load(f)


def summarize_trainer_state(state: dict[str, Any] | None) -> dict[str, Any]:
    """Extract simple training summary fields from a HF Trainer state dict."""
    if state is None:
        return {
            "train_runtime_sec": None,
            "train_loss": None,
            "final_eval_loss": None,
            "status": "no trainer_state.json found",
        }

    log_history = state.get("log_history", [])
    runtime = None
    train_loss = None
    final_eval_loss = None

    for row in log_history:
        if "train_runtime" in row and row["train_runtime"] is not None:
            runtime = float(row["train_runtime"])
        if "train_loss" in row and row["train_loss"] is not None:
            train_loss = float(row["train_loss"])
        if "eval_loss" in row and row["eval_loss"] is not None:
            final_eval_loss = float(row["eval_loss"])

    return {
        "train_runtime_sec": round(runtime, 2) if runtime is not None else None,
        "train_loss": round(train_loss, 4) if train_loss is not None else None,
        "final_eval_loss": round(final_eval_loss, 4) if final_eval_loss is not None else None,
        "status": "ok",
    }
