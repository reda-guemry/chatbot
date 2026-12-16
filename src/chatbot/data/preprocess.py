from __future__ import annotations

import re
from typing import Any, Mapping

from chatbot.config import SYSTEM_PROMPT

_WHITESPACE_RE = re.compile(r"\s+")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(text: str) -> str:
    """Normalize whitespace and remove control chars.

    Keeps the cleaning intentionally simple and safe for chat text.
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_RE.sub(" ", text)
    # normalize spaces but preserve paragraph breaks lightly
    lines = [" ".join(_WHITESPACE_RE.split(line)).strip() for line in text.split("\n")]
    # drop empty lines produced by cleanup while keeping single blank line boundaries
    cleaned_lines: list[str] = []
    for line in lines:
        if line:
            cleaned_lines.append(line)
        elif cleaned_lines and cleaned_lines[-1] != "":
            cleaned_lines.append("")
    return "\n".join(cleaned_lines).strip()


def build_messages(
    instruction: str,
    response: str,
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Build a chat-style message list (system, user, assistant)."""
    return [
        {"role": "system", "content": clean_text(system_prompt)},
        {"role": "user", "content": clean_text(instruction)},
        {"role": "assistant", "content": clean_text(response)},
    ]


def _first_present(example: Mapping[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = example.get(key)
        if value is not None and str(value).strip() != "":
            return str(value)
    return ""


def format_chat_example(
    example: Mapping[str, Any],
    system_prompt: str = SYSTEM_PROMPT,
    instruction_keys: tuple[str, ...] = ("instruction", "question", "prompt", "utterance"),
    response_keys: tuple[str, ...] = ("response", "answer", "completion"),
) -> dict[str, Any]:
    """Convert a raw dataset row to the project chat format.

    Returns a dict with a `messages` field. Unknown/missing fields become empty strings
    (after cleaning) rather than raising, so datasets can be inspected safely.
    """
    instruction = _first_present(example, instruction_keys)
    response = _first_present(example, response_keys)
    return {"messages": build_messages(instruction, response, system_prompt=system_prompt)}


def has_non_empty_messages(example: Mapping[str, Any]) -> bool:
    """Return True when the example has non-empty user and assistant messages."""
    messages = example.get("messages", [])
    roles = {m.get("role"): (m.get("content") or "").strip() for m in messages if isinstance(m, dict)}
    return bool(roles.get("user")) and bool(roles.get("assistant"))
