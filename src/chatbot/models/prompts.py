from __future__ import annotations

from typing import Any, Iterable, Mapping

from chatbot.config import SYSTEM_PROMPT


Message = Mapping[str, str]


def build_chat_messages(user_message: str, system_prompt: str = SYSTEM_PROMPT) -> list[dict[str, str]]:
    """Create a standard system+user message list for inference."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]


def format_messages(
    tokenizer: Any,
    messages: Iterable[Message],
    *,
    add_generation_prompt: bool = True,
) -> str:
    """Format chat messages using a tokenizer chat template.

    `tokenizer` is typed as Any to avoid importing transformers at module import time.
    """
    return tokenizer.apply_chat_template(
        list(messages),
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )
