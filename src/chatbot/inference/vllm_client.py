from __future__ import annotations

import json
from typing import Any
from urllib import request


def build_chat_completion_payload(
    user_message: str,
    *,
    model: str = "supportmind-qwen",
    system_prompt: str = "You are SupportMind AI, a professional e-commerce customer support assistant.",
    max_tokens: int = 128,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Build an OpenAI-compatible chat completion payload for a vLLM server."""
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }


def post_chat_completion(
    base_url: str,
    payload: dict[str, Any],
    *,
    timeout: float = 60.0,
    api_key: str = "EMPTY",
) -> dict[str, Any]:
    """POST a chat completion request to an OpenAI-compatible vLLM endpoint.

    Uses stdlib urllib so it works without the `openai` package.
    """
    url = base_url.rstrip("/") + "/v1/chat/completions"
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def extract_chat_text(response: dict[str, Any]) -> str:
    """Extract assistant text from an OpenAI-compatible chat completion response."""
    choices = response.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    return str(message.get("content") or "").strip()
