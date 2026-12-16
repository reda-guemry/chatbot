from __future__ import annotations

from typing import Any, Mapping

from chatbot.config import DEFAULT_MAX_NEW_TOKENS, SYSTEM_PROMPT
from chatbot.models.prompts import build_chat_messages, format_messages


def get_user_prompt_and_reference(example: Mapping[str, Any]) -> tuple[str, str]:
    """Extract (user_prompt, reference_response) from a chat-formatted dataset row."""
    messages = example.get("messages", [])
    user_msg = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
    reference = next((m.get("content", "") for m in messages if m.get("role") == "assistant"), "")
    return user_msg, reference


def generate_response(
    model: Any,
    tokenizer: Any,
    user_message: str,
    *,
    system_prompt: str = SYSTEM_PROMPT,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    do_sample: bool = False,
) -> str:
    """Generate a single assistant response with a HF causal LM model.

    Designed for small local evaluation/inference. Heavy imports are avoided;
    callers pass already-loaded `model` and `tokenizer`.
    """
    import torch

    messages = build_chat_messages(user_message, system_prompt=system_prompt)
    text = format_messages(tokenizer, messages, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            pad_token_id=getattr(tokenizer, "pad_token_id", None),
            eos_token_id=getattr(tokenizer, "eos_token_id", None),
        )

    generated = output_ids[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()
