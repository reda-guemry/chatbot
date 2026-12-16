from chatbot.models.prompts import build_chat_messages, format_messages
from chatbot.inference.generate import get_user_prompt_and_reference


class FakeTokenizer:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        self.calls.append({
            "messages": list(messages),
            "tokenize": tokenize,
            "add_generation_prompt": add_generation_prompt,
        })
        parts = [f"{m['role']}:{m['content']}" for m in messages]
        suffix = "<ASSISTANT>" if add_generation_prompt else ""
        return "|".join(parts) + "|" + suffix


def test_build_chat_messages():
    msgs = build_chat_messages("hello", system_prompt="SYS")
    assert msgs == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "hello"},
    ]


def test_format_messages_uses_chat_template():
    tok = FakeTokenizer()
    messages = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "HI"}]
    text = format_messages(tok, messages, add_generation_prompt=True)
    assert text == "system:SYS|user:HI|<ASSISTANT>"
    assert tok.calls[0]["tokenize"] is False
    assert tok.calls[0]["add_generation_prompt"] is True


def test_get_user_prompt_and_reference():
    example = {
        "messages": [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "Where is my order?"},
            {"role": "assistant", "content": "Can you share the order ID?"},
        ]
    }
    user, ref = get_user_prompt_and_reference(example)
    assert user == "Where is my order?"
    assert ref == "Can you share the order ID?"


def test_get_user_prompt_and_reference_missing_roles():
    assert get_user_prompt_and_reference({"messages": []}) == ("", "")
