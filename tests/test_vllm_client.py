from chatbot.inference.vllm_client import build_chat_completion_payload, extract_chat_text


def test_build_chat_completion_payload():
    payload = build_chat_completion_payload(
        "hello",
        model="m",
        system_prompt="SYS",
        max_tokens=64,
        temperature=0.2,
    )
    assert payload["model"] == "m"
    assert payload["max_tokens"] == 64
    assert payload["temperature"] == 0.2
    assert payload["messages"][0] == {"role": "system", "content": "SYS"}
    assert payload["messages"][1] == {"role": "user", "content": "hello"}


def test_extract_chat_text():
    response = {"choices": [{"message": {"role": "assistant", "content": "  hi there  "}}]}
    assert extract_chat_text(response) == "hi there"


def test_extract_chat_text_empty():
    assert extract_chat_text({}) == ""
    assert extract_chat_text({"choices": []}) == ""
