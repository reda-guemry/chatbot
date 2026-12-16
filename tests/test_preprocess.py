from chatbot.data.preprocess import clean_text, build_messages, format_chat_example, has_non_empty_messages


def test_clean_text_normalizes_whitespace_and_controls():
    assert clean_text("  hello\n\n world  \t ") == "hello\n\nworld"
    assert clean_text("a\x00b\x7f c") == "a b c"


def test_clean_text_handles_non_string():
    assert clean_text(None) == ""
    assert clean_text(123) == "123"


def test_build_messages_structure():
    msgs = build_messages("  Hi  ", "  Hello there  ", system_prompt="  Be nice  ")
    assert msgs == [
        {"role": "system", "content": "Be nice"},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello there"},
    ]


def test_format_chat_example_with_known_keys():
    row = {"instruction": "Where is my order?", "response": "Please share your order ID."}
    out = format_chat_example(row, system_prompt="SYS")
    assert out["messages"][0]["role"] == "system"
    assert out["messages"][1]["content"] == "Where is my order?"
    assert out["messages"][2]["content"] == "Please share your order ID."


def test_format_chat_example_missing_keys_returns_empty_strings():
    out = format_chat_example({}, system_prompt="SYS")
    assert out["messages"][1]["content"] == ""
    assert out["messages"][2]["content"] == ""


def test_has_non_empty_messages():
    good = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}
    bad = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "  "}]}
    assert has_non_empty_messages(good) is True
    assert has_non_empty_messages(bad) is False
