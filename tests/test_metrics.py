import json

from chatbot.evaluation.metrics import flag_possible_hallucinations, summarize_trainer_state, load_trainer_state


def test_flag_possible_hallucinations_detects_patterns():
    text = "I have already refunded $50 on 12/05/2026. Your order #12345 is done."
    flags = flag_possible_hallucinations(text)
    assert len(flags) >= 2


def test_flag_possible_hallucinations_clean_text():
    assert flag_possible_hallucinations("Please share your order ID and I can help.") == []


def test_summarize_trainer_state_none():
    out = summarize_trainer_state(None)
    assert out["status"] == "no trainer_state.json found"
    assert out["train_loss"] is None


def test_summarize_trainer_state_extracts_last_values():
    state = {
        "log_history": [
            {"loss": 1.0, "epoch": 1.0},
            {"eval_loss": 0.8, "epoch": 1.0},
            {"eval_loss": 0.6, "epoch": 2.0},
            {"train_runtime": 123.456, "train_loss": 0.55},
        ]
    }
    out = summarize_trainer_state(state)
    assert out["status"] == "ok"
    assert out["train_runtime_sec"] == 123.46
    assert out["train_loss"] == 0.55
    assert out["final_eval_loss"] == 0.6


def test_load_trainer_state_picks_latest(tmp_path):
    (tmp_path / "checkpoint-1").mkdir()
    (tmp_path / "checkpoint-2").mkdir()
    (tmp_path / "checkpoint-1" / "trainer_state.json").write_text(json.dumps({"log_history": [{"train_loss": 1.0}]}))
    (tmp_path / "checkpoint-2" / "trainer_state.json").write_text(json.dumps({"log_history": [{"train_loss": 0.2}]}))
    state = load_trainer_state(tmp_path)
    assert state["log_history"][0]["train_loss"] == 0.2
