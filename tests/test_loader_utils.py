from chatbot.models.loader import detect_final_adapter, ensure_local_model_dir
from chatbot.training.utils import free_memory


def test_detect_final_adapter_prefers_explicit_final(tmp_path):
    final_dir = tmp_path / "final"
    lora = tmp_path / "lora" / "adapters"
    qlora = tmp_path / "qlora" / "adapters"
    for p in (final_dir, lora, qlora):
        p.mkdir(parents=True)
        (p / "adapter_config.json").write_text("{}")

    name, path = detect_final_adapter(lora, qlora, final_dir=final_dir)
    assert name == "Final"
    assert path == final_dir


def test_detect_final_adapter_prefers_lora(tmp_path):
    lora = tmp_path / "lora" / "adapters"
    qlora = tmp_path / "qlora" / "adapters"
    lora.mkdir(parents=True)
    qlora.mkdir(parents=True)
    (lora / "adapter_config.json").write_text("{}")
    (qlora / "adapter_config.json").write_text("{}")

    name, path = detect_final_adapter(lora, qlora)
    assert name == "LoRA"
    assert path == lora


def test_detect_final_adapter_falls_back_to_qlora(tmp_path):
    lora = tmp_path / "lora" / "adapters"
    qlora = tmp_path / "qlora" / "adapters"
    lora.mkdir(parents=True)
    qlora.mkdir(parents=True)
    (qlora / "adapter_config.json").write_text("{}")

    name, path = detect_final_adapter(lora, qlora)
    assert name == "QLoRA"
    assert path == qlora


def test_detect_final_adapter_none(tmp_path):
    lora = tmp_path / "lora" / "adapters"
    qlora = tmp_path / "qlora" / "adapters"
    lora.mkdir(parents=True)
    qlora.mkdir(parents=True)
    assert detect_final_adapter(lora, qlora) == (None, None)


def test_ensure_local_model_dir_ok(tmp_path):
    p = tmp_path / "model"
    p.mkdir()
    (p / "config.json").write_text("{}")
    assert ensure_local_model_dir(p) == p


def test_ensure_local_model_dir_missing(tmp_path):
    p = tmp_path / "missing"
    try:
        ensure_local_model_dir(p)
    except FileNotFoundError as e:
        assert "not found" in str(e)
    else:
        raise AssertionError("expected FileNotFoundError")


def test_free_memory_does_not_raise():
    free_memory()
