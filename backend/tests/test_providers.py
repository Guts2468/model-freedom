from pathlib import Path

from app.providers.base import AdapterFormat, ServingBackend


def test_serving_backend_enum_values() -> None:
    assert {item.value for item in ServingBackend} == {
        "llama_server",
        "vllm_http",
        "llama_cpp_inprocess",
    }


def test_adapter_format_enum_values() -> None:
    assert {item.value for item in AdapterFormat} == {"gguf", "peft_safetensors"}


def test_inprocess_provider_load_and_stream(monkeypatch, tmp_path: Path) -> None:
    from app import inference
    from app.providers.llama_cpp_inprocess import LlamaCppInprocessProvider
    from tests.test_inference import FakeModule

    monkeypatch.setattr(inference, "llama_cpp", FakeModule)
    model_path = tmp_path / "tiny.gguf"
    model_path.write_bytes(b"model")
    provider = LlamaCppInprocessProvider()

    provider.start({"base_model": str(model_path), "parameters": {"n_ctx": 1024}, "adapter_slots": []})
    tokens = list(provider.chat([{"role": "user", "content": "hi"}], [], [], {}))

    assert provider.health()["ok"] is True
    assert tokens == ["Hello", " world"]
    provider.stop()
    assert provider.health()["ok"] is False
