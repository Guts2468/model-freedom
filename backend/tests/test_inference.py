from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import inference
from app.inference import InferenceManager
from app.main import create_app


class FakeLlama:
    instances: list["FakeLlama"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.adapters: list[dict] = []
        FakeLlama.instances.append(self)

    def create_lora_adapter(self, path: str):
        adapter = {"path": path}
        self.adapters.append(adapter)
        return adapter

    def set_lora_adapter(self, adapter: dict, alpha: float):
        adapter["alpha"] = alpha

    def create_chat_completion(self, **kwargs):
        assert kwargs["stream"] is True
        return iter(
            [
                {"choices": [{"delta": {"content": "Hello"}}]},
                {"choices": [{"delta": {"content": " world"}}]},
            ]
        )


class FakeModule:
    Llama = FakeLlama


@pytest.fixture(autouse=True)
def reset_fake():
    FakeLlama.instances.clear()


def test_status_reports_backend_unavailable(monkeypatch) -> None:
    from app.providers.base import ServingBackend

    monkeypatch.setattr(inference, "llama_cpp", None)
    manager = InferenceManager()
    manager.backend = ServingBackend.llama_cpp_inprocess

    status = manager.status()

    assert status["backend_available"] is False
    assert status["backends"]["llama_cpp_inprocess"] is False
    assert status["loaded"] is False
    assert "reason" in status


def test_load_model_with_lora_adapter_and_scaling(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(inference, "llama_cpp", FakeModule)
    model_path = tmp_path / "tiny.gguf"
    lora_path = tmp_path / "adapter.gguf"
    model_path.write_bytes(b"model")
    lora_path.write_bytes(b"lora")
    manager = InferenceManager()

    manager.load(
        str(model_path),
        {"n_ctx": 2048, "n_gpu_layers": 4, "n_batch": 128, "threads": 2},
        [{"path": str(lora_path), "alpha": 0.5, "enabled": True}],
    )

    status = manager.status()
    assert status["loaded"] is True
    assert status["model_path"] == str(model_path)
    assert status["adapters"] == [
        {"path": str(lora_path), "alpha": 0.5, "enabled": True, "slot": 0, "scale": 0.5}
    ]
    assert FakeLlama.instances[0].kwargs["n_ctx"] == 2048
    assert FakeLlama.instances[0].adapters[0]["alpha"] == 0.5


def test_generate_streams_tokens_from_loaded_model(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(inference, "llama_cpp", FakeModule)
    model_path = tmp_path / "tiny.gguf"
    model_path.write_bytes(b"model")
    manager = InferenceManager()
    manager.load(str(model_path), {}, [])

    tokens = list(manager.stream([{"role": "user", "content": "hi"}], {}))

    assert tokens == ["Hello", " world"]


def test_stream_endpoint_requires_loaded_model(tmp_path: Path) -> None:
    app = create_app(tmp_path / "model-freedom.db", serve_frontend=False)
    app.state.inference = InferenceManager()
    client = TestClient(app)

    response = client.post(
        "/api/chat/stream",
        json={"message": "hello", "system_prompt": ""},
    )

    assert response.status_code == 409



def test_concurrent_identical_loads_are_coalesced(tmp_path: Path) -> None:
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    model = tmp_path / "model.gguf"
    model.write_bytes(b"gguf")
    starts: list[int] = []

    class FakeProvider:
        def start(self, profile):
            time.sleep(0.15)
            starts.append(1)

        def stop(self):
            pass

        def health(self):
            return {"ok": True, "port": 18081, "reason": "Backend available"}

    manager = InferenceManager(log_dir=tmp_path)
    manager._make_provider = lambda backend: FakeProvider()

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(manager.load, str(model), None, None, "llama_server", 18081)
            for _ in range(2)
        ]
        results = [future.result() for future in futures]

    assert starts == [1]
    assert all(result["loaded"] for result in results)
    manager.unload()
