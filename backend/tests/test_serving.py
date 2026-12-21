from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from app.providers.base import ServingBackend


def make_client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(tmp_path / "model-freedom.db", serve_frontend=False))


def test_serving_profile_round_trip(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    payload = {
        "name": "hot-swap",
        "backend": ServingBackend.llama_server.value,
        "base_model": "/models/base.gguf",
        "adapter_slots": [{"id": 0, "adapter_id": 1, "scale": 0.5, "role": "writer"}],
        "launch_flags": ["--no-cache-prompt"],
        "port": 18081,
    }
    created = client.post("/api/serving-profiles", json=payload)
    assert created.status_code == 201
    listed = client.get("/api/serving-profiles").json()
    assert listed[0]["backend"] == "llama_server"
    assert listed[0]["port"] == 18081
    fetched = client.get(f"/api/serving-profiles/{created.json()['id']}")
    assert fetched.status_code == 200
    deleted = client.delete(f"/api/serving-profiles/{created.json()['id']}")
    assert deleted.status_code == 204


def test_chat_stream_accepts_per_request_adapters(tmp_path: Path) -> None:
    app = create_app(tmp_path / "model-freedom.db", serve_frontend=False)
    captured: dict[str, object] = {}

    class FakeManager:
        def status(self) -> dict:
            return {"loaded": True, "backend_available": True, "reason": "ok", "adapters": []}

        def stream(self, messages, parameters=None, adapters=None):
            captured["adapters"] = adapters
            yield "ok"

        def unload(self):
            return self.status()

    app.state.inference = FakeManager()
    client = TestClient(app)
    response = client.post(
        "/api/chat/stream",
        json={
            "message": "hello",
            "system_prompt": "",
            "adapters": [{"id": 0, "scale": 0.8}, {"id": 1, "scale": 0.2}],
        },
    )
    assert response.status_code == 200
    assert captured["adapters"] == [{"id": 0, "scale": 0.8}, {"id": 1, "scale": 0.2}]


def test_vllm_backend_rejected_without_opt_in(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    roots = tmp_path / "roots"
    roots.mkdir()
    model = roots / "base.gguf"
    model.write_bytes(b"gguf")
    client.post("/api/scan-roots", json={"path": str(roots)})

    response = client.post(
        "/api/inference/load",
        json={"model_path": str(model), "backend": "vllm_http", "parameters": {}, "loras": []},
    )
    assert response.status_code == 403
    assert "opt" in response.json()["detail"].lower()
