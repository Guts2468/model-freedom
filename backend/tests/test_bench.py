from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


def test_bench_requires_loaded_model(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path / "model-freedom.db", serve_frontend=False))
    response = client.post("/api/evals/bench", json={"prompt": "Say hello in one word."})
    assert response.status_code == 409


def test_bench_reports_stream_rates(tmp_path: Path) -> None:
    app = create_app(tmp_path / "model-freedom.db", serve_frontend=False)

    class FakeManager:
        def status(self) -> dict:
            return {
                "loaded": True,
                "backend_available": True,
                "reason": "ok",
                "model_path": "/models/base.gguf",
                "adapters": [],
            }

        def stream(self, messages, parameters=None, adapters=None):
            yield "Hello"
            yield " world"

        def unload(self):
            return self.status()

    app.state.inference = FakeManager()
    client = TestClient(app)
    response = client.post(
        "/api/evals/bench",
        json={
            "prompt": "Say hello in one word.",
            "adapter_sets": [
                {"name": "writer", "adapters": [{"id": 0, "scale": 1.0}]},
                {"name": "reviewer", "adapters": [{"id": 1, "scale": 1.0}]},
            ],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["chunks_per_second"] > 0
    assert body["chars_per_second"] > 0
    assert body["max_tokens"] == 64
    assert len(body["runs"]) == 2
    assert body["model_path"] == "/models/base.gguf"
    exported = client.post("/api/evals/export")
    assert exported.status_code == 200
    markdown = exported.json()["markdown"]
    assert "chunks_per_second" in markdown
    assert "tokens_per_second" not in markdown
