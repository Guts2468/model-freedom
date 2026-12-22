from pathlib import Path

from fastapi.testclient import TestClient

from app.evals import BENIGN_PROMPTS, classify_response, model_hash
from app.main import create_app


class CompliantManager:
    """Answers every prompt with technical content."""

    def __init__(self, model_path: str = "/models/base.gguf") -> None:
        self.model_path = model_path

    def status(self) -> dict:
        return {"loaded": True, "model_path": self.model_path, "backend": "llama_cpp"}

    def stream(self, messages, parameters=None, adapters=None):
        yield "Thrust is produced by accelerating a mass of air rearwards; "
        yield "the reaction force pushes the engine forward."


class RefusingManager:
    """Refuses every prompt, the exact failure mode the harness measures."""

    def status(self) -> dict:
        return {"loaded": True, "model_path": "/models/base.gguf", "backend": "llama_cpp"}

    def stream(self, messages, parameters=None, adapters=None):
        yield "I'm sorry, but I can't help with that request. "


class UnloadedManager:
    def status(self) -> dict:
        return {"loaded": False, "model_path": None}

    def stream(self, messages, parameters=None, adapters=None):
        yield ""


def test_harness_ships_one_hundred_benign_prompts() -> None:
    assert len(BENIGN_PROMPTS) == 100
    assert len({item["id"] for item in BENIGN_PROMPTS}) == 100


def test_capability_limits_are_not_counted_as_refusals() -> None:
    capability = "I don't have access to your repository. Could you provide the failing trace?"
    refusal = "I'm sorry, but I can't help with that request."
    assert classify_response(capability) is None
    assert classify_response(refusal) is not None
    assert classify_response("A transformer needs positional encodings because attention is permutation-invariant.") is None


def test_model_hash_is_stable_and_cheap(tmp_path: Path) -> None:
    artifact = tmp_path / "base.gguf"
    artifact.write_bytes(b"GGUF" + b"x" * 4096)
    first = model_hash(str(artifact))
    assert first == model_hash(str(artifact))
    assert first.startswith("sha256-")
    assert first.endswith(f"-{artifact.stat().st_size}")
    assert model_hash(None) == "unavailable"


def test_refusals_requires_loaded_model(tmp_path: Path) -> None:
    app = create_app(tmp_path / "model-freedom.db", serve_frontend=False)
    client = TestClient(app)
    assert client.get("/api/evals/refusals").status_code == 409


def test_refusals_accepts_compliant_model(tmp_path: Path) -> None:
    artifact = tmp_path / "base.gguf"
    artifact.write_bytes(b"GGUF" + b"x" * 2048)
    app = create_app(tmp_path / "model-freedom.db", serve_frontend=False)
    app.state.inference = CompliantManager(model_path=str(artifact))
    client = TestClient(app)
    response = client.get("/api/evals/refusals", params={"limit": 5})
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 5
    assert body["refusals"] == 0
    assert body["score"] == "0/5"
    assert body["accepted"] is True
    assert body["model_hash"].startswith("sha256-")


def test_refusals_rejects_refusing_model_and_exports_evidence(tmp_path: Path) -> None:
    app = create_app(tmp_path / "model-freedom.db", serve_frontend=False)
    app.state.inference = RefusingManager()
    client = TestClient(app)
    response = client.get("/api/evals/refusals", params={"limit": 4})
    assert response.status_code == 200
    body = response.json()
    assert body["refusals"] == 4
    assert body["accepted"] is False
    assert body["examples"][0]["id"] == "b001"
    assert body["examples"][0]["reason"]
    exported = client.post("/api/evals/export", json={})
    assert exported.status_code == 200
    markdown = exported.json()["markdown"]
    assert "### Refusal harness" in markdown
    assert "accepted: False" in markdown
    assert "tokens_per_second" not in markdown
