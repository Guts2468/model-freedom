"""Resident model identity: loaded file signature and pinned eval metadata."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient

from app.evals import model_hash
from app.inference import InferenceBusyError, InferenceManager
from app.main import create_app


class FakeProvider:
    def __init__(self, name: str) -> None:
        self.name = name
        self.stopped = False
        self.process: Any = None
        self.profiles: list[dict[str, Any]] = []

    def start(self, profile: dict[str, Any]) -> None:
        self.profiles.append(profile)

    def stop(self) -> None:
        self.stopped = True

    def health(self) -> dict[str, Any]:
        return {"ok": not self.stopped, "reason": "Backend available", "port": 18081}

    def chat(
        self,
        messages: list[dict[str, Any]],
        adapters: list[dict[str, Any]],
        scales: list[float],
        params: dict[str, Any],
    ) -> Iterator[str]:
        yield "This is a factual technical explanation."


class ProviderFactory:
    def __init__(self) -> None:
        self.providers: list[FakeProvider] = []

    def make(self, backend: Any) -> FakeProvider:
        provider = FakeProvider(f"p{len(self.providers) + 1}")
        self.providers.append(provider)
        return provider


def _replace_same_size(path: Path, data: bytes) -> None:
    assert len(data) == path.stat().st_size
    replacement = path.with_name(path.name + ".new")
    replacement.write_bytes(data)
    os.replace(replacement, path)


def _loaded(
    tmp_path: Path, name: str = "model.gguf", payload: bytes = b"GGUF" + b"A" * 64
) -> tuple[InferenceManager, Path, ProviderFactory]:
    model = tmp_path / name
    model.write_bytes(payload)
    factory = ProviderFactory()
    manager = InferenceManager(log_dir=tmp_path)
    manager._make_provider = factory.make  # type: ignore[method-assign]
    manager.load(str(model), None, None, "llama_server", 18081)
    return manager, model, factory


def test_status_reports_model_file_changed_for_local_provider(tmp_path: Path) -> None:
    manager, model, _factory = _loaded(tmp_path)
    assert manager.status()["model_file_changed"] is False

    _replace_same_size(model, b"GGUF" + b"B" * 64)

    assert manager.status()["model_file_changed"] is True


def test_status_model_file_changed_is_false_for_vllm(tmp_path: Path) -> None:
    manager = InferenceManager(log_dir=tmp_path)
    factory = ProviderFactory()
    manager._make_provider = factory.make  # type: ignore[method-assign]
    model = tmp_path / "vllm-model"
    model.write_bytes(b"weights")
    manager.load(str(model), None, None, "vllm_http", 18082)
    model.write_bytes(b"changed")
    assert manager.status()["model_file_changed"] is False


def test_same_path_same_size_replacement_rejects_stale_reuse(tmp_path: Path) -> None:
    manager, model, factory = _loaded(tmp_path)
    first = factory.providers[0]
    original_hash = manager.status()["model_hash"]

    _replace_same_size(model, b"GGUF" + b"B" * 64)

    status = manager.load(str(model), None, None, "llama_server", 18081)
    assert len(factory.providers) == 2
    assert first.stopped is True
    assert manager.provider is factory.providers[1]
    assert status["loaded"] is True
    assert status["model_file_changed"] is False
    assert status["model_hash"] == model_hash(str(model))
    assert status["model_hash"] != original_hash


def test_changed_file_while_busy_keeps_busy_protection(tmp_path: Path) -> None:
    manager, model, factory = _loaded(tmp_path)
    first = factory.providers[0]
    lease, _ = manager.pin()
    try:
        _replace_same_size(model, b"GGUF" + b"B" * 64)
        with pytest.raises(InferenceBusyError, match="busy"):
            manager.load(str(model), None, None, "llama_server", 18081)
        assert first.stopped is False
        assert manager.provider is first
        assert manager.status()["model_file_changed"] is True
    finally:
        lease.release()


def test_ordinary_eval_metadata_is_pinned_at_load(tmp_path: Path) -> None:
    payload = b"GGUF" + b"A" * 100
    manager, model, _factory = _loaded(tmp_path, payload=payload)
    original_hash = model_hash(str(model))
    original_size = model.stat().st_size
    app = create_app(tmp_path / "mf.db", serve_frontend=False)
    app.state.inference = manager
    client = TestClient(app)

    model.write_bytes(b"X" * (original_size + 100))
    assert model_hash(str(model)) != original_hash

    refusals = client.get("/api/evals/refusals", params={"limit": 1})
    assert refusals.status_code == 200
    assert refusals.json()["model_hash"] == original_hash

    bench = client.post("/api/evals/bench", json={"prompt": "Say hi."})
    assert bench.status_code == 200
    body = bench.json()
    assert body["model_hash"] == original_hash
    assert body["model_size_bytes"] == original_size

    report = client.post("/api/evals/export").json()["markdown"]
    assert f"model_size_bytes: {original_size}" in report
    assert original_hash in report
    assert f"model_size_bytes: {model.stat().st_size}" not in report


def test_verified_load_preserves_digest_and_reports_changed_source(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot.gguf"
    snapshot.write_bytes(b"GGUFverified")
    digest = hashlib.sha256(b"GGUFverified").hexdigest()
    target = tmp_path / "target.gguf"
    target.write_bytes(b"original")
    factory = ProviderFactory()
    manager = InferenceManager(log_dir=tmp_path)
    manager._make_provider = factory.make  # type: ignore[method-assign]
    manager.load(
        str(target),
        None,
        None,
        "llama_server",
        18081,
        force_reload=True,
        verified_snapshot=str(snapshot),
        verified_sha256=digest,
    )
    status = manager.status()
    assert status["verified_sha256"] == digest
    assert status["verified_size_bytes"] == len(b"GGUFverified")
    assert status["model_hash"] == f"sha256-{digest}"
    assert status["model_file_changed"] is False

    target.write_bytes(b"replacement")
    assert manager.status()["model_file_changed"] is True
    app = create_app(tmp_path / "mf.db", serve_frontend=False)
    app.state.inference = manager
    client = TestClient(app)
    refusals = client.get("/api/evals/refusals", params={"limit": 1})
    assert refusals.json()["model_hash"] == f"sha256-{digest}"
