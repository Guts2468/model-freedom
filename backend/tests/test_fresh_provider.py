from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.inference import InferenceBusyError, InferenceManager


class FakeProvider:
    def __init__(self, name: str) -> None:
        self.name = name
        self.profiles: list[dict[str, Any]] = []
        self.stopped = False

    def start(self, profile: dict[str, Any]) -> None:
        self.profiles.append(profile)

    def stop(self) -> None:
        self.stopped = True

    def health(self) -> dict[str, Any]:
        return {"ok": True, "reason": "Backend available"}


class FakeFactory:
    def __init__(self) -> None:
        self.providers: list[FakeProvider] = []

    def make(self, backend: Any) -> FakeProvider:
        provider = FakeProvider(f"p{len(self.providers) + 1}")
        self.providers.append(provider)
        return provider


def _manager(tmp_path: Path) -> tuple[InferenceManager, FakeFactory, Path]:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"gguf")
    factory = FakeFactory()
    manager = InferenceManager(log_dir=tmp_path)
    manager._make_provider = factory.make
    manager.load(str(model), None, None, "llama_server", 18081)
    return manager, factory, model


def test_force_reload_replaces_healthy_provider_for_same_path(tmp_path: Path) -> None:
    manager, factory, model = _manager(tmp_path)
    first = factory.providers[0]

    status = manager.load(
        str(model), None, None, "llama_server", 18081, force_reload=True
    )

    assert status["loaded"] is True
    assert len(factory.providers) == 2
    assert factory.providers[0] is first
    assert first.stopped is True
    assert manager.provider is factory.providers[1]


def test_force_reload_rejects_busy_provider_without_stopping_it(tmp_path: Path) -> None:
    manager, factory, model = _manager(tmp_path)
    first = factory.providers[0]
    lease, _ = manager.pin()
    try:
        with pytest.raises(InferenceBusyError, match="busy"):
            manager.load(
                str(model), None, None, "llama_server", 18081, force_reload=True
            )
    finally:
        lease.release()

    assert manager.provider is first
    assert first.stopped is False
    assert factory.providers == [first]


def test_default_load_reuses_healthy_matching_provider(tmp_path: Path) -> None:
    manager, factory, model = _manager(tmp_path)
    first = factory.providers[0]

    status = manager.load(str(model), None, None, "llama_server", 18081)

    assert status["loaded"] is True
    assert manager.provider is first
    assert first.stopped is False
    assert factory.providers == [first]
