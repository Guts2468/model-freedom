"""Barrier-driven reproduction and regression tests for inference lifecycle."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient

from app.inference import InferenceBusyError, InferenceManager
from app.main import create_app

WAIT_TIMEOUT = 5.0
MODES = ("complete", "stream", "stream_deltas")
CHANGES = ("unload", "replace")


class BlockingProvider:
    """Fake provider that blocks inside generation until released by a barrier."""

    def __init__(
        self,
        name: str,
        stopped: list[str],
        barrier: threading.Barrier | None = None,
        fail: bool = False,
    ) -> None:
        self.name = name
        self.stopped_log = stopped
        self.barrier = barrier
        self.fail = fail
        self.entered = threading.Event()
        self.release = threading.Event()
        self.stopped = threading.Event()
        self.profiles: list[dict[str, Any]] = []

    def start(self, profile: dict[str, Any]) -> None:
        self.profiles.append(profile)

    def stop(self) -> None:
        self.stopped_log.append(self.name)
        self.stopped.set()

    def health(self) -> dict[str, Any]:
        return {"ok": True, "reason": "Backend available"}

    def _hold(self) -> None:
        if self.barrier is not None:
            self.barrier.wait(timeout=WAIT_TIMEOUT)
        self.entered.set()
        assert self.release.wait(timeout=WAIT_TIMEOUT), "generation was never released"
        if self.stopped.is_set():
            raise RuntimeError(f"{self.name} was stopped during generation")
        if self.fail:
            raise RuntimeError("generation failed")

    def complete(
        self,
        messages: list[dict[str, Any]],
        adapters: list[dict[str, Any]],
        scales: list[float],
        params: dict[str, Any],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> dict[str, Any]:
        self._hold()
        return {"message": {"role": "assistant", "content": self.name}, "timings": None}

    def chat(
        self,
        messages: list[dict[str, Any]],
        adapters: list[dict[str, Any]],
        scales: list[float],
        params: dict[str, Any],
    ) -> Iterator[str]:
        self._hold()
        yield self.name
        yield "extra"

    def chat_deltas(
        self,
        messages: list[dict[str, Any]],
        adapters: list[dict[str, Any]],
        scales: list[float],
        params: dict[str, Any],
    ) -> Iterator[tuple[str, str]]:
        self._hold()
        yield ("reasoning", "thinking")
        yield ("content", self.name)


class ProviderFactory:
    def __init__(self) -> None:
        self.providers: list[BlockingProvider] = []
        self.stopped: list[str] = []
        self.barrier: threading.Barrier | None = None

    def make(self, backend: Any) -> BlockingProvider:
        provider = BlockingProvider(
            f"p{len(self.providers) + 1}",
            self.stopped,
            barrier=self.barrier,
        )
        self.providers.append(provider)
        return provider


def _model_file(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    path.write_bytes(b"gguf")
    return path


def _loaded_manager(
    factory: ProviderFactory, tmp_path: Path, name: str = "a.gguf"
) -> tuple[InferenceManager, Path]:
    model = _model_file(tmp_path, name)
    manager = InferenceManager(log_dir=tmp_path)
    manager._make_provider = factory.make
    manager.load(str(model), None, None, "llama_server", 18081)
    return manager, model


def _run_call(manager: InferenceManager, mode: str) -> Any:
    messages: list[dict[str, Any]] = [{"role": "user", "content": "hi"}]
    if mode == "complete":
        return manager.complete(messages)
    if mode == "stream":
        return list(manager.stream(messages))
    return list(manager.stream_deltas(messages))


def _expected(mode: str, name: str) -> Any:
    if mode == "complete":
        return {"message": {"role": "assistant", "content": name}, "timings": None}
    if mode == "stream":
        return [name, "extra"]
    return [("reasoning", "thinking"), ("content", name)]


def _apply_change(manager: InferenceManager, change: str, tmp_path: Path) -> dict[str, Any]:
    if change == "unload":
        return manager.unload()
    other = _model_file(tmp_path, "b.gguf")
    return manager.load(str(other), None, None, "llama_server", 18081)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("change", CHANGES)
def test_change_cannot_stop_active_provider(
    mode: str, change: str, tmp_path: Path
) -> None:
    factory = ProviderFactory()
    manager, model = _loaded_manager(factory, tmp_path)
    first = factory.providers[0]

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_run_call, manager, mode)
        assert first.entered.wait(timeout=WAIT_TIMEOUT)

        with pytest.raises(InferenceBusyError, match="busy"):
            _apply_change(manager, change, tmp_path)
        assert factory.stopped == []
        assert manager.provider is first
        status = manager.status()
        assert status["loaded"] is True
        assert status["model_path"] == str(model)
        assert status["backend"] == "llama_server"

        first.release.set()
        assert future.result(timeout=WAIT_TIMEOUT) == _expected(mode, first.name)

    assert factory.stopped == []


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("change", CHANGES)
def test_recovery_after_active_call_finishes(
    mode: str, change: str, tmp_path: Path
) -> None:
    factory = ProviderFactory()
    manager, _model = _loaded_manager(factory, tmp_path)
    first = factory.providers[0]

    first.release.set()
    assert _run_call(manager, mode) == _expected(mode, first.name)

    result = _apply_change(manager, change, tmp_path)
    assert factory.stopped == [first.name]
    if change == "unload":
        assert result["loaded"] is False
        assert manager.provider is None
    else:
        second = factory.providers[1]
        second.release.set()
        assert result["loaded"] is True
        assert manager.provider is second
        assert _run_call(manager, mode) == _expected(mode, second.name)


@pytest.mark.parametrize("change", CHANGES)
def test_same_profile_reuse_allowed_while_busy(change: str, tmp_path: Path) -> None:
    factory = ProviderFactory()
    manager, model = _loaded_manager(factory, tmp_path)
    first = factory.providers[0]

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_run_call, manager, "stream")
        assert first.entered.wait(timeout=WAIT_TIMEOUT)

        if change == "unload":
            # Unload is always an explicit replacement request, never a reuse.
            with pytest.raises(RuntimeError, match="busy"):
                manager.unload()
        else:
            status = manager.load(str(model), None, None, "llama_server", 18081)
            assert status["loaded"] is True
            assert manager.provider is first
            assert factory.stopped == []

        first.release.set()
        assert future.result(timeout=WAIT_TIMEOUT) == _expected("stream", first.name)


def test_concurrent_reads_share_one_reservation(tmp_path: Path) -> None:
    factory = ProviderFactory()
    factory.barrier = threading.Barrier(2, timeout=WAIT_TIMEOUT)
    manager, _model = _loaded_manager(factory, tmp_path)
    first = factory.providers[0]

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_run_call, manager, "stream") for _ in range(2)]
        assert first.entered.wait(timeout=WAIT_TIMEOUT)

        with pytest.raises(RuntimeError, match="busy"):
            manager.unload()
        assert factory.stopped == []

        first.release.set()
        assert [f.result(timeout=WAIT_TIMEOUT) for f in futures] == [
            _expected("stream", first.name),
            _expected("stream", first.name),
        ]

    assert manager.unload()["loaded"] is False
    assert factory.stopped == [first.name]


@pytest.mark.parametrize("mode", MODES)
def test_reservation_released_on_provider_error(mode: str, tmp_path: Path) -> None:
    factory = ProviderFactory()
    manager, _model = _loaded_manager(factory, tmp_path)
    first = factory.providers[0]
    first.fail = True
    first.release.set()

    with pytest.raises(RuntimeError, match="generation failed"):
        _run_call(manager, mode)

    assert manager.unload()["loaded"] is False
    assert factory.stopped == [first.name]


@pytest.mark.parametrize("mode", ("stream", "stream_deltas"))
def test_reservation_released_on_generator_close(mode: str, tmp_path: Path) -> None:
    factory = ProviderFactory()
    manager, _model = _loaded_manager(factory, tmp_path)
    first = factory.providers[0]

    messages: list[dict[str, Any]] = [{"role": "user", "content": "hi"}]
    if mode == "stream":
        iterator: Iterator[Any] = manager.stream(messages)
        expected_first: Any = first.name
    else:
        iterator = manager.stream_deltas(messages)
        expected_first = ("reasoning", "thinking")
    with ThreadPoolExecutor(max_workers=1) as pool:
        first_item = pool.submit(next, iterator)
        assert first.entered.wait(timeout=WAIT_TIMEOUT)

        first.release.set()
        assert first_item.result(timeout=WAIT_TIMEOUT) == expected_first
        # Closing the generator must release the reservation without waiting
        # for the provider to finish yielding its remaining tokens.
        with pytest.raises(RuntimeError, match="busy"):
            manager.unload()
    iterator.close()
    assert manager.unload()["loaded"] is False
    assert factory.stopped == [first.name]


def test_http_load_and_unload_map_busy_to_409(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.routers.inference.file_tools.ensure_within_roots", lambda *a, **k: None)
    app = create_app(tmp_path / "model-freedom.db", serve_frontend=False)
    factory = ProviderFactory()
    manager, _model = _loaded_manager(factory, tmp_path)
    app.state.inference = manager
    other = _model_file(tmp_path, "b.gguf")
    client = TestClient(app)
    first = factory.providers[0]

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_run_call, manager, "stream_deltas")
        assert first.entered.wait(timeout=WAIT_TIMEOUT)

        unload = client.post("/api/inference/unload")
        replace = client.post("/api/inference/load", json={"model_path": str(other)})
        assert unload.status_code == 409
        assert "busy" in unload.json()["detail"].lower()
        assert replace.status_code == 409
        assert "busy" in replace.json()["detail"].lower()
        assert factory.stopped == []
        assert manager.provider is first

        first.release.set()
        assert future.result(timeout=WAIT_TIMEOUT) == _expected("stream_deltas", first.name)

    assert client.post("/api/inference/unload").status_code == 200
    assert factory.stopped == [first.name]


def test_cancelled_chat_stream_releases_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.routers.inference.file_tools.ensure_within_roots", lambda *a, **k: None)
    app = create_app(tmp_path / "model-freedom.db", serve_frontend=False)
    factory = ProviderFactory()
    manager, _model = _loaded_manager(factory, tmp_path)
    app.state.inference = manager
    client = TestClient(app)
    first = factory.providers[0]

    with client.stream("POST", "/api/chat/stream", json={"message": "hi"}) as response:
        assert response.status_code == 200
        lines = response.iter_lines()
        first_data = next(line for line in lines if line.startswith("data: "))
        run_id = json.loads(first_data[6:])["run_id"]
        app.state.run_cancellations[run_id] = True
        first.release.set()
        rest = "\n".join(lines)

    assert '"activity": "Cancelled"' in rest
    assert client.post("/api/inference/unload").status_code == 200
    assert factory.stopped == [first.name]


@pytest.mark.parametrize("mode", ["stream", "stream_deltas"])
def test_close_before_first_read_allows_unload(mode: str, tmp_path: Path) -> None:
    manager, _ = _loaded_manager(ProviderFactory(), tmp_path)
    iterator = getattr(manager, mode)([{"role": "user", "content": "hi"}])
    iterator.close()
    assert not manager.unload()["loaded"]
