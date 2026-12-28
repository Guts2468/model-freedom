"""Deterministic lifecycle tests for provider pinning across eval requests."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient

from app.evals import model_hash
from app.inference import InferenceManager
from app.main import create_app

TIMEOUT = 5.0


class FakeProvider:
    def __init__(self, name: str, events: list[tuple[Any, ...]], *, chat_hook: Any = None) -> None:
        self.name = name
        self.events = events
        self.chat_hook = chat_hook
        self.stopped = False
        self.calls = 0
        self.process: Any = None

    def start(self, profile: dict[str, Any]) -> None:
        self.events.append(("start", self.name, profile["base_model"]))

    def stop(self) -> None:
        self.stopped = True
        self.events.append(("stop", self.name))

    def health(self) -> dict[str, Any]:
        return {"ok": not self.stopped, "reason": "Backend available", "port": 18081}

    def chat(
        self,
        messages: list[dict[str, Any]],
        adapters: list[dict[str, Any]],
        scales: list[float],
        params: dict[str, Any],
    ) -> Iterator[str]:
        self.calls += 1
        call_no = self.calls
        self.events.append(("chat", self.name, call_no))
        if self.chat_hook is not None:
            self.chat_hook(self, call_no)
        yield self.name
        yield "!"


class ProviderFactory:
    def __init__(self, *, chat_hook: Any = None) -> None:
        self.events: list[tuple[Any, ...]] = []
        self.providers: list[FakeProvider] = []
        self.chat_hook = chat_hook

    def make(self, backend: Any) -> FakeProvider:
        provider = FakeProvider(f"p{len(self.providers) + 1}", self.events, chat_hook=self.chat_hook)
        self.providers.append(provider)
        return provider


def _model_file(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    path.write_bytes(b"gguf" + name.encode())
    return path


def _harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, factory: ProviderFactory
) -> tuple[TestClient, InferenceManager, Path, Path]:
    monkeypatch.setattr("app.routers.inference.file_tools.ensure_within_roots", lambda *a, **k: None)
    app = create_app(tmp_path / "mf.db", serve_frontend=False)
    manager = InferenceManager(log_dir=tmp_path, shutdown_drain_s=2.0)
    manager._make_provider = factory.make  # type: ignore[method-assign]
    model_a = _model_file(tmp_path, "a.gguf")
    model_b = _model_file(tmp_path, "b.gguf")
    manager.load(str(model_a), None, None, "llama_server", 18081)
    app.state.inference = manager
    return TestClient(app, raise_server_exceptions=False), manager, model_a, model_b


def _gate_stream(
    manager: InferenceManager, call_numbers: set[int]
) -> tuple[threading.Event, threading.Event]:
    original = manager.stream
    entered = threading.Event()
    release = threading.Event()
    calls = {"n": 0}

    def gated(*args: Any, **kwargs: Any) -> Iterator[str]:
        calls["n"] += 1
        if calls["n"] in call_numbers:
            entered.set()
            if not release.wait(timeout=TIMEOUT):
                raise AssertionError("stream gate was never released")
        yield from original(*args, **kwargs)

    manager.stream = gated  # type: ignore[method-assign]
    return entered, release


def _load(client: TestClient, path: Path) -> Any:
    return client.post("/api/inference/load", json={"model_path": str(path)})


def test_bench_pins_provider_before_first_call_and_blocks_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = ProviderFactory()
    client, manager, model_a, model_b = _harness(tmp_path, monkeypatch, factory)
    first = factory.providers[0]
    entered, release = _gate_stream(manager, {1})

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            lambda: client.post("/api/evals/bench", json={"prompt": "Say hi.", "adapter_sets": [{"name": "r", "adapters": []}]})
        )
        assert entered.wait(timeout=TIMEOUT)
        assert _load(client, model_b).status_code == 409
        assert manager.provider is first
        assert not first.stopped
        release.set()
        response = future.result(timeout=TIMEOUT)

    assert response.status_code == 200
    body = response.json()
    assert body["model_path"] == str(model_a)
    assert body["model_backend"] == "llama_server"
    assert [run["text"] for run in body["runs"]] == ["p1!"]
    assert [event for event in factory.events if event[0] == "chat"] == [("chat", "p1", 1)]
    assert manager._active_calls == 0


def test_bench_pins_between_calls_and_allows_same_profile_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = ProviderFactory()
    client, manager, model_a, model_b = _harness(tmp_path, monkeypatch, factory)
    first = factory.providers[0]
    entered, release = _gate_stream(manager, {2})
    sets = [
        {"name": "first", "adapters": []},
        {"name": "second", "adapters": []},
    ]

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            lambda: client.post("/api/evals/bench", json={"prompt": "Say hi.", "adapter_sets": sets})
        )
        assert entered.wait(timeout=TIMEOUT)
        reuse = client.post(
            "/api/inference/load",
            json={"model_path": str(model_a), "backend": "llama_server", "port": 18081},
        )
        assert reuse.status_code == 200
        assert client.post("/api/inference/unload").status_code == 409
        assert _load(client, model_b).status_code == 409
        assert manager.provider is first
        assert ("start", "p2", str(model_b)) not in factory.events
        release.set()
        response = future.result(timeout=TIMEOUT)

    assert response.status_code == 200
    assert [run["text"] for run in response.json()["runs"]] == ["p1!", "p1!"]
    assert [event for event in factory.events if event[0] == "chat"] == [
        ("chat", "p1", 1),
        ("chat", "p1", 2),
    ]
    assert manager._active_calls == 0


def test_refusals_pins_provider_between_harness_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = ProviderFactory()
    client, manager, model_a, model_b = _harness(tmp_path, monkeypatch, factory)
    first = factory.providers[0]
    entered, release = _gate_stream(manager, {2})

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(lambda: client.get("/api/evals/refusals", params={"limit": 3}))
        assert entered.wait(timeout=TIMEOUT)
        assert _load(client, model_b).status_code == 409
        assert manager.provider is first
        assert ("start", "p2", str(model_b)) not in factory.events
        release.set()
        response = future.result(timeout=TIMEOUT)

    assert response.status_code == 200
    body = response.json()
    assert body["model_path"] == str(model_a)
    assert body["model_backend"] == "llama_server"
    assert body["model_hash"] == model_hash(str(model_a))
    assert body["refusals"] == 0
    assert body["score"] == "0/3"
    assert [event for event in factory.events if event[0] == "chat"] == [
        ("chat", "p1", 1),
        ("chat", "p1", 2),
        ("chat", "p1", 3),
    ]
    assert manager._active_calls == 0


def test_refusals_reports_captured_metadata_not_later_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = ProviderFactory()
    client, manager, model_a, model_b = _harness(tmp_path, monkeypatch, factory)
    real_status = manager.status
    calls = {"n": 0}

    def changing_status() -> dict[str, Any]:
        calls["n"] += 1
        status = real_status()
        if calls["n"] >= 2:
            status = dict(status, model_path=str(model_b), backend="vllm_http")
        return status

    manager.status = changing_status  # type: ignore[method-assign]
    response = client.get("/api/evals/refusals", params={"limit": 1})
    assert response.status_code == 200
    body = response.json()
    assert body["model_path"] == str(model_a)
    assert body["model_backend"] == "llama_server"
    assert body["model_hash"] == model_hash(str(model_a))


def test_concurrent_bench_and_refusals_share_provider_without_serializing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    barrier = threading.Barrier(2, timeout=TIMEOUT)

    def chat_hook(provider: FakeProvider, call_no: int) -> None:
        if call_no <= 2:
            barrier.wait()

    factory = ProviderFactory(chat_hook=chat_hook)
    client, manager, model_a, _model_b = _harness(tmp_path, monkeypatch, factory)

    with ThreadPoolExecutor(max_workers=2) as pool:
        bench_future = pool.submit(
            lambda: client.post(
                "/api/evals/bench",
                json={"prompt": "Say hi.", "adapter_sets": [{"name": "r", "adapters": []}]},
            )
        )
        refusal_future = pool.submit(lambda: client.get("/api/evals/refusals", params={"limit": 2}))
        bench_response = bench_future.result(timeout=TIMEOUT)
        refusal_response = refusal_future.result(timeout=TIMEOUT)

    assert bench_response.status_code == 200
    assert bench_response.json()["model_path"] == str(model_a)
    assert refusal_response.status_code == 200
    assert refusal_response.json()["score"] == "0/2"
    chats = [event for event in factory.events if event[0] == "chat"]
    assert len(chats) == 3
    assert {event[1] for event in chats} == {"p1"}
    assert manager._active_calls == 0


def test_bench_provider_error_releases_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def chat_hook(provider: FakeProvider, call_no: int) -> None:
        raise RuntimeError("provider boom")

    factory = ProviderFactory(chat_hook=chat_hook)
    client, manager, _model_a, _model_b = _harness(tmp_path, monkeypatch, factory)
    first = factory.providers[0]
    response = client.post("/api/evals/bench", json={"prompt": "Say hi."})
    assert response.status_code == 500
    assert manager._active_calls == 0
    assert client.post("/api/inference/unload").status_code == 200
    assert first.stopped is True


def test_refusals_provider_error_mid_harness_releases_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def chat_hook(provider: FakeProvider, call_no: int) -> None:
        if call_no == 2:
            raise RuntimeError("provider boom")

    factory = ProviderFactory(chat_hook=chat_hook)
    client, manager, _model_a, _model_b = _harness(tmp_path, monkeypatch, factory)
    first = factory.providers[0]
    response = client.get("/api/evals/refusals", params={"limit": 3})
    assert response.status_code == 500
    assert manager._active_calls == 0
    assert client.post("/api/inference/unload").status_code == 200
    assert first.stopped is True


def test_refusals_harness_error_releases_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = ProviderFactory()
    client, manager, _model_a, _model_b = _harness(tmp_path, monkeypatch, factory)
    first = factory.providers[0]

    def broken_harness(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("harness boom")

    monkeypatch.setattr("app.routers.evals.run_harness", broken_harness)
    response = client.get("/api/evals/refusals", params={"limit": 2})
    assert response.status_code == 500
    assert manager._active_calls == 0
    assert client.post("/api/inference/unload").status_code == 200
    assert first.stopped is True


def test_eval_success_releases_pin_for_unload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = ProviderFactory()
    client, manager, _model_a, _model_b = _harness(tmp_path, monkeypatch, factory)
    first = factory.providers[0]
    bench = client.post("/api/evals/bench", json={"prompt": "Say hi."})
    assert bench.status_code == 200
    assert manager._active_calls == 0
    refusals = client.get("/api/evals/refusals", params={"limit": 2})
    assert refusals.status_code == 200
    assert manager._active_calls == 0
    assert client.post("/api/inference/unload").status_code == 200
    assert first.stopped is True


def test_eval_endpoints_no_model_return_409(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app(tmp_path / "mf.db", serve_frontend=False)
    manager = InferenceManager(log_dir=tmp_path)
    app.state.inference = manager
    client = TestClient(app, raise_server_exceptions=False)
    bench = client.post("/api/evals/bench", json={"prompt": "Say hi."})
    refusals = client.get("/api/evals/refusals", params={"limit": 2})
    assert bench.status_code == 409
    assert refusals.status_code == 409
    assert manager._active_calls == 0


def _shutdown_entered(manager: InferenceManager, monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    entered = threading.Event()
    original_wait = manager._idle.wait

    def wait(timeout: float | None = None) -> bool:
        entered.set()
        return original_wait(timeout=timeout)

    monkeypatch.setattr(manager._idle, "wait", wait)
    return entered


def test_shutdown_drains_active_eval_then_stops_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = threading.Event()
    generation_done = threading.Event()
    release = threading.Event()

    def chat_hook(provider: FakeProvider, call_no: int) -> None:
        entered.set()
        assert release.wait(timeout=TIMEOUT), "generation was never released"
        generation_done.set()

    factory = ProviderFactory(chat_hook=chat_hook)
    client, manager, model_a, _model_b = _harness(tmp_path, monkeypatch, factory)
    first = factory.providers[0]

    def rejecting_stop() -> None:
        assert generation_done.is_set(), "stop called before generation completed"
        first.stopped = True
        first.events.append(("stop", first.name))

    first.stop = rejecting_stop  # type: ignore[method-assign]
    shutdown_entered = _shutdown_entered(manager, monkeypatch)

    with ThreadPoolExecutor(max_workers=2) as pool:
        bench_future = pool.submit(
            lambda: client.post("/api/evals/bench", json={"prompt": "Say hi."})
        )
        assert entered.wait(timeout=TIMEOUT)
        shutdown_future = pool.submit(lambda: manager.shutdown(timeout=2.0))
        assert shutdown_entered.wait(timeout=TIMEOUT)
        assert first.stopped is False
        assert [event for event in factory.events if event[0] == "stop"] == []
        with pytest.raises(RuntimeError):
            manager.pin()
        with pytest.raises(RuntimeError):
            list(manager.stream([{"role": "user", "content": "unpinned"}]))
        release.set()
        response = bench_future.result(timeout=TIMEOUT)
        shutdown_future.result(timeout=TIMEOUT)

    assert response.status_code == 200
    assert response.json()["runs"][0]["text"] == "p1!"
    assert first.stopped is True
    assert [event for event in factory.events if event[0] == "stop"] == [("stop", "p1")]
    assert manager.provider is None
    assert manager._active_calls == 0
    rejected = client.post("/api/evals/bench", json={"prompt": "Say hi."})
    assert rejected.status_code == 409


def test_shutdown_drain_allows_multi_set_bench_between_prompts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = ProviderFactory()
    client, manager, model_a, _model_b = _harness(tmp_path, monkeypatch, factory)
    first = factory.providers[0]
    entered, release = _gate_stream(manager, {2})
    shutdown_entered = _shutdown_entered(manager, monkeypatch)
    sets = [
        {"name": "first", "adapters": []},
        {"name": "second", "adapters": []},
    ]

    with ThreadPoolExecutor(max_workers=2) as pool:
        bench_future = pool.submit(
            lambda: client.post("/api/evals/bench", json={"prompt": "Say hi.", "adapter_sets": sets})
        )
        assert entered.wait(timeout=TIMEOUT)
        shutdown_future = pool.submit(lambda: manager.shutdown(timeout=2.0))
        assert shutdown_entered.wait(timeout=TIMEOUT)
        release.set()
        response = bench_future.result(timeout=TIMEOUT)
        shutdown_future.result(timeout=TIMEOUT)

    assert response.status_code == 200
    assert [run["text"] for run in response.json()["runs"]] == ["p1!", "p1!"]
    assert [event for event in factory.events if event[0] == "chat"] == [
        ("chat", "p1", 1),
        ("chat", "p1", 2),
    ]
    assert [event for event in factory.events if event[0] == "stop"] == [("stop", "p1")]
    assert manager.provider is None
    assert manager._active_calls == 0


def test_shutdown_drain_allows_refusals_between_prompts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = ProviderFactory()
    client, manager, model_a, _model_b = _harness(tmp_path, monkeypatch, factory)
    entered, release = _gate_stream(manager, {2})
    shutdown_entered = _shutdown_entered(manager, monkeypatch)

    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(lambda: client.get("/api/evals/refusals", params={"limit": 3}))
        assert entered.wait(timeout=TIMEOUT)
        shutdown_future = pool.submit(lambda: manager.shutdown(timeout=2.0))
        assert shutdown_entered.wait(timeout=TIMEOUT)
        release.set()
        response = future.result(timeout=TIMEOUT)
        shutdown_future.result(timeout=TIMEOUT)

    assert response.status_code == 200
    assert response.json()["score"] == "0/3"
    assert [event for event in factory.events if event[0] == "chat"] == [
        ("chat", "p1", 1),
        ("chat", "p1", 2),
        ("chat", "p1", 3),
    ]
    assert [event for event in factory.events if event[0] == "stop"] == [("stop", "p1")]
    assert manager.provider is None
    assert manager._active_calls == 0


def test_shutdown_timeout_invalidates_pin_and_is_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = ProviderFactory()
    client, manager, model_a, _model_b = _harness(tmp_path, monkeypatch, factory)
    first = factory.providers[0]
    entered, release = _gate_stream(manager, {2})
    sets = [
        {"name": "first", "adapters": []},
        {"name": "second", "adapters": []},
    ]

    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(
            lambda: client.post("/api/evals/bench", json={"prompt": "Say hi.", "adapter_sets": sets})
        )
        assert entered.wait(timeout=TIMEOUT)
        elapsed: dict[str, float] = {}

        def run_shutdown() -> None:
            begin = time.monotonic()
            manager.shutdown(timeout=0.2)
            elapsed["s"] = time.monotonic() - begin

        shutdown_future = pool.submit(run_shutdown)
        shutdown_future.result(timeout=TIMEOUT)
        assert elapsed["s"] < 1.5
        assert first.stopped is True
        assert [event for event in factory.events if event[0] == "stop"] == [("stop", "p1")]
        release.set()
        response = future.result(timeout=TIMEOUT)

    assert response.status_code == 500
    assert [event for event in factory.events if event[0] == "chat"] == [("chat", "p1", 1)]
    assert manager._active_calls == 0
    manager.shutdown(timeout=0.1)
    assert [event for event in factory.events if event[0] == "stop"] == [("stop", "p1")]


def test_foreign_and_invalidated_pins_are_rejected(tmp_path: Path) -> None:
    events: list[tuple[Any, ...]] = []
    manager = InferenceManager(log_dir=tmp_path)
    provider = FakeProvider("p1", events)
    manager._make_provider = lambda backend: provider  # type: ignore[method-assign]
    manager.load(str(_model_file(tmp_path, "a.gguf")), None, None, "llama_server", 18081)

    other = InferenceManager(log_dir=tmp_path)
    other_provider = FakeProvider("p2", events)
    other._make_provider = lambda backend: other_provider  # type: ignore[method-assign]
    other.load(str(_model_file(tmp_path, "b.gguf")), None, None, "llama_server", 18081)
    foreign, _ = other.pin()
    try:
        with pytest.raises(RuntimeError):
            list(manager.stream([{"role": "user", "content": "hi"}], pin=foreign))
    finally:
        foreign.release()
        other.unload()

    lease, _ = manager.pin()
    lease.release()
    with pytest.raises(RuntimeError):
        list(manager.stream([{"role": "user", "content": "hi"}], pin=lease))
    assert manager._active_calls == 0

    lease, _ = manager.pin()
    manager.shutdown(timeout=0.05)
    with pytest.raises(RuntimeError):
        list(manager.stream([{"role": "user", "content": "hi"}], pin=lease))
    lease.release()
    assert manager._active_calls == 0
