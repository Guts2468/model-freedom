"""Deterministic barrier tests for provider pinning across a chat lifecycle."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient

from app import routers
from app.inference import InferenceManager
from app.main import create_app
from app.providers.llama_server import LlamaServerProvider

TIMEOUT = 5.0


class FakeProvider(LlamaServerProvider):
    """Fake llama-server provider with deterministic hooks and an event log."""

    def __init__(
        self,
        name: str,
        events: list[tuple[Any, ...]],
        *,
        complete_hook: Any = None,
        chat_hook: Any = None,
    ) -> None:
        self.name = name
        self.events = events
        self.complete_hook = complete_hook
        self.chat_hook = chat_hook
        self.profiles: list[dict[str, Any]] = []
        self.stopped = False
        self.calls = 0

    def start(self, profile: dict[str, Any]) -> None:
        self.profiles.append(profile)
        self.events.append(("start", self.name, profile["base_model"]))

    def stop(self) -> None:
        self.stopped = True
        self.events.append(("stop", self.name))

    def health(self) -> dict[str, Any]:
        return {"ok": True, "reason": "Backend available", "port": 18081}

    def complete(
        self,
        messages: list[dict[str, Any]],
        adapters: list[dict[str, Any]],
        scales: list[float],
        params: dict[str, Any],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> dict[str, Any]:
        self.calls += 1
        call_no = self.calls
        self.events.append(("complete", self.name, call_no, tool_choice))
        if self.complete_hook is not None:
            override = self.complete_hook(self, call_no, messages, tools, tool_choice)
            if override is not None:
                return override
        return {"message": {"role": "assistant", "content": self.name}, "timings": None}

    def chat_deltas(
        self,
        messages: list[dict[str, Any]],
        adapters: list[dict[str, Any]],
        scales: list[float],
        params: dict[str, Any],
    ) -> Iterator[tuple[str, str]]:
        self.calls += 1
        self.events.append(("chat", self.name, self.calls))
        if self.chat_hook is not None:
            self.chat_hook(self, self.calls)
        yield ("content", self.name)
        yield ("content", "!")


class ProviderFactory:
    def __init__(
        self,
        *,
        complete_hook: Any = None,
        chat_hook: Any = None,
    ) -> None:
        self.events: list[tuple[Any, ...]] = []
        self.providers: list[FakeProvider] = []
        self.complete_hook = complete_hook
        self.chat_hook = chat_hook

    def make(self, backend: Any) -> FakeProvider:
        provider = FakeProvider(
            f"p{len(self.providers) + 1}",
            self.events,
            complete_hook=self.complete_hook,
            chat_hook=self.chat_hook,
        )
        self.providers.append(provider)
        return provider


def _model_file(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    path.write_bytes(b"gguf")
    return path


def _harness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    factory: ProviderFactory,
) -> tuple[TestClient, InferenceManager, Path, Path]:
    monkeypatch.setattr("app.routers.inference.file_tools.ensure_within_roots", lambda *a, **k: None)
    app = create_app(tmp_path / "mf.db", serve_frontend=False)
    manager = InferenceManager(log_dir=tmp_path)
    manager._make_provider = factory.make
    model_a = _model_file(tmp_path, "a.gguf")
    model_b = _model_file(tmp_path, "b.gguf")
    manager.load(str(model_a), None, None, "llama_server", 18081)
    app.state.inference = manager
    return TestClient(app), manager, model_a, model_b


def _sse_events(text: str) -> list[dict[str, Any]]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


def _text(events: list[dict[str, Any]]) -> str:
    return "".join(str(event["token"]) for event in events if "token" in event)


def test_switch_between_chat_validation_and_first_token_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = ProviderFactory()
    client, manager, model_a, model_b = _harness(tmp_path, monkeypatch, factory)
    first = factory.providers[0]
    original_compile = routers.inference.compile_context
    validation_entered = threading.Event()
    validation_release = threading.Event()

    def gated_compile(*args: Any, **kwargs: Any) -> Any:
        validation_entered.set()
        assert validation_release.wait(timeout=TIMEOUT), "validation was never released"
        return original_compile(*args, **kwargs)

    monkeypatch.setattr("app.routers.inference.compile_context", gated_compile)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(lambda: client.post("/api/chat/stream", json={"message": "hi"}))
        assert validation_entered.wait(timeout=TIMEOUT)

        replacement = client.post("/api/inference/load", json={"model_path": str(model_b)})
        unload = client.post("/api/inference/unload")
        assert replacement.status_code == 409
        assert "busy" in replacement.json()["detail"].lower()
        assert unload.status_code == 409
        assert "busy" in unload.json()["detail"].lower()
        assert manager.provider is first
        assert not first.stopped
        assert ("start", "p2", str(model_b)) not in factory.events

        validation_release.set()
        response = future.result(timeout=TIMEOUT)

    assert response.status_code == 200
    events = _sse_events(response.text)
    assert _text(events) == "p1!"
    assert ("chat", "p1", 1) in factory.events
    assert ("stop", "p1") not in factory.events
    assert client.post("/api/inference/unload").status_code == 200
    assert first.stopped


def test_switch_between_tool_loop_calls_and_synthesis_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    tool_entered = threading.Event()
    tool_release = threading.Event()

    def tool_call(provider: FakeProvider, call_no: int, messages: Any, tools: Any, tool_choice: Any) -> Any:
        if call_no in (1, 2):
            return {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"call_{call_no}",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": json.dumps({"path": str(work / "note.txt")}),
                            },
                        }
                    ],
                },
                "timings": None,
            }
        return None

    def fake_execute_tool(name: str, arguments: Any, roots: Any) -> str:
        tool_entered.set()
        assert tool_release.wait(timeout=TIMEOUT), "tool was never released"
        return "Error: forced tool failure"

    factory = ProviderFactory(complete_hook=tool_call)
    client, manager, model_a, model_b = _harness(tmp_path, monkeypatch, factory)
    first = factory.providers[0]
    client.app.state.store.add_scan_root(str(work))
    client.app.state.store.set_setting("file_tools_enabled", True)
    monkeypatch.setattr("app.agent_runtime.execute_tool", fake_execute_tool)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            lambda: client.post(
                "/api/chat/stream", json={"message": "use a tool", "history": []}
            )
        )
        # The provider is idle between complete calls while the tool is gated.
        assert tool_entered.wait(timeout=TIMEOUT)

        replacement = client.post("/api/inference/load", json={"model_path": str(model_b)})
        assert replacement.status_code == 409
        assert "busy" in replacement.json()["detail"].lower()
        assert manager.provider is first
        assert not first.stopped
        assert ("start", "p2", str(model_b)) not in factory.events

        tool_release.set()
        response = future.result(timeout=TIMEOUT)

    assert response.status_code == 200
    events = _sse_events(response.text)
    assert "p1" in _text(events)
    # Round 1 (tool), round 2 (tool), and synthesis all hit the pinned provider.
    calls = [event for event in factory.events if event[0] == "complete"]
    assert [(event[1], event[2], event[3]) for event in calls] == [
        ("p1", 1, "auto"),
        ("p1", 2, "auto"),
        ("p1", 3, "none"),
    ]
    assert ("stop", "p1") not in factory.events
    assert client.post("/api/inference/unload").status_code == 200
    assert first.stopped


def test_validation_error_does_not_leak_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = ProviderFactory()
    client, manager, _model_a, _model_b = _harness(tmp_path, monkeypatch, factory)
    first = factory.providers[0]

    response = client.post("/api/chat/stream", json={"message": "hi", "chat_id": 99999})
    assert response.status_code == 404
    assert manager._active_calls == 0
    unload = client.post("/api/inference/unload")
    assert unload.status_code == 200
    assert first.stopped


def test_pre_read_disconnect_does_not_leak_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = ProviderFactory()
    client, manager, _model_a, _model_b = _harness(tmp_path, monkeypatch, factory)
    first = factory.providers[0]

    with client.stream("POST", "/api/chat/stream", json={"message": "hi"}) as response:
        assert response.status_code == 200
    assert manager._active_calls == 0
    assert client.post("/api/inference/unload").status_code == 200
    assert first.stopped


def test_mid_read_cancellation_releases_pin_without_cross_thread_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = threading.Event()
    release = threading.Event()

    def chat_hook(provider: FakeProvider, call_no: int) -> None:
        entered.set()
        assert release.wait(timeout=TIMEOUT), "generation was never released"

    factory = ProviderFactory(chat_hook=chat_hook)
    client, manager, _model_a, model_b = _harness(tmp_path, monkeypatch, factory)
    first = factory.providers[0]

    with ThreadPoolExecutor(max_workers=1) as pool:
        def consume() -> str:
            with client.stream("POST", "/api/chat/stream", json={"message": "hi"}) as response:
                assert response.status_code == 200
                lines = response.iter_lines()
                first_line = next(line for line in lines if line.startswith("data: "))
                run_id = json.loads(first_line[6:])["run_id"]
                assert entered.wait(timeout=TIMEOUT)
                assert client.post("/api/inference/unload").status_code == 409
                assert client.post(
                    "/api/inference/load", json={"model_path": str(model_b)}
                ).status_code == 409
                client.app.state.run_cancellations[run_id] = True
                return "\n".join(lines)

        future = pool.submit(consume)
        assert entered.wait(timeout=TIMEOUT)
        # Closing while the worker thread still owns the running generator must
        # queue the close behind it, not close it from the event-loop thread.
        release.set()
        rest = future.result(timeout=TIMEOUT)

    assert manager._active_calls == 0
    assert client.post("/api/inference/unload").status_code == 200
    assert first.stopped
    assert "generator already executing" not in rest


def test_same_profile_reuse_and_concurrent_chats_share_one_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = threading.Event()
    release = threading.Event()
    barrier = threading.Barrier(2, timeout=TIMEOUT)

    def chat_hook(provider: FakeProvider, call_no: int) -> None:
        barrier.wait()
        entered.set()
        assert release.wait(timeout=TIMEOUT), "generation was never released"

    factory = ProviderFactory(chat_hook=chat_hook)
    client, manager, model_a, model_b = _harness(tmp_path, monkeypatch, factory)
    first = factory.providers[0]

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(lambda: client.post("/api/chat/stream", json={"message": f"hi {i}"}))
            for i in range(2)
        ]
        assert entered.wait(timeout=TIMEOUT)
        assert client.post(
            "/api/inference/load",
            json={
                "model_path": str(model_a),
                "backend": "llama_server",
                "port": 18081,
            },
        ).status_code == 200
        assert manager.provider is first
        assert client.post("/api/inference/unload").status_code == 409
        assert client.post("/api/inference/load", json={"model_path": str(model_b)}).status_code == 409
        release.set()
        responses = [future.result(timeout=TIMEOUT) for future in futures]

    assert [response.status_code for response in responses] == [200, 200]
    assert [_text(_sse_events(response.text)) for response in responses] == ["p1!", "p1!"]
    assert ("stop", "p1") not in factory.events
    assert client.post("/api/inference/unload").status_code == 200
    assert first.stopped


def test_shutdown_during_active_work_stops_owned_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = ProviderFactory()
    monkeypatch.setattr("app.routers.inference.file_tools.ensure_within_roots", lambda *a, **k: None)
    app = create_app(tmp_path / "mf.db", serve_frontend=False)
    manager = InferenceManager(log_dir=tmp_path, shutdown_drain_s=0.2)
    manager._make_provider = factory.make
    manager.load(str(_model_file(tmp_path, "a.gguf")), None, None, "llama_server", 18081)
    app.state.inference = manager
    first = factory.providers[0]

    lease, _ = manager.pin()
    try:
        with TestClient(app) as client:
            assert client.get("/api/inference/status").json()["loaded"] is True
        # Process teardown drains, then stops the owned provider.
        assert first.stopped
    finally:
        lease.release()

    assert manager.provider is None


def test_shutdown_with_active_chat_stops_owned_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = threading.Event()
    release = threading.Event()

    def chat_hook(provider: FakeProvider, call_no: int) -> None:
        entered.set()
        assert release.wait(timeout=TIMEOUT), "generation was never released"

    factory = ProviderFactory(chat_hook=chat_hook)
    monkeypatch.setattr("app.routers.inference.file_tools.ensure_within_roots", lambda *a, **k: None)
    app = create_app(tmp_path / "mf.db", serve_frontend=False)
    manager = InferenceManager(log_dir=tmp_path, shutdown_drain_s=0.2)
    manager._make_provider = factory.make
    manager.load(str(_model_file(tmp_path, "a.gguf")), None, None, "llama_server", 18081)
    app.state.inference = manager
    first = factory.providers[0]

    with ThreadPoolExecutor(max_workers=1) as pool:
        with TestClient(app) as client:
            future = pool.submit(lambda: client.post("/api/chat/stream", json={"message": "hi"}))
            assert entered.wait(timeout=TIMEOUT)

            async def shutdown_now() -> None:
                context = app.router.lifespan_context(app)
                await context.__aenter__()
                await context.__aexit__(None, None, None)

            client.portal.call(shutdown_now)
            assert first.stopped
            release.set()
            response = future.result(timeout=TIMEOUT)

    assert response.status_code in {200, 409, 500}
    assert manager._active_calls == 0
    assert first.stopped


def test_shutdown_does_not_mask_cleanup_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = ProviderFactory()
    monkeypatch.setattr("app.routers.inference.file_tools.ensure_within_roots", lambda *a, **k: None)
    app = create_app(tmp_path / "mf.db", serve_frontend=False)
    manager = InferenceManager(log_dir=tmp_path)
    manager._make_provider = factory.make
    manager.load(str(_model_file(tmp_path, "a.gguf")), None, None, "llama_server", 18081)
    app.state.inference = manager
    first = factory.providers[0]

    def broken_stop() -> None:
        raise RuntimeError("cleanup boom")

    monkeypatch.setattr(first, "stop", broken_stop)
    with pytest.raises(RuntimeError, match="cleanup boom"):
        with TestClient(app):
            pass


@pytest.mark.parametrize("separate", [True, False])
def test_stream_timings_reach_terminal_status_only(tmp_path, monkeypatch, separate):
    from unittest.mock import Mock

    factory = ProviderFactory()
    client, _, _, _ = _harness(tmp_path, monkeypatch, factory)
    http = Mock()
    provider = LlamaServerProvider(http=http, log_dir=tmp_path)
    provider.process = object()
    monkeypatch.setattr(factory.providers[0], "chat_deltas", provider.chat_deltas)
    expected = {"prompt_n": 32, "prompt_ms": 250.5, "predicted_n": 4, "predicted_per_second": 10.25}
    chunks = [{"choices": [{"delta": {"reasoning_content": "thinking"}}]},
              {"choices": [{"delta": {"content": "answer"}}]}]
    if separate:
        chunks.append({"choices": []})
    chunks[-1]["timings"] = {**expected, "prompt_per_second": float("nan"),
                             "predicted_ms": -2, "private": "not a metric"}
    http.post.return_value.iter_lines.return_value = [
        *["data: " + json.dumps(c) for c in chunks], "data: [DONE]"
    ]
    events = _sse_events(client.post("/api/chat/stream", json={"message": "hi", "use_tools": False}).text)
    assert _text(events) == "answer"
    assert events[-1] == {"done": True}
    assert events[-2]["run_status"] == "completed"
    assert events[-2]["timings"] == expected
    assert all("timings" not in event for event in events[:-2])
    run = client.app.state.store.get_run(events[0]["run_id"])
    assert run["events"][-1]["payload"]["timings"] == expected

    http.post.return_value.iter_lines.return_value = [
        'data: {"choices":[{"delta":{"content":"again"}}],"timings":{"predicted_n":true,"prompt_n":1.5}}',
        "data: [DONE]",
    ]
    second = _sse_events(client.post("/api/chat/stream", json={"message": "again", "use_tools": False}).text)
    assert _text(second) == "again"
    assert second[-1] == {"done": True}
    assert second[-2]["run_status"] == "completed"
    assert "timings" not in second[-2]


def test_tool_stream_filters_terminal_timings(tmp_path, monkeypatch):
    def complete(*args, **kwargs):
        return {
            "message": {"role": "assistant", "content": "answer"},
            "timings": {"prompt_n": 3, "unexpected": 1, "predicted_ms": float("nan")},
        }

    client, *_ = _harness(tmp_path, monkeypatch, ProviderFactory(complete_hook=complete))
    store = client.app.state.store
    store.add_scan_root(str(tmp_path))
    store.set_setting("file_tools_enabled", True)
    events = _sse_events(client.post("/api/chat/stream", json={"message": "hi", "use_tools": True}).text)
    assert events[-2]["run_status"] == "completed"
    assert events[-2]["timings"] == {"prompt_n": 3}
    assert store.get_run(events[0]["run_id"])["events"][-1]["payload"]["timings"] == {"prompt_n": 3}
