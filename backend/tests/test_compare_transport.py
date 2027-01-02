"""Local transport and stream-validity tests for compare_runs."""

from __future__ import annotations

import importlib.util
import json
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "compare_runs.py"


def load_compare_runs():
    spec = importlib.util.spec_from_file_location("compare_runs_transport", REPO_ROOT / "backend/app/evals/compare_runs.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def compare_runs():
    return load_compare_runs()


def test_parse_sse_preserves_split_utf8_and_crlf(compare_runs) -> None:
    raw = (
        'data: {"reasoning": "think 💭"}\r\n\r\n'
        'data: {"token": "café 😀"}\r\n\r\n'
        'data: {"run_status": "completed"}\r\n\r\n'
        'data: {"done": true}\r\n\r\n'
    ).encode("utf-8")

    events = compare_runs.parse_sse_chunks(raw[index : index + 1] for index in range(len(raw)))
    assembled = compare_runs.assemble_stream(events)

    assert assembled["reasoning"] == "think 💭"
    assert assembled["text"] == "café 😀"
    assert assembled["run_status"] == "completed"
    assert assembled["done"] is True
    assert assembled["error"] is None


@pytest.mark.parametrize(
    "suffix",
    [
        "",
        'data: {"run_status": "completed"}\n\n',
        'data: {"run_status": "partial"}\n\ndata: {"done": true}\n\n',
        'data: {"run_status": "failed"}\n\ndata: {"done": true}\n\n',
        'data: {"run_status": "cancelled"}\n\ndata: {"done": true}\n\n',
        'data: {not-json}\n\ndata: {"done": true}\n\n',
        'data: {"run_status": "completed"}\n\ndata: {"reasoning": "late"}\n\ndata: {"done": true}\n\n',
        'data: {"run_status": "completed"}\n\ndata: {"done": true, "reasoning": "late"}\n\n',
        'data: {"run_status": "completed"}\n\ndata: {"done": true, "token": " "}\n\n',
    ],
    ids=[
        "missing-done",
        "completed-without-done",
        "partial",
        "failed",
        "cancelled",
        "malformed",
        "output-after-terminal-status",
        "reasoning-in-done",
        "token-in-done",
    ],
)
def test_correct_text_never_makes_an_invalid_stream_pass(compare_runs, suffix: str) -> None:
    task = {"id": "json", "kind": "exact_json", "expected": {"ok": True}}
    raw = 'data: {"token": "{\\"ok\\": true}"}\n\n' + suffix
    item = {"task_id": "json", "sse": raw}

    result = compare_runs._score_recorded_item(task, item, "measured")

    assert result["status"] == "fail"
    assert result["failure"]


@pytest.mark.parametrize("recorded_status", ["failed", "partial", "cancelled", "malformed"])
def test_recorded_terminal_status_cannot_be_overridden_by_correct_text(
    compare_runs, recorded_status: str
) -> None:
    task = {"id": "json", "kind": "exact_json", "expected": {"ok": True}}
    item = {
        "task_id": "json",
        "status": recorded_status,
        "failure": f"recorded {recorded_status} detail",
        "sse": 'data: {"token": "{\\"ok\\": true}"}\n\ndata: {"done": true}\n\n',
    }

    result = compare_runs._score_recorded_item(task, item, "measured")

    assert result["status"] == "fail"
    assert recorded_status in result["failure"]


def test_server_error_detail_is_preserved(compare_runs) -> None:
    task = {"id": "json", "kind": "exact_json", "expected": {"ok": True}}
    raw = (
        'data: {"token": "{\\"ok\\": true}"}\n\n'
        'event: error\n'
        'data: {"detail": "backend detail: model exploded"}\n\n'
        'data: {"run_status": "failed"}\n\n'
        'data: {"done": true}\n\n'
    )

    result = compare_runs._score_recorded_item(
        task, {"task_id": "json", "sse": raw}, "measured"
    )

    assert result["status"] == "fail"
    assert "backend detail: model exploded" in result["failure"]


class _Clock:
    def __init__(self) -> None:
        self.value = 0.0

    def perf_counter(self) -> float:
        return self.value


class _LineResponse:
    def __init__(self, lines, clock: _Clock | None = None, answer_line: bytes | None = None) -> None:
        self._lines = iter(lines)
        self._clock = clock
        self._answer_line = answer_line
        self._previous = b""
        self.answer_completed_at: float | None = None

    def readline(self):
        try:
            line, delay = next(self._lines)
        except StopIteration:
            return b""
        if self._clock is not None:
            self._clock.value += delay
        if self._previous == self._answer_line and line in {b"\n", b"\r\n"}:
            self.answer_completed_at = self._clock.value if self._clock else 0.0
        self._previous = line
        return line

    def read(self, size=-1):
        raise AssertionError("SSE transport must process lines instead of response.read()")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None


class _JSONResponse:
    status = 200

    def read(self):
        return b'{"loaded": true}'

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None


class _Opener:
    def __init__(self, responses) -> None:
        self._responses = iter(responses)

    def open(self, request, timeout):
        return next(self._responses)


def test_ttft_is_first_complete_nonblank_answer_event(compare_runs, monkeypatch) -> None:
    clock = _Clock()
    answer_line = b'data: {"token": "A"}\r\n'
    response = _LineResponse(
        [
            (b'data: {"reasoning": "think"}\r\n', 0.01),
            (b"\r\n", 0.01),
            (b'data: {"token": " "}\r\n', 0.01),
            (b"\r\n", 0.01),
            (answer_line, 0.01),
            (b"\r\n", 0.01),
            (b'data: {"token": "B"}\r\n', 2.0),
            (b"\r\n", 2.0),
            (b'data: {"run_status": "completed"}\r\n', 1.0),
            (b"\r\n", 0.0),
            (b'data: {"done": true}\r\n', 0.0),
            (b"\r\n", 0.0),
        ],
        clock,
        answer_line,
    )
    opener = _Opener([response])
    monkeypatch.setattr(compare_runs.urllib.request, "build_opener", lambda *handlers: opener)
    monkeypatch.setattr(compare_runs.time, "perf_counter", clock.perf_counter)

    result = compare_runs._stream_chat("http://127.0.0.1:8765", {"message": "hi"})

    assert response.answer_completed_at == pytest.approx(0.06)
    assert result["ttft_s"] == pytest.approx(response.answer_completed_at)
    assert result["elapsed_s"] == pytest.approx(clock.value)
    assert result["elapsed_s"] > 5.0
    assert result["text"] == " AB"
    assert result["reasoning"] == "think"
    assert result["error"] is None


def test_live_stream_requires_completed_router_status(compare_runs, monkeypatch) -> None:
    response = _LineResponse([
        (b'data: {"token": "correct"}\n', 0.0),
        (b"\n", 0.0),
        (b'data: {"done": true}\n', 0.0),
        (b"\n", 0.0),
    ])
    monkeypatch.setattr(
        compare_runs.urllib.request,
        "build_opener",
        lambda *handlers: _Opener([response]),
    )

    result = compare_runs._stream_chat("http://127.0.0.1:8765", {"message": "hi"})

    assert result["done"] is True
    assert result["error"] is not None
    assert "run_status" in result["error"]


def test_run_live_rejects_failed_correct_text(compare_runs, monkeypatch, tmp_path: Path) -> None:
    task = {
        "id": "json",
        "kind": "exact_json",
        "prompt": "Return JSON",
        "expected": {"ok": True},
    }
    monkeypatch.setattr(
        compare_runs,
        "ensure_loaded_loopback",
        lambda base_url: {"loaded": True, "model_path": "fixture.gguf"},
    )
    monkeypatch.setattr(compare_runs, "load_tasks", lambda fixtures: [task])
    monkeypatch.setattr(
        compare_runs,
        "_stream_chat",
        lambda base_url, payload: {
            "text": '{"ok": true}',
            "error": None,
            "done": True,
            "run_status": "failed",
        },
    )

    report = compare_runs.run_live("http://127.0.0.1:8765", tmp_path)
    measured = report["runs"][0]["measured"][0]

    assert measured["status"] == "fail"
    assert "failed" in measured["failure"]


def test_both_openers_disable_proxy_and_retain_redirect_refusal(compare_runs, monkeypatch) -> None:
    calls = []
    responses = [
        _JSONResponse(),
        _LineResponse([
            (b'data: {"done": true}\n', 0.0),
            (b"\n", 0.0),
        ]),
    ]

    def build_opener(*handlers):
        calls.append(handlers)
        return _Opener([responses.pop(0)])

    monkeypatch.setattr(compare_runs.urllib.request, "build_opener", build_opener)

    compare_runs.http_json("GET", "http://127.0.0.1:8765/api/inference/status")
    compare_runs._stream_chat("http://127.0.0.1:8765", {"message": "hi"})

    assert len(calls) == 2
    for handlers in calls:
        proxies = [handler for handler in handlers if isinstance(handler, urllib.request.ProxyHandler)]
        assert len(proxies) == 1
        assert proxies[0].proxies == {}
        assert any(
            handler is compare_runs._RefuseRedirects
            or isinstance(handler, compare_runs._RefuseRedirects)
            for handler in handlers
        )


def test_actual_router_completed_stream_is_accepted(compare_runs, tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from app.main import create_app

    class FakeInference:
        def status(self):
            return {
                "loaded": True,
                "backend": "fake",
                "model_path": "local-fixture.gguf",
                "parameters": {"n_ctx": 1024},
            }

        def supports_tools(self):
            return False

        def unload(self):
            return {"loaded": False}

        def stream(self, messages, parameters=None, adapters=None):
            yield "router "
            yield "answer"

    app = create_app(db_path=tmp_path / "mf.db", serve_frontend=False)
    app.state.inference = FakeInference()
    with TestClient(app) as client:
        response = client.post(
            "/api/chat/stream",
            json={"message": "hello", "history": [], "use_tools": False},
        )

    assert response.status_code == 200
    lines = [(line, 0.0) for line in response.content.splitlines(keepends=True)]
    monkeypatch.setattr(
        compare_runs.urllib.request,
        "build_opener",
        lambda *handlers: _Opener([_LineResponse(lines)]),
    )
    assembled = compare_runs._stream_chat(
        "http://127.0.0.1:8765", {"message": "hello", "use_tools": False}
    )
    assert assembled["error"] is None
    assert assembled["done"] is True
    assert assembled["run_status"] == "completed"
    assert assembled["text"] == "router answer"


def test_live_sampling_and_model_change(compare_runs, monkeypatch):
    status = {"model_path": "original", "parameters": {"temperature": 0.0, "top_p": 1.0}}
    monkeypatch.setattr(compare_runs, "ensure_loaded_loopback", lambda url: status)

    def stream(url, payload):
        assert payload["parameters"] == status["parameters"]
        status["model_path"] = "replacement"
        return {}

    monkeypatch.setattr(compare_runs, "_stream_chat", stream)
    with pytest.raises(compare_runs.CompareRunsError, match="configuration changed"):
        compare_runs.run_live("http://127.0.0.1:8765")


def _completed_stream(text: str = "KEEP: ready") -> dict:
    return {
        "text": text,
        "error": None,
        "done": True,
        "run_status": "completed",
        "prompt_tokens": 4,
        "completion_tokens": 2,
        "elapsed_s": 0.1,
        "ttft_s": 0.01,
        "tokens_per_second": 20.0,
    }


def test_status_snapshot_keeps_enabled_adapter_ids_and_zero_scales(compare_runs) -> None:
    snapshot = compare_runs._status_snapshot(
        {
            "loaded": True,
            "model_path": "fixture.gguf",
            "backend": "llama_server",
            "parameters": {"n_ctx": 1024, "temperature": 0.0},
            "adapters": [
                {"id": 7, "slot": 0, "scale": 0.0, "enabled": True, "path": "/loras/a.gguf"},
                {"id": 8, "slot": 1, "scale": 0.8, "enabled": False, "path": "/loras/b.gguf"},
                {"id": "writer", "slot": 2, "alpha": 0.4, "enabled": True, "path": "/loras/c.gguf"},
            ],
        }
    )
    assert snapshot["adapter_scales"] == [
        {"id": 7, "scale": 0.0, "slot": 0, "path": "/loras/a.gguf"},
        {"id": "writer", "scale": 0.4, "slot": 2, "path": "/loras/c.gguf"},
    ]


def test_status_snapshot_detects_adapter_path_change_with_same_identity(compare_runs) -> None:
    def status(path: str) -> dict:
        return {
            "loaded": True,
            "model_path": "fixture.gguf",
            "backend": "llama_server",
            "parameters": {"n_ctx": 1024, "temperature": 0.0},
            "adapters": [
                {"id": 7, "slot": 0, "scale": 0.5, "enabled": True, "path": path},
            ],
        }

    before = compare_runs._status_snapshot(status("/loras/a.gguf"))
    after = compare_runs._status_snapshot(status("/loras/b.gguf"))
    assert before["adapter_scales"] == [
        {"id": 7, "scale": 0.5, "slot": 0, "path": "/loras/a.gguf"}
    ]
    assert after["adapter_scales"] == [
        {"id": 7, "scale": 0.5, "slot": 0, "path": "/loras/b.gguf"}
    ]
    assert before != after


def test_run_live_aborts_when_adapter_path_changes(compare_runs, monkeypatch, tmp_path: Path) -> None:
    status = {
        "loaded": True,
        "model_path": "fixture.gguf",
        "backend": "llama_server",
        "parameters": {"n_ctx": 1024, "temperature": 0.0},
        "adapters": [
            {"id": 7, "slot": 0, "scale": 0.5, "enabled": True, "path": "/loras/a.gguf"},
        ],
    }
    monkeypatch.setattr(compare_runs, "ensure_loaded_loopback", lambda url: status)
    monkeypatch.setattr(
        compare_runs,
        "load_tasks",
        lambda fixtures: [
            {
                "id": "json",
                "kind": "exact_json",
                "prompt": "Return JSON",
                "expected": {"ok": True},
            }
        ],
    )

    def stream(url, payload):
        status["adapters"][0]["path"] = "/loras/b.gguf"
        return _completed_stream('{"ok": true}')

    monkeypatch.setattr(compare_runs, "_stream_chat", stream)
    with pytest.raises(compare_runs.CompareRunsError, match="configuration changed"):
        compare_runs.run_live("http://127.0.0.1:8765", tmp_path)


def test_run_live_rejects_llama_cpp_inprocess_adapters(
    compare_runs, monkeypatch, tmp_path: Path
) -> None:
    status = {
        "loaded": True,
        "model_path": "fixture.gguf",
        "backend": "llama_cpp_inprocess",
        "parameters": {"temperature": 0.0},
        "adapters": [
            {"id": 7, "slot": 0, "scale": 0.5, "enabled": True, "path": "/loras/a.gguf"},
        ],
    }
    monkeypatch.setattr(compare_runs, "ensure_loaded_loopback", lambda url: status)
    monkeypatch.setattr(compare_runs, "load_tasks", lambda fixtures: [])
    monkeypatch.setattr(
        compare_runs,
        "_stream_chat",
        lambda url, payload: (_ for _ in ()).throw(
            AssertionError("must not score adapters that modify shared scales")
        ),
    )
    with pytest.raises(compare_runs.CompareRunsError, match="llama_cpp_inprocess"):
        compare_runs.run_live("http://127.0.0.1:8765", tmp_path)


def test_run_live_sends_reported_adapter_ids_and_scales_for_warmup_and_measured(
    compare_runs, monkeypatch, tmp_path: Path
) -> None:
    status = {
        "loaded": True,
        "model_path": "fixture.gguf",
        "backend": "llama_server",
        "parameters": {"n_ctx": 1024, "temperature": 0.0, "top_p": 1.0},
        "adapters": [
            {"id": 7, "slot": 0, "scale": 0.0, "enabled": True, "path": "/loras/a.gguf"},
            {"id": 8, "slot": 1, "scale": 1.0, "enabled": False, "path": "/loras/b.gguf"},
        ],
    }
    payloads: list[dict] = []
    monkeypatch.setattr(compare_runs, "ensure_loaded_loopback", lambda url: status)
    monkeypatch.setattr(
        compare_runs,
        "load_tasks",
        lambda fixtures: [
            {
                "id": "json",
                "kind": "exact_json",
                "prompt": "Return JSON",
                "expected": {"ok": True},
            }
        ],
    )

    def stream(url, payload):
        payloads.append(payload)
        return _completed_stream('{"ok": true}')

    monkeypatch.setattr(compare_runs, "_stream_chat", stream)
    report = compare_runs.run_live("http://127.0.0.1:8765", tmp_path)
    claimed = report["runs"][0]["adapter_scales"]
    assert claimed == [{"id": 7, "scale": 0.0, "slot": 0, "path": "/loras/a.gguf"}]
    assert len(payloads) == 2
    from app.routers.inference import ChatStreamRequest

    for payload in payloads:
        assert payload["adapters"] == [{"id": 7, "scale": 0.0, "slot": 0}]
        assert payload["parameters"] == {"temperature": 0.0, "top_p": 1.0}
        assert payload["use_tools"] is False
        ChatStreamRequest.model_validate(payload)


def test_run_live_rejects_ambiguous_adapter_mapping(compare_runs, monkeypatch, tmp_path: Path) -> None:
    status = {
        "loaded": True,
        "model_path": "fixture.gguf",
        "backend": "llama_server",
        "parameters": {"temperature": 0.0},
        "adapters": [
            {"slot": 0, "scale": 0.5, "enabled": True},
            {"id": 0, "slot": 1, "scale": 0.7, "enabled": True},
        ],
    }
    monkeypatch.setattr(compare_runs, "ensure_loaded_loopback", lambda url: status)
    monkeypatch.setattr(compare_runs, "load_tasks", lambda fixtures: [])
    monkeypatch.setattr(
        compare_runs,
        "_stream_chat",
        lambda url, payload: (_ for _ in ()).throw(AssertionError("must not score ambiguous adapters")),
    )
    with pytest.raises(compare_runs.CompareRunsError, match="adapter"):
        compare_runs.run_live("http://127.0.0.1:8765", tmp_path)


def test_run_live_rejects_unsupported_vllm_adapter_mapping(
    compare_runs, monkeypatch, tmp_path: Path
) -> None:
    status = {
        "loaded": True,
        "model_path": "fixture.gguf",
        "backend": "vllm_http",
        "parameters": {"temperature": 0.0},
        "adapters": [{"id": "lora-a", "scale": 1.0, "enabled": True}],
    }
    monkeypatch.setattr(compare_runs, "ensure_loaded_loopback", lambda url: status)
    monkeypatch.setattr(compare_runs, "load_tasks", lambda fixtures: [])
    monkeypatch.setattr(
        compare_runs,
        "_stream_chat",
        lambda url, payload: (_ for _ in ()).throw(AssertionError("must not score unsupported adapters")),
    )
    with pytest.raises(compare_runs.CompareRunsError, match="Unsupported"):
        compare_runs.run_live("http://127.0.0.1:8765", tmp_path)


@pytest.mark.parametrize("adapters", [
    [{"id": 1, "scale": float("nan")}],
    [{"id": 1, "scale": float("inf")}],
    [{"id": 1, "scale": 0, "slot": 0}, {"id": 2, "scale": 1, "slot": 0}],
    [{"id": 1, "scale": 1, "slot": -1}],
])
def test_invalid_live_adapter_values(compare_runs, adapters):
    with pytest.raises(compare_runs.CompareRunsError, match="adapter"):
        compare_runs._enabled_adapter_selections({"backend": "llama_server", "adapters": adapters})
