from pathlib import Path
from typing import Any

import pytest

from app.providers.llama_server import LlamaServerProvider


class FakeProcess:
    def __init__(self) -> None:
        self.pid = 4242
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return 0 if self.terminated or self.killed else None

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True

    def wait(self, timeout: float | None = None) -> int:
        return 0


class FakeHttp:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, Any]] = []
        self.adapters = [{"id": 0, "scale": 1.0}, {"id": 1, "scale": 1.0}]

    def get(self, url: str, timeout: float = 5.0) -> Any:
        self.calls.append(("GET", url, None))
        if url.endswith("/health"):
            return FakeResponse(200, {"status": "ok"})
        if url.endswith("/lora-adapters"):
            return FakeResponse(200, self.adapters)
        raise AssertionError(url)

    def post(self, url: str, json: Any = None, timeout: float = 5.0) -> Any:
        self.calls.append(("POST", url, json))
        if url.endswith("/lora-adapters"):
            self.adapters = json
            return FakeResponse(200, {"success": True})
        if url.endswith("/v1/chat/completions"):
            return FakeStreamResponse(
                [
                    'data: {"choices":[{"delta":{"content":"Hi"}}]}',
                    "data: [DONE]",
                ]
            )
        raise AssertionError(url)


class FakeResponse:
    def __init__(self, status_code: int, payload: Any) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeStreamResponse:
    def __init__(self, lines: list[str]) -> None:
        self.status_code = 200
        self._lines = lines

    def iter_lines(self) -> list[str]:
        return self._lines

    def raise_for_status(self) -> None:
        return None


def test_llama_server_start_uses_lora_init_without_apply_and_zeros_scales(tmp_path: Path) -> None:
    model = tmp_path / "base.gguf"
    adapter_a = tmp_path / "a.gguf"
    adapter_b = tmp_path / "b.gguf"
    for path in (model, adapter_a, adapter_b):
        path.write_bytes(b"gguf")

    launched: dict[str, Any] = {}
    http = FakeHttp()

    def runner(command: list[str], log_path: Path) -> FakeProcess:
        launched["command"] = command
        launched["log_path"] = log_path
        return FakeProcess()

    provider = LlamaServerProvider(
        binary="llama-server",
        runner=runner,
        http=http,
        log_dir=tmp_path / "logs",
        port_checker=lambda host, port: True,
    )
    provider.start(
        {
            "base_model": str(model),
            "adapter_slots": [
                {"id": 0, "path": str(adapter_a), "scale": 0.0},
                {"id": 1, "path": str(adapter_b), "scale": 0.0},
            ],
            "launch_flags": [],
            "port": 18081,
            "parameters": {"n_ctx": 2048, "n_gpu_layers": 20},
        }
    )

    command = launched["command"]
    assert command[0] == "llama-server"
    assert "-m" in command and str(model) in command
    assert command.count("--lora") == 1
    lora_arg = command[command.index("--lora") + 1]
    assert lora_arg == f"{adapter_a},{adapter_b}"
    assert "--lora-init-without-apply" in command
    assert "--port" in command and "18081" in command
    assert "--no-cache-prompt" in command
    zero_posts = [call for call in http.calls if call[0] == "POST" and call[1].endswith("/lora-adapters")]
    assert zero_posts
    assert zero_posts[0][2] == [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.0}]
    assert provider.list_adapters() == [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.0}]


def test_llama_server_chat_sends_per_request_lora_blend(tmp_path: Path) -> None:
    model = tmp_path / "base.gguf"
    adapter = tmp_path / "a.gguf"
    model.write_bytes(b"gguf")
    adapter.write_bytes(b"lora")
    http = FakeHttp()
    provider = LlamaServerProvider(
        binary="llama-server",
        runner=lambda command, log_path: FakeProcess(),
        http=http,
        log_dir=tmp_path / "logs",
        port_checker=lambda host, port: True,
    )
    provider.start(
        {
            "base_model": str(model),
            "adapter_slots": [
                {"id": 0, "path": str(adapter), "scale": 0.0},
                {"id": 1, "path": str(adapter), "scale": 0.0},
            ],
            "port": 18081,
            "parameters": {},
        }
    )

    tokens = list(
        provider.chat(
            [{"role": "user", "content": "hi"}],
            adapters=[{"id": 0, "scale": 0.7}, {"id": 1, "scale": 0.3}],
            scales=[],
            params={"temperature": 0.2},
        )
    )

    chat_calls = [call for call in http.calls if call[1].endswith("/v1/chat/completions")]
    assert chat_calls
    payload = chat_calls[0][2]
    assert payload["lora"] == [{"id": 0, "scale": 0.7}, {"id": 1, "scale": 0.3}]
    assert payload["stream"] is True
    assert payload["cache_prompt"] is False
    assert tokens == ["Hi"]

    # An adapter that was never launched must fail loudly, not silently bind to slot 0.
    with pytest.raises(RuntimeError, match="not (loaded|registered)"):
        list(
            provider.chat(
                [{"role": "user", "content": "hi"}],
                adapters=[{"id": 99, "scale": 0.5}],
                scales=[],
                params={},
            )
        )


def test_llama_server_port_conflict_raises(tmp_path: Path) -> None:
    model = tmp_path / "base.gguf"
    model.write_bytes(b"gguf")
    provider = LlamaServerProvider(
        binary="llama-server",
        runner=lambda command, log_path: FakeProcess(),
        http=FakeHttp(),
        log_dir=tmp_path / "logs",
        port_checker=lambda host, port: False,
    )
    try:
        provider.start({"base_model": str(model), "adapter_slots": [], "port": 18081, "parameters": {}})
        raise AssertionError("expected port conflict")
    except RuntimeError as error:
        assert "18081" in str(error)


def test_llama_server_stop_terminates_process(tmp_path: Path) -> None:
    model = tmp_path / "base.gguf"
    model.write_bytes(b"gguf")
    process = FakeProcess()
    provider = LlamaServerProvider(
        binary="llama-server",
        runner=lambda command, log_path: process,
        http=FakeHttp(),
        log_dir=tmp_path / "logs",
        port_checker=lambda host, port: True,
    )
    provider.start({"base_model": str(model), "adapter_slots": [], "port": 18081, "parameters": {}})
    provider.stop()
    assert process.terminated is True
    assert provider.health()["ok"] is False


class FakeCompleteHttp(FakeHttp):
    def post(self, url: str, json: Any = None, timeout: float = 5.0) -> Any:
        if url.endswith("/v1/chat/completions"):
            self.calls.append(("POST", url, json))
            return FakeResponse(
                200,
                {
                    "choices": [{"message": {"role": "assistant", "content": "done"}}],
                    "timings": {"predicted_ms": 12},
                },
            )
        return super().post(url, json, timeout)


def complete_provider(http: FakeCompleteHttp) -> LlamaServerProvider:
    provider = LlamaServerProvider(http=http)
    provider.process = FakeProcess()
    return provider


def test_complete_synthesis_omits_tools_and_returns_timings() -> None:
    http = FakeCompleteHttp()
    provider = complete_provider(http)
    tools = [{"type": "function", "function": {"name": "read_file"}}]

    result = provider.complete([], [], [], {}, tools=tools, tool_choice="none")

    payload = http.calls[-1][2]
    assert "tools" not in payload and "tool_choice" not in payload
    assert result == {
        "message": {"role": "assistant", "content": "done"},
        "timings": {"predicted_ms": 12},
    }


def test_complete_tool_call_sends_tools_and_auto_choice() -> None:
    http = FakeCompleteHttp()
    provider = complete_provider(http)
    tools = [{"type": "function", "function": {"name": "read_file"}}]

    result = provider.complete([], [], [], {}, tools=tools, tool_choice="auto")

    payload = http.calls[-1][2]
    assert payload["tools"] == tools
    assert payload["tool_choice"] == "auto"
    assert result["message"]["content"] == "done"
    assert result["timings"] == {"predicted_ms": 12}


def test_sse_deltas_separate_reasoning_and_content(monkeypatch):
    import json

    from app.providers.llama_server import LlamaServerProvider

    provider = LlamaServerProvider(
        binary="llama-server",
        runner=lambda command, log_path: None,
        http=object(),
        log_dir=Path("/tmp"),
        port_checker=lambda host, port: True,
    )
    lines = [
        'data: ' + json.dumps({"choices": [{"delta": {"reasoning_content": "think "}}]}),
        'data: ' + json.dumps({"choices": [{"delta": {"reasoning_content": "more"}}]}),
        'data: ' + json.dumps({"choices": [{"delta": {"content": "Hello"}}]}),
        "data: [DONE]",
    ]
    deltas = list(provider._deltas_from_sse(lines))
    assert deltas == [("reasoning", "think "), ("reasoning", "more"), ("content", "Hello")]
    assert list(provider._tokens_from_sse(lines)) == ["Hello"]
