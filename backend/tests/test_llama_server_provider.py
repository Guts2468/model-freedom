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


def test_llama_server_stop_logs_abnormal_exit_without_log_contents(tmp_path: Path, caplog) -> None:
    import logging

    model = tmp_path / "base.gguf"
    model.write_bytes(b"gguf")
    log_path = tmp_path / "logs" / "llama-server-18081.log"

    class AbortingProcess(FakeProcess):
        def poll(self) -> int | None:
            return -6 if (self.terminated or self.killed) else None

    process = AbortingProcess()
    provider = LlamaServerProvider(
        binary="llama-server",
        runner=lambda command, path: process,
        http=FakeHttp(),
        log_dir=tmp_path / "logs",
        port_checker=lambda host, port: True,
    )
    provider.start({"base_model": str(model), "adapter_slots": [], "port": 18081, "parameters": {}})
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        "SENSITIVE_PROMPT_MARKER corrupted size vs. prev_size while consolidating\n"
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        provider.stop()

    assert process.terminated is True
    assert provider.process is None
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1
    message = warnings[0]
    assert "abnormally during stop" in message
    assert "SIGABRT" in message and "-6" in message
    assert "4242" in message
    assert str(log_path) in message
    assert "SENSITIVE_PROMPT_MARKER" not in message
    assert "corrupted size" not in message


def test_llama_server_graceful_stop_does_not_log_warning(tmp_path: Path, caplog) -> None:
    import logging

    model = tmp_path / "base.gguf"
    model.write_bytes(b"gguf")
    process = FakeProcess()
    provider = LlamaServerProvider(
        binary="llama-server",
        runner=lambda command, path: process,
        http=FakeHttp(),
        log_dir=tmp_path / "logs",
        port_checker=lambda host, port: True,
    )
    provider.start({"base_model": str(model), "adapter_slots": [], "port": 18081, "parameters": {}})
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        provider.stop()

    assert process.terminated is True
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


def test_llama_server_startup_crash_reports_actionable_safe_diagnostics(tmp_path: Path) -> None:
    model = tmp_path / "base.gguf"
    model.write_bytes(b"gguf")
    log_path = tmp_path / "logs" / "llama-server-18081.log"
    log_path.parent.mkdir(parents=True)
    log_path.write_text("out of memory from earlier run\n")

    def crash(command, path):
        with path.open("a") as handle:
            handle.write("SENSITIVE_API_KEY_MARKER\ncorrupted size vs. prev_size while consolidating\n")
        return process

    class CrashedProcess(FakeProcess):
        def poll(self) -> int | None:
            return -6

    process = CrashedProcess()
    provider = LlamaServerProvider(
        binary="llama-server",
        runner=crash,
        http=FakeHttp(),
        log_dir=tmp_path / "logs",
        port_checker=lambda host, port: True,
    )

    with pytest.raises(RuntimeError) as excinfo:
        provider.start(
            {"base_model": str(model), "adapter_slots": [], "port": 18081, "parameters": {}}
        )

    message = str(excinfo.value)
    assert "exited during startup" in message
    assert "SIGABRT" in message and "-6" in message
    assert "4242" in message
    assert "memory exhausted" not in message
    assert "native crash" in message
    assert str(log_path) not in message
    assert "SENSITIVE_API_KEY_MARKER" not in message
    assert "corrupted size" not in message
    assert provider.process is None


def test_forced_kill_is_reported(tmp_path, caplog):
    import subprocess

    class SlowProcess(FakeProcess):
        def poll(self):
            return -9 if self.killed else None

        def wait(self, timeout=None):
            if not self.killed:
                raise subprocess.TimeoutExpired("llama-server", timeout)
            return -9

    provider = LlamaServerProvider(log_dir=tmp_path)
    process = SlowProcess()
    provider.process = process
    provider.stop()
    assert process.terminated and process.killed
    assert "returncode -9" in caplog.text


def test_clean_exit_with_gpu_compilation_error_is_visible(tmp_path, caplog):
    provider = LlamaServerProvider(log_dir=tmp_path)
    provider.process = FakeProcess()
    provider.log_path = tmp_path / "server.log"
    provider.log_path.write_text("PRIVATE_MARKER\nNVVM compilation failed: 3\n")
    provider.stop()
    assert "GPU compilation failure" in caplog.text
    assert "PRIVATE_MARKER" not in caplog.text

def test_forced_kill_is_reported_even_with_windows_returncode_one(tmp_path, caplog, monkeypatch):
    import logging
    import subprocess

    import app.providers.llama_server as llama_server

    from types import SimpleNamespace
    monkeypatch.setattr(llama_server, "os", SimpleNamespace(name="nt"))

    class SlowProcess(FakeProcess):
        def poll(self):
            return 1 if self.killed else None

        def wait(self, timeout=None):
            if not self.killed:
                raise subprocess.TimeoutExpired("llama-server", timeout)
            return 1

    provider = LlamaServerProvider(log_dir=tmp_path)
    process = SlowProcess()
    provider.process = process
    with caplog.at_level(logging.WARNING):
        provider.stop()
    assert process.terminated and process.killed
    assert "forced kill" in caplog.text
    assert "returncode 1" in caplog.text


@pytest.mark.parametrize(("error", "hint"), [
    (FileNotFoundError, "executable not found"),
    (PermissionError, "permission denied"),
    (OSError, "could not launch"),
])
def test_runner_error_has_safe_actionable_message(tmp_path, error, hint):
    model = tmp_path / "base.gguf"
    model.write_bytes(b"gguf")

    def runner(command, path):
        raise error("SENSITIVE_BINARY_MARKER")

    provider = LlamaServerProvider(
        runner=runner, http=FakeHttp(), log_dir=tmp_path, port_checker=lambda *_: True,
    )
    with pytest.raises(RuntimeError, match=hint) as exc:
        provider.start({"base_model": str(model), "port": 18081})
    assert "SENSITIVE_BINARY_MARKER" not in str(exc.value)
    assert provider.process is None


def test_log_hints_cover_current_launch_and_chunk_boundaries(tmp_path):
    provider = LlamaServerProvider(log_dir=tmp_path)
    provider.log_path = tmp_path / "server.log"
    old = b"out of memory\n"
    provider._log_start = len(old)
    provider.log_path.write_bytes(
        old + b"NVVM compilation failed".ljust(65530) + b"double free" + b" " * 70000
    )
    assert provider._log_hints() == ["GPU compilation failure", "native crash"]


def test_health_timeout_has_safe_reason(tmp_path, monkeypatch):
    import httpx
    from app.providers import llama_server

    class Unreachable:
        def get(self, *args, **kwargs):
            raise httpx.ConnectError("PRIVATE_MARKER")

    provider = LlamaServerProvider(log_dir=tmp_path, http=Unreachable())
    ticks = iter([0, 0, 2])
    monkeypatch.setattr(llama_server.time, "time", lambda: next(ticks))
    with pytest.raises(RuntimeError) as exc:
        provider._wait_until_healthy(timeout_s=1)
    assert "could not connect" in str(exc.value)
    assert "PRIVATE_MARKER" not in str(exc.value)


def test_log_permission_loss_does_not_break_stop(tmp_path, monkeypatch):
    provider = LlamaServerProvider(log_dir=tmp_path)
    provider.process = FakeProcess()
    provider.log_path = tmp_path / "server.log"

    def inaccessible(path):
        raise PermissionError("log inaccessible")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "is_file", inaccessible)
        provider.stop()
    assert provider.process is None


def test_log_scan_caps_large_logs_without_splicing_signatures(tmp_path):
    provider = LlamaServerProvider(log_dir=tmp_path)
    provider.log_path = tmp_path / "server.log"
    window = 512 * 1024
    provider.log_path.write_bytes(
        b"NVVM compilation failed".ljust(window - 7) + b"double "
        + b"out of memory" + b"free".ljust(window - 14) + b"failed to bind"
    )
    assert provider._log_hints() == ["port unavailable", "GPU compilation failure"]


def test_diagnostic_codes_detect_unexpected_zero_exit_once(tmp_path, monkeypatch):
    class ExitedZeroProcess(FakeProcess):
        def poll(self):
            return 0

    provider = LlamaServerProvider(log_dir=tmp_path)
    provider.process = ExitedZeroProcess()
    provider.log_path = tmp_path / "server.log"
    provider.log_path.write_text("corrupted size vs. prev_size\n")
    scans = []
    original = provider._log_hints

    def counted():
        scans.append(1)
        return original()

    monkeypatch.setattr(provider, "_log_hints", counted)
    provider.health()
    provider.health()
    assert provider.diagnostic_codes() == ["unexpected_exit", "native_crash"]
    assert len(scans) == 1


def test_health_while_running_does_not_read_logs(tmp_path, monkeypatch):
    provider = LlamaServerProvider(log_dir=tmp_path, http=FakeHttp())
    provider.process = FakeProcess()
    provider.log_path = tmp_path / "server.log"

    def unexpected_read():
        raise AssertionError("health must not read logs while running")

    monkeypatch.setattr(provider, "_log_hints", unexpected_read)
    assert provider.health()["ok"] is True
    assert provider.diagnostic_codes() == []


def test_diagnostic_codes_include_stop_failures_and_persist_until_start(tmp_path):
    import subprocess

    class SlowProcess(FakeProcess):
        def poll(self):
            return -9 if self.killed else None

        def wait(self, timeout=None):
            if not self.killed:
                raise subprocess.TimeoutExpired("llama-server", timeout)
            return -9

    provider = LlamaServerProvider(log_dir=tmp_path)
    provider.process = SlowProcess()
    provider.log_path = tmp_path / "server.log"
    provider.log_path.write_text("NVVM compilation failed: 3\n")
    provider.stop()

    assert provider.diagnostic_codes() == ["forced_kill", "gpu_compilation"]
    provider.stop()
    assert provider.diagnostic_codes() == ["forced_kill", "gpu_compilation"]

    model = tmp_path / "base.gguf"
    model.write_bytes(b"gguf")
    provider.http = FakeHttp()
    provider.port_checker = lambda host, port: True
    provider.runner = lambda command, path: FakeProcess()
    provider.start({"base_model": str(model), "adapter_slots": [], "port": 18081, "parameters": {}})
    assert provider.diagnostic_codes() == []


def test_stop_marks_already_exited_process_as_unexpected(tmp_path):
    class ExitedZeroProcess(FakeProcess):
        def poll(self):
            return 0

    provider = LlamaServerProvider(log_dir=tmp_path)
    provider.process = ExitedZeroProcess()
    provider.stop()
    assert provider.diagnostic_codes() == ["unexpected_exit"]


def test_stop_records_native_crash_when_sigsegv_has_no_log_signature(tmp_path, caplog):
    import logging

    class SegfaultProcess(FakeProcess):
        def poll(self):
            return -11 if (self.terminated or self.killed) else None

        def wait(self, timeout=None):
            return -11

    provider = LlamaServerProvider(log_dir=tmp_path)
    provider.process = SegfaultProcess()
    provider.log_path = tmp_path / "server.log"
    provider.log_path.write_text("SENSITIVE_PROMPT_MARKER\n")
    with caplog.at_level(logging.WARNING):
        provider.stop()

    assert provider.diagnostic_codes() == ["native_crash"]
    message = caplog.records[-1].getMessage()
    assert "abnormally during stop" in message
    assert "SIGSEGV" in message and "-11" in message
    assert "SENSITIVE_PROMPT_MARKER" not in message


def test_stop_records_unexpected_exit_for_other_abnormal_exit(tmp_path, caplog):
    import logging

    class AbnormalExitProcess(FakeProcess):
        def poll(self):
            return 2 if (self.terminated or self.killed) else None

        def wait(self, timeout=None):
            return 2

    provider = LlamaServerProvider(log_dir=tmp_path)
    provider.process = AbnormalExitProcess()
    provider.log_path = tmp_path / "server.log"
    with caplog.at_level(logging.WARNING):
        provider.stop()

    assert provider.diagnostic_codes() == ["unexpected_exit"]
    assert "returncode 2" in caplog.records[-1].getMessage()
