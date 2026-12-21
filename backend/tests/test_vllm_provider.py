from typing import Any

from app.providers.vllm_http import VllmHttpProvider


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


class FakeHttp:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, Any]] = []

    def get(self, url: str, timeout: float = 5.0) -> FakeResponse:
        self.calls.append(("GET", url, None))
        return FakeResponse(200, {"status": "ok"})

    def post(self, url: str, json: Any = None, timeout: float = 5.0) -> Any:
        self.calls.append(("POST", url, json))
        if url.endswith("/v1/chat/completions"):
            return FakeStreamResponse(
                [
                    'data: {"choices":[{"delta":{"content":"Yo"}}]}',
                    "data: [DONE]",
                ]
            )
        return FakeResponse(200, {"success": True})


class FakeProcess:
    def poll(self) -> int | None:
        return None

    def terminate(self) -> None:
        return None

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None:
        return None


def test_vllm_start_command_enables_lora() -> None:
    launched: dict[str, Any] = {}
    http = FakeHttp()

    def runner(command: list[str], env: dict[str, str], log_path) -> FakeProcess:
        launched["command"] = command
        launched["env"] = env
        return FakeProcess()

    provider = VllmHttpProvider(runner=runner, http=http, port_checker=lambda host, port: True)
    provider.start(
        {
            "base_model": "/models/quantized-base",
            "adapter_slots": [],
            "port": 18082,
            "parameters": {},
        }
    )
    command = launched["command"]
    assert command[:2] == ["vllm", "serve"]
    assert "--enable-lora" in command
    assert "--max-loras" in command
    assert launched["env"]["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] == "True"


def test_vllm_load_adapter_uses_inplace() -> None:
    http = FakeHttp()
    provider = VllmHttpProvider(
        runner=lambda command, env, log_path: FakeProcess(),
        http=http,
        port_checker=lambda host, port: True,
    )
    provider.start({"base_model": "/models/quantized-base", "adapter_slots": [], "port": 18082, "parameters": {}})
    provider.load_adapter({"name": "writer", "path": "/loras/writer"})
    load_calls = [call for call in http.calls if call[1].endswith("/v1/load_lora_adapter")]
    assert load_calls
    assert load_calls[0][2]["load_inplace"] is True
    tokens = list(provider.chat([{"role": "user", "content": "hi"}], [{"id": "writer", "scale": 1.0}], [], {}))
    chat = [call for call in http.calls if call[1].endswith("/v1/chat/completions")][0][2]
    assert chat["model"] == "writer"
    assert tokens == ["Yo"]
