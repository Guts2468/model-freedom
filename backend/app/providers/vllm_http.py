from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Iterator

import httpx

from app.providers.llama_server import default_port_checker


def default_vllm_runner(command: list[str], env: dict[str, str], log_path: Path) -> subprocess.Popen[bytes]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_path.open("ab")
    merged = os.environ.copy()
    merged.update(env)
    return subprocess.Popen(
        command,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        env=merged,
        start_new_session=True,
    )


class VllmHttpProvider:
    def __init__(
        self,
        runner: Callable[[list[str], dict[str, str], Path], Any] | None = None,
        http: Any | None = None,
        log_dir: Path | None = None,
        port_checker: Callable[[str, int], bool] | None = None,
        host: str = "127.0.0.1",
    ) -> None:
        self.runner = runner or default_vllm_runner
        self.http = http or httpx
        self.log_dir = Path(log_dir) if log_dir is not None else Path("data") / "logs"
        self.port_checker = port_checker or default_port_checker
        self.host = host
        self.process: Any = None
        self.port = 18082
        self.model_path: str | None = None
        self.adapters: list[dict[str, Any]] = []

    def start(self, profile: dict[str, Any]) -> None:
        self.stop()
        if self.runner is default_vllm_runner and shutil.which("vllm") is None:
            raise RuntimeError("vllm is not installed in this runtime")
        port = int(profile.get("port") or 18082)
        if not self.port_checker(self.host, port):
            raise RuntimeError(f"Port {port} is already in use")
        model = str(profile["base_model"])
        command = [
            "vllm",
            "serve",
            model,
            "--enable-lora",
            "--max-loras",
            "4",
            "--max-lora-rank",
            "32",
            "--host",
            self.host,
            "--port",
            str(port),
        ]
        env = {"VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True"}
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"vllm-{port}.log"
        self.process = self.runner(command, env, log_path)
        self.port = port
        self.model_path = model
        self.adapters = []
        self._wait_until_healthy()
        for slot in profile.get("adapter_slots") or []:
            if slot.get("path"):
                self.load_adapter(slot)

    def stop(self) -> None:
        process = self.process
        self.process = None
        self.model_path = None
        self.adapters = []
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except Exception:
                process.kill()

    def list_adapters(self) -> list[dict[str, Any]]:
        return list(self.adapters)

    def load_adapter(self, adapter: dict[str, Any]) -> dict[str, Any]:
        name = str(adapter.get("name") or adapter.get("id") or Path(str(adapter["path"])).name)
        payload = {
            "lora_name": name,
            "lora_path": str(adapter["path"]),
            "load_inplace": True,
        }
        response = self.http.post(self._url("/v1/load_lora_adapter"), json=payload, timeout=60.0)
        response.raise_for_status()
        record = {"id": name, "name": name, "path": str(adapter["path"]), "scale": float(adapter.get("scale", 1.0))}
        self.adapters = [item for item in self.adapters if item.get("name") != name]
        self.adapters.append(record)
        return record

    def unload_adapter(self, adapter_id: int | str) -> None:
        name = str(adapter_id)
        response = self.http.post(
            self._url("/v1/unload_lora_adapter"),
            json={"lora_name": name},
            timeout=30.0,
        )
        response.raise_for_status()
        self.adapters = [item for item in self.adapters if str(item.get("name")) != name]

    def chat(
        self,
        messages: list[dict[str, str]],
        adapters: list[dict[str, Any]],
        scales: list[float],
        params: dict[str, Any],
    ) -> Iterator[str]:
        if self.process is None:
            raise RuntimeError("No model is loaded")
        model_name = self.model_path or ""
        if adapters:
            model_name = str(adapters[0].get("id") or adapters[0].get("name") or model_name)
        payload = {
            "model": model_name,
            "messages": messages,
            "stream": True,
            "temperature": float((params or {}).get("temperature", 0.8)),
        }
        if (params or {}).get("max_tokens"):
            payload["max_tokens"] = int(params["max_tokens"])
        url = self._url("/v1/chat/completions")
        stream = getattr(self.http, "stream", None)
        if callable(stream) and self.http is httpx:
            with stream("POST", url, json=payload, timeout=120.0) as response:
                response.raise_for_status()
                yield from self._tokens_from_sse(response.iter_lines())
            return
        response = self.http.post(url, json=payload, timeout=120.0)
        response.raise_for_status()
        yield from self._tokens_from_sse(response.iter_lines())

    def health(self) -> dict[str, Any]:
        running = self.process is not None and self.process.poll() is None
        ok = False
        reason = "vLLM is not running"
        if running:
            try:
                response = self.http.get(self._url("/health"), timeout=2.0)
                ok = response.status_code == 200
                reason = "Backend available" if ok else f"Health check failed: HTTP {response.status_code}"
            except Exception as error:
                reason = str(error)
        return {
            "ok": ok,
            "backend": "vllm_http",
            "backend_available": shutil.which("vllm") is not None,
            "reason": reason,
            "model_path": self.model_path,
            "port": self.port,
        }

    def _tokens_from_sse(self, lines: Any) -> Iterator[str]:
        for line in lines:
            if not line:
                continue
            text = line.decode("utf-8") if isinstance(line, bytes) else str(line)
            if text.startswith("event:") and text[6:].strip() == "error":
                raise RuntimeError("Inference stream reported an error")
            if not text.startswith("data:"):
                continue
            data = text[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("error") is not None:
                raise RuntimeError("Inference stream reported an error")
            choices = chunk.get("choices") or []
            if not choices:
                continue
            content = (choices[0].get("delta") or {}).get("content")
            if content:
                yield str(content)
        else:
            raise RuntimeError("Inference stream ended before [DONE]")

    def _wait_until_healthy(self, timeout_s: float = 120.0) -> None:
        deadline = time.time() + timeout_s
        last_error = "vLLM did not become healthy"
        while time.time() < deadline:
            if self.process is not None and self.process.poll() is not None:
                raise RuntimeError("vLLM exited during startup")
            try:
                response = self.http.get(self._url("/health"), timeout=1.0)
                if response.status_code == 200:
                    return
                last_error = f"Health check failed: HTTP {response.status_code}"
            except Exception as error:
                last_error = str(error)
            time.sleep(0.05 if self.runner is not default_vllm_runner else 0.5)
        self.stop()
        raise RuntimeError(last_error)

    def _url(self, path: str) -> str:
        return f"http://{self.host}:{self.port}{path}"
