from __future__ import annotations

import ctypes
import json
import os
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Generator, Iterator

import httpx


def resolve_lora_path(raw: str) -> str:
    """Resolve a LoRA path and reject values llama-server cannot delimit.

    llama-server documents --lora as a comma-separated list with no escaping
    for commas inside a filename, so a path containing a comma cannot be
    passed without changing adapter boundaries.
    """
    path = Path(str(raw)).expanduser()
    resolved = str(path.resolve())
    if "," in resolved:
        raise RuntimeError(
            "LoRA adapter path cannot be passed to llama-server because it "
            f"contains a comma: {resolved}. llama-server --lora accepts only "
            "a comma-separated list with no path escaping; move or rename the "
            "adapter so its path contains no comma."
        )
    return resolved


def default_port_checker(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


_PARENT_DEATH_WRAPPER = r"""
import ctypes, os, signal, sys
parent = int(sys.argv[1])
if sys.platform == "linux":
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(1, signal.SIGTERM)
    except Exception:
        pass
    if os.getppid() != parent:
        os._exit(128 + int(signal.SIGTERM))
os.execvp(sys.argv[2], sys.argv[2:])
"""


class _OwnedChildSpawner:
    """Spawn owned children from one long-lived thread.

    Linux PR_SET_PDEATHSIG is delivered when the creating *thread* exits, so
    children must not be started from FastAPI worker threads.
    """

    def __init__(self) -> None:
        self._queue: queue.Queue[Any] = queue.Queue()
        self._thread = threading.Thread(
            target=self._run,
            name="owned-child-spawner",
            daemon=True,
        )
        self._thread.start()

    def spawn(self, command: list[str], log_path: Path) -> subprocess.Popen[bytes]:
        done = threading.Event()
        box: dict[str, Any] = {}
        self._queue.put((command, log_path, done, box))
        if not done.wait(timeout=30):
            raise RuntimeError("Timed out starting owned inference child")
        if "error" in box:
            raise box["error"]
        return box["proc"]

    def _run(self) -> None:
        while True:
            command, log_path, done, box = self._queue.get()
            try:
                box["proc"] = _spawn_owned_child(command, log_path)
            except Exception as error:  # noqa: BLE001
                box["error"] = error
            done.set()


_SPAWNER = _OwnedChildSpawner()


def _spawn_owned_child(command: list[str], log_path: Path) -> subprocess.Popen[bytes]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_path.open("ab")
    wrapped = command
    kwargs: dict[str, Any] = {
        "stdout": log_handle,
        "stderr": subprocess.STDOUT,
    }
    if os.name == "posix":
        kwargs["start_new_session"] = True
        if sys.platform == "linux":
            frozen = getattr(sys, "frozen", False)
            interpreter = "/usr/bin/python3" if frozen else sys.executable
            if not frozen or os.access(interpreter, os.X_OK):
                wrapped = [interpreter, "-I", "-S", "-c", _PARENT_DEATH_WRAPPER, str(os.getpid()), *command]
    elif os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    try:
        return subprocess.Popen(wrapped, **kwargs)
    finally:
        log_handle.close()


def default_runner(command: list[str], log_path: Path) -> subprocess.Popen[bytes]:
    return _SPAWNER.spawn(command, log_path)


class LlamaServerProvider:
    def __init__(
        self,
        binary: str = "llama-server",
        runner: Callable[[list[str], Path], Any] | None = None,
        http: Any | None = None,
        log_dir: Path | None = None,
        port_checker: Callable[[str, int], bool] | None = None,
        host: str = "127.0.0.1",
    ) -> None:
        self.binary = binary
        self.runner = runner or default_runner
        self.http = http or httpx
        self.log_dir = Path(log_dir) if log_dir is not None else Path("data") / "logs"
        self.port_checker = port_checker or default_port_checker
        self.host = host
        self.process: Any = None
        self.port = 18081
        self.model_path: str | None = None
        self.adapters: list[dict[str, Any]] = []
        self.log_path: Path | None = None

    def start(self, profile: dict[str, Any]) -> None:
        self.stop()
        port = int(profile.get("port") or 18081)
        if not self.port_checker(self.host, port):
            raise RuntimeError(f"Port {port} is already in use")
        model_path = Path(str(profile["base_model"])).expanduser()
        if not model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        slots = [dict(slot) for slot in (profile.get("adapter_slots") or []) if slot.get("path")]
        parameters = profile.get("parameters") or {}
        command = [
            self.binary,
            "-m",
            str(model_path.resolve()),
            "--host",
            self.host,
            "--port",
            str(port),
            "--lora-init-without-apply",
            "--no-cache-prompt",
            "--jinja",
        ]
        if parameters.get("n_ctx"):
            command.extend(["-c", str(int(parameters["n_ctx"]))])
        if parameters.get("n_gpu_layers") is not None:
            command.extend(["-ngl", str(int(parameters["n_gpu_layers"]))])
        lora_paths: list[str] = []
        for slot in slots:
            adapter_path = Path(str(slot["path"])).expanduser()
            if not adapter_path.is_file():
                raise FileNotFoundError(f"LoRA adapter not found: {adapter_path}")
            lora_paths.append(resolve_lora_path(str(adapter_path)))
        if lora_paths:
            # llama.cpp deprecated repeated --lora flags: only the last one is
            # honored. Pass every adapter as one comma-separated list instead.
            command.extend(["--lora", ",".join(lora_paths)])
        command.extend(str(flag) for flag in (profile.get("launch_flags") or []))

        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / f"llama-server-{port}.log"
        self.process = self.runner(command, self.log_path)
        self.port = port
        self.model_path = str(model_path.resolve())
        # Position in the --lora launch order IS the id llama-server exposes on
        # /lora-adapters; it is unrelated to the caller's adapter id.
        self.adapters = [{**slot, "slot": index} for index, slot in enumerate(slots)]
        self._wait_until_healthy()
        if self.adapters:
            zeros = [{"id": int(slot["slot"]), "scale": 0.0} for slot in self.adapters]
            self._post_scales(zeros)

    def _resolve_slot(self, adapter: dict[str, Any]) -> int:
        """Map a caller adapter (db id / name / path) to its launch-order slot."""
        if adapter.get("slot") is not None:
            return int(adapter["slot"])
        keys = ("id", "name", "path")
        for index, known in enumerate(self.adapters):
            for key in keys:
                value = adapter.get(key)
                if value is None or known.get(key) is None:
                    continue
                if str(known.get(key)) == str(value):
                    return int(known.get("slot", index))
        label = adapter.get("name") or adapter.get("id") or adapter.get("path")
        raise RuntimeError(f"Adapter {label!r} is not registered in this llama-server launch")

    def stop(self) -> None:
        process = self.process
        self.process = None
        self.model_path = None
        self.adapters = []
        if process is None:
            return
        if process.poll() is None:
            try:
                process.terminate()
            except Exception:
                pass
            try:
                process.wait(timeout=2)
            except Exception:
                try:
                    process.kill()
                except Exception:
                    pass
                try:
                    process.wait(timeout=1)
                except Exception:
                    pass

    def list_adapters(self) -> list[dict[str, Any]]:
        response = self.http.get(self._url("/lora-adapters"), timeout=5.0)
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, list):
            return payload
        return list(payload.get("lora") or payload.get("adapters") or [])

    def load_adapter(self, adapter: dict[str, Any]) -> dict[str, Any]:
        slot_id = self._resolve_slot(adapter)
        scale = float(adapter.get("scale", 1.0))
        current = self.list_adapters()
        updated = [item for item in current if int(item.get("id", -1)) != slot_id]
        updated.append({"id": slot_id, "scale": scale})
        updated.sort(key=lambda item: int(item.get("id", 0)))
        self._post_scales(updated)
        return {"id": slot_id, "scale": scale}

    def unload_adapter(self, adapter_id: int | str) -> None:
        slot_id = self._resolve_slot({"slot": adapter_id} if str(adapter_id).isdigit() else {"id": adapter_id})
        current = self.list_adapters()
        updated = []
        for item in current:
            scale = 0.0 if int(item.get("id", -1)) == slot_id else float(item.get("scale", 0.0))
            updated.append({"id": int(item.get("id", 0)), "scale": scale})
        self._post_scales(updated)

    def _build_chat_payload(
        self,
        messages: list[dict[str, str]],
        adapters: list[dict[str, Any]],
        scales: list[float],
        params: dict[str, Any],
        *,
        stream: bool,
    ) -> dict[str, Any]:
        lora = []
        for index, adapter in enumerate(adapters):
            scale = scales[index] if index < len(scales) else float(adapter.get("scale", 1.0))
            lora.append({"id": self._resolve_slot(adapter), "scale": float(scale)})
        payload: dict[str, Any] = {
            "messages": messages,
            "stream": stream,
            "cache_prompt": False,
            "temperature": float((params or {}).get("temperature", 0.8)),
            "top_p": float((params or {}).get("top_p", 0.95)),
        }
        if lora:
            payload["lora"] = lora
        if (params or {}).get("max_tokens"):
            payload["max_tokens"] = int(params["max_tokens"])
        return payload

    def chat(
        self,
        messages: list[dict[str, str]],
        adapters: list[dict[str, Any]],
        scales: list[float],
        params: dict[str, Any],
    ) -> Iterator[str]:
        if self.process is None:
            raise RuntimeError("No model is loaded")
        payload = self._build_chat_payload(messages, adapters, scales, params, stream=True)
        yield from self._iter_chat_tokens(payload)

    def chat_deltas(
        self,
        messages: list[dict[str, str]],
        adapters: list[dict[str, Any]],
        scales: list[float],
        params: dict[str, Any],
    ) -> Generator[tuple[str, str], None, dict[str, Any] | None]:
        """Yield only text deltas and return optional timings at exhaustion."""
        if self.process is None:
            raise RuntimeError("No model is loaded")
        payload = self._build_chat_payload(messages, adapters, scales, params, stream=True)
        url = self._url("/v1/chat/completions")
        stream = getattr(self.http, "stream", None)
        if callable(stream) and self.http is httpx:
            with stream("POST", url, json=payload, timeout=120.0) as response:
                response.raise_for_status()
                return (yield from self._deltas_from_sse(response.iter_lines()))
        response = self.http.post(url, json=payload, timeout=120.0)
        response.raise_for_status()
        return (yield from self._deltas_from_sse(response.iter_lines()))

    def _lora_payload(
        self, adapters: list[dict[str, Any]], scales: list[float]
    ) -> list[dict[str, Any]]:
        lora = []
        for index, adapter in enumerate(adapters):
            scale = scales[index] if index < len(scales) else float(adapter.get("scale", 1.0))
            lora.append({"id": self._resolve_slot(adapter), "scale": float(scale)})
        return lora

    def complete(
        self,
        messages: list[dict[str, Any]],
        adapters: list[dict[str, Any]],
        scales: list[float],
        params: dict[str, Any],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> dict[str, Any]:
        """One non-streaming chat completion (used for the tool-calling loop)."""
        if self.process is None:
            raise RuntimeError("No model is loaded")
        lora = self._lora_payload(adapters, scales)
        payload: dict[str, Any] = {
            "messages": messages,
            "stream": False,
            "cache_prompt": False,
            "temperature": float((params or {}).get("temperature", 0.8)),
            "top_p": float((params or {}).get("top_p", 0.95)),
        }
        if lora:
            payload["lora"] = lora
        if tools and tool_choice != "none":
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if (params or {}).get("max_tokens"):
            payload["max_tokens"] = int(params["max_tokens"])
        response = self.http.post(self._url("/v1/chat/completions"), json=payload, timeout=300.0)
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices") or []
        message = (
            choices[0].get("message") or {"role": "assistant", "content": ""}
            if choices
            else {"role": "assistant", "content": ""}
        )
        return {"message": message, "timings": data.get("timings")}

    def health(self) -> dict[str, Any]:
        running = self.process is not None and self.process.poll() is None
        ok = False
        reason = "llama-server is not running"
        if running:
            try:
                response = self.http.get(self._url("/health"), timeout=2.0)
                ok = response.status_code == 200
                reason = "Backend available" if ok else f"Health check failed: HTTP {response.status_code}"
            except Exception as error:
                reason = str(error)
        return {
            "ok": ok,
            "backend": "llama_server",
            "backend_available": True,
            "reason": reason,
            "model_path": self.model_path,
            "port": self.port,
            "log_path": str(self.log_path) if self.log_path else None,
        }


    def _iter_chat_tokens(self, payload: dict[str, Any]) -> Iterator[str]:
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

    def _deltas_from_sse(self, lines: Any) -> Generator[tuple[str, str], None, dict[str, Any] | None]:
        timings = None
        for line in lines:
            if not line:
                continue
            text = line.decode("utf-8") if isinstance(line, bytes) else str(line)
            if not text.startswith("data: "):
                continue
            data = text[6:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            # llama-server may send timing data after the last text delta.
            if isinstance(chunk.get("timings"), dict):
                timings = chunk["timings"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if reasoning:
                yield ("reasoning", str(reasoning))
            content = delta.get("content")
            if content:
                yield ("content", str(content))
        return timings

    def _tokens_from_sse(self, lines: Any) -> Iterator[str]:
        for kind, text in self._deltas_from_sse(lines):
            if kind == "content":
                yield text

    def _url(self, path: str) -> str:
        return f"http://{self.host}:{self.port}{path}"

    def _post_scales(self, scales: list[dict[str, Any]]) -> None:
        response = self.http.post(self._url("/lora-adapters"), json=scales, timeout=10.0)
        response.raise_for_status()

    def _log_tail(self, limit: int = 700) -> str:
        if not self.log_path or not self.log_path.is_file():
            return ""
        try:
            data = self.log_path.read_text(errors="replace")[-limit:].strip()
        except OSError:
            return ""
        return f" (log tail: {data})" if data else ""

    def _wait_until_healthy(self, timeout_s: float = 300.0) -> None:
        deadline = time.time() + timeout_s
        last_error = "llama-server did not become healthy"
        while time.time() < deadline:
            if self.process is not None and self.process.poll() is not None:
                raise RuntimeError(f"llama-server exited during startup{self._log_tail()}")
            try:
                response = self.http.get(self._url("/health"), timeout=1.0)
                if response.status_code == 200:
                    return
                last_error = f"Health check failed: HTTP {response.status_code}"
            except Exception as error:
                last_error = str(error)
            time.sleep(0.05 if self.runner is not default_runner else 0.2)
        self.stop()
        raise RuntimeError(
            f"llama-server did not become healthy within {timeout_s:.0f}s ({last_error}){self._log_tail()}"
        )
