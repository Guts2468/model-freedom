from __future__ import annotations

import ctypes
import json
import logging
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


logger = logging.getLogger(__name__)

_LOG_SIGNATURES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "port unavailable",
        ("address already in use", "failed to bind", "couldn't bind"),
    ),
    (
        "memory exhausted",
        (
            "out of memory",
            "failed to allocate",
            "alloc failed",
            "cuda malloc failed",
            "cudamalloc failed",
            "vulkan allocation failed",
        ),
    ),
    (
        "missing runtime dependency",
        ("error while loading shared libraries", "cannot open shared object file"),
    ),
    ("GPU compilation failure", ("nvvm compilation failed",)),
    (
        "native crash",
        (
            "corrupted size vs. prev_size",
            "corrupted double-linked list",
            "free(): invalid",
            "double free",
            "munmap_chunk()",
            "ggml_assert",
            "terminate called after throwing",
        ),
    ),
)

_DIAGNOSTIC_ORDER = (
    "unexpected_exit",
    "forced_kill",
    "gpu_compilation",
    "native_crash",
)
_LOG_HINT_DIAGNOSTICS = {
    "GPU compilation failure": "gpu_compilation",
    "native crash": "native_crash",
}

_HINT_ACTIONS = {
    "port unavailable": "check whether the configured port is already bound",
    "memory exhausted": "check available memory/VRAM and reduce context size or GPU layers",
    "missing runtime dependency": "check the llama-server binary and its shared library dependencies",
    "GPU compilation failure": "check the GPU driver and llama-server runtime compatibility",
    "native crash": "llama-server terminated abnormally; inspect the server log and runtime/GPU driver state",
}


_NATIVE_FATAL_SIGNALS = frozenset(
    value
    for name in ("SIGSEGV", "SIGABRT", "SIGBUS", "SIGILL", "SIGFPE", "SIGSYS")
    if (value := getattr(signal, name, None)) is not None
)


def _describe_exit(returncode: int | None) -> str:
    if returncode is None:
        return "exit status unknown"
    if returncode < 0:
        signum = -returncode
        try:
            name = signal.Signals(signum).name
        except ValueError:
            name = f"signal {signum}"
        return f"returncode {returncode} ({name})"
    return f"returncode {returncode}"


def _is_native_fatal_returncode(returncode: int | None) -> bool:
    return returncode is not None and returncode < 0 and -returncode in _NATIVE_FATAL_SIGNALS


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
        self._log_start = 0
        self._diagnostics: set[str] = set()
        self._exit_observed = False

    def diagnostic_codes(self) -> list[str]:
        codes = getattr(self, "_diagnostics", ())
        return [code for code in _DIAGNOSTIC_ORDER if code in codes]

    def _record_hint_diagnostics(self, hints: list[str]) -> None:
        for hint in hints:
            code = _LOG_HINT_DIAGNOSTICS.get(hint)
            if code:
                self._diagnostics.add(code)

    def _observe_unexpected_exit(self) -> None:
        if self._exit_observed:
            return
        self._exit_observed = True
        self._diagnostics.add("unexpected_exit")
        # Read the log once per observed exit; health polls reuse this result.
        self._record_hint_diagnostics(self._log_hints())

    def start(self, profile: dict[str, Any]) -> None:
        self.stop()
        self._diagnostics = set()
        self._exit_observed = False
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
        # Logs are appended per port. Ignore diagnostics from earlier loads.
        try:
            self._log_start = self.log_path.stat().st_size
        except FileNotFoundError:
            self._log_start = 0
        try:
            self.process = self.runner(command, self.log_path)
        except OSError as error:
            self.process = None
            if isinstance(error, FileNotFoundError):
                message = (
                    "Failed to start llama-server: executable not found. "
                    "Check that the llama-server binary is installed, executable, "
                    "and available on PATH."
                )
            elif isinstance(error, PermissionError):
                message = (
                    "Failed to start llama-server: permission denied executing the "
                    "binary. Check the configured llama-server binary permissions "
                    "and that it is executable."
                )
            else:
                message = (
                    "Failed to start llama-server: the operating system could not "
                    "launch the process. Check that the configured llama-server "
                    "binary exists, is executable, and that the process can be "
                    "spawned in this environment."
                )
            raise RuntimeError(message) from None
        self.port = port
        self.model_path = str(model_path.resolve())
        # Position in the --lora launch order IS the id llama-server exposes on
        # /lora-adapters; it is unrelated to the caller's adapter id.
        self.adapters = [{**slot, "slot": index} for index, slot in enumerate(slots)]
        try:
            self._wait_until_healthy()
            if self.adapters:
                zeros = [{"id": int(slot["slot"]), "scale": 0.0} for slot in self.adapters]
                self._post_scales(zeros)
        except Exception:
            self.stop()
            raise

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
        pid = getattr(process, "pid", None)
        running = process.poll() is None
        if not running and not self._exit_observed:
            self._exit_observed = True
            self._diagnostics.add("unexpected_exit")
        forced_kill = False
        if running:
            try:
                process.terminate()
                # Allow Vulkan teardown within the desktop shutdown budget.
                process.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired, TimeoutError):
                if process.poll() is None:
                    forced_kill = True
                    try:
                        process.kill()
                        process.wait(timeout=1)
                    except (OSError, subprocess.TimeoutExpired, TimeoutError):
                        logger.warning("Could not reap llama-server pid=%s", pid)
        returncode = process.poll()
        expected = {0}
        if running:
            expected.add(1 if os.name == "nt" else -signal.SIGTERM)
        if forced_kill:
            self._diagnostics.add("forced_kill")
        elif returncode not in expected:
            self._diagnostics.add(
                "native_crash" if _is_native_fatal_returncode(returncode) else "unexpected_exit"
            )
        hints = self._log_hints()
        self._record_hint_diagnostics(hints)
        if not forced_kill and returncode in expected:
            issues = [hint for hint in hints if hint in {"native crash", "GPU compilation failure"}]
            if issues:
                logger.warning("llama-server log reported %s despite %s, log_path=%s",
                               ", ".join(issues), _describe_exit(returncode), self.log_path)
        else:
            logger.warning(
                "llama-server %s: pid=%s port=%s status=%s log_path=%s",
                "required a forced kill attempt" if forced_kill else "exited abnormally during stop",
                pid,
                self.port,
                _describe_exit(returncode),
                self.log_path,
            )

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
        process = self.process
        running = process is not None and process.poll() is None
        if process is not None and not running and self.process is process:
            self._observe_unexpected_exit()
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
        else:
            raise RuntimeError("Inference stream ended before [DONE]")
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

    def _log_hints(self) -> list[str]:
        """Classify known failures without exposing raw log contents."""
        if not self.log_path:
            return []
        # Bound synchronous shutdown I/O. Preserve early startup and late teardown
        # signatures without joining unrelated bytes across a skipped middle.
        window = 512 * 1024
        try:
            if not self.log_path.is_file():
                return []
            with self.log_path.open("rb") as handle:
                end = handle.seek(0, os.SEEK_END)
                size = max(0, end - self._log_start)
                handle.seek(self._log_start)
                if size <= 2 * window:
                    samples = (handle.read(size).lower(),)
                else:
                    head = handle.read(window).lower()
                    handle.seek(end - window)
                    samples = (head, handle.read(window).lower())
        except OSError:
            return []
        return [
            label for label, needles in _LOG_SIGNATURES
            if any(needle.encode("ascii") in sample for needle in needles for sample in samples)
        ]

    def _startup_failure_details(self, prefix: str, returncode: int | None, pid: Any) -> str:
        details = [f"{prefix}: {_describe_exit(returncode)}"]
        if pid is not None:
            details.append(f"pid={pid}")
        hints = self._log_hints()
        if hints:
            actions = "; ".join(_HINT_ACTIONS[hint] for hint in hints)
            details.append(f"likely issue(s): {', '.join(hints)} ({actions})")
        else:
            details.append(
                "check whether the port is free, model/adapter paths are valid, "
                "and llama-server runtime dependencies are available"
            )
        return "; ".join(details)

    def _wait_until_healthy(self, timeout_s: float = 300.0) -> None:
        deadline = time.time() + timeout_s
        last_error = "llama-server did not become healthy"
        while time.time() < deadline:
            returncode = self.process.poll() if self.process is not None else None
            if returncode is not None:
                pid = getattr(self.process, "pid", None)
                raise RuntimeError(
                    self._startup_failure_details(
                        "llama-server exited during startup", returncode, pid
                    )
                )
            try:
                response = self.http.get(self._url("/health"), timeout=1.0)
                if response.status_code == 200:
                    return
                last_error = f"Health check failed: HTTP {response.status_code}"
            except (httpx.TimeoutException, TimeoutError):
                last_error = "health check timed out waiting for llama-server"
            except (httpx.ConnectError, ConnectionError):
                last_error = f"could not connect to llama-server on port {self.port}"
            except Exception as error:
                last_error = f"health check failed ({type(error).__name__})"
            time.sleep(0.05 if self.runner is not default_runner else 0.2)
        pid = getattr(self.process, "pid", None)
        returncode = self.process.poll() if self.process is not None else None
        raise RuntimeError(
            self._startup_failure_details(
                f"llama-server did not become healthy within {timeout_s:.0f}s ({last_error})",
                returncode,
                pid,
            )
        )
