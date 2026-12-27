"""Provider lifecycle and chat-scoped provider pins.

Remaining gaps outside the single /api/chat/stream request scope:
- /api/evals/bench and /api/evals/refusals stream multiple prompts without a
  pin; each individual stream call is reserved, but a load between iterations
  can switch providers mid-eval.
- /api/context/{chat_id}/compact snapshots status then calls compact_chat
  without a pin (compaction invoked inside /api/chat/stream is pinned).
- Pin lifetime is one HTTP stream; multi-request client flows are not pinned
  across request boundaries.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator

from app.providers.base import ServingBackend
from app.providers.llama_cpp_inprocess import DEFAULT_PARAMETERS, LlamaCppInprocessProvider
from app.providers.llama_server import LlamaServerProvider
from app.providers.vllm_http import VllmHttpProvider

try:
    import llama_cpp  # type: ignore
except Exception:
    llama_cpp = None  # type: ignore


# Request-scoped keys that are not part of the sampler defaults but must still
# reach the provider (e.g. a bench run that asks for 16 tokens).
PASSTHROUGH_PARAMETERS: tuple[str, ...] = ("max_tokens",)
DEFAULT_SHUTDOWN_DRAIN_S = 2.0
OWNED_PID_FILENAME = "owned-inference.pid"


def owned_inference_pid_path(log_dir: Path | None) -> Path | None:
    if log_dir is None:
        return None
    return Path(log_dir) / OWNED_PID_FILENAME


def read_process_identity(pid: int) -> dict[str, Any] | None:
    """Return a stable identity for pid, or None if it cannot be verified."""
    if pid <= 0:
        return None
    proc = Path(f"/proc/{pid}")
    if proc.is_dir():
        try:
            stat = (proc / "stat").read_text(encoding="utf-8")
            starttime = stat[stat.rfind(")") + 2 :].split()[19]
            return {"pid": pid, "starttime": starttime}
        except (OSError, IndexError):
            return None
    try:
        output = subprocess.check_output(
            ["ps", "-p", str(pid), "-o", "lstart="],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    if not output:
        return None
    return {"pid": pid, "starttime": output}


def write_owned_pid_record(path: Path, pid: int) -> None:
    identity = read_process_identity(pid) or {"pid": pid}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(identity), encoding="utf-8")
    tmp.replace(path)


def _load_pid_record(path: Path) -> dict[str, Any] | None:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        try:
            return {"pid": int(raw)}
        except ValueError:
            return None
    if isinstance(payload, dict) and "pid" in payload:
        return payload
    return None


def _identity_matches(record: dict[str, Any]) -> bool:
    pid = int(record["pid"])
    current = read_process_identity(pid)
    if current is None:
        return False
    recorded_start = record.get("starttime")
    # Match start time, not cmdline: the Linux parent-death wrapper execs into
    # llama-server, which changes argv while keeping pid and starttime.
    if recorded_start is None:
        return False
    return str(recorded_start) == str(current.get("starttime"))


def _pid_alive(pid: int) -> bool:
    waitpid = getattr(os, "waitpid", None)
    if callable(waitpid):
        try:
            waited, _status = waitpid(pid, os.WNOHANG)
            if waited == pid:
                return False
        except ChildProcessError:
            pass
        except OSError:
            pass
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        state = stat[stat.rfind(")") + 2]
        if state == "Z":
            return False
    except OSError:
        pass
    return True


def reap_owned_inference_children(pid_file: Path | None, timeout_s: float = 1.0) -> None:
    """Stop a previously recorded owned inference child. Never scans other PIDs."""
    if pid_file is None:
        return
    path = Path(pid_file)
    if not path.is_file():
        return
    record = _load_pid_record(path)
    if record is None:
        path.unlink(missing_ok=True)
        return
    try:
        pid = int(record["pid"])
    except (KeyError, TypeError, ValueError):
        path.unlink(missing_ok=True)
        return
    if pid <= 0 or pid == os.getpid() or not _pid_alive(pid) or not _identity_matches(record):
        path.unlink(missing_ok=True)
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        path.unlink(missing_ok=True)
        return
    deadline = time.time() + timeout_s
    while time.time() < deadline and _pid_alive(pid):
        time.sleep(0.05)
    if _pid_alive(pid) and _identity_matches(record):
        try:
            os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
        except OSError:
            pass
    path.unlink(missing_ok=True)


class InferenceBusyError(RuntimeError):
    """Raised when a load or unload would disturb in-flight inference."""


class ProviderLease:
    """Pinned provider identity for the lifetime of one chat request.

    A lease holds a reservation (and therefore blocks replacement/unload) from
    chat validation until the response stream is closed. Calls made with this
    lease always target the captured provider, never a later replacement.
    """

    def __init__(self, manager: InferenceManager, provider: Any) -> None:
        self._manager = manager
        self.provider = provider
        self.active = True

    @property
    def manager(self) -> InferenceManager:
        return self._manager

    def release(self) -> None:
        manager = self._manager
        with manager._lock:
            if not self.active:
                return
            self.active = False
            manager._pins.discard(self)
            manager._release()

    def __enter__(self) -> ProviderLease:
        return self

    def __exit__(self, *args: Any) -> None:
        self.release()


class InferenceManager:
    def __init__(
        self,
        log_dir: Path | None = None,
        shutdown_drain_s: float = DEFAULT_SHUTDOWN_DRAIN_S,
    ) -> None:
        self.log_dir = log_dir
        self.shutdown_drain_s = shutdown_drain_s
        self.provider: Any = None
        self.backend = ServingBackend.llama_server
        self.model_path: str | None = None
        self.parameters: dict[str, Any] = {}
        self.adapters: list[dict[str, Any]] = []
        # Serializes load/unload and active-call reservations so two clicks (or
        # two browser tabs) cannot race on the same port or kill each other's
        # server while a provider is generating.
        self._lock = threading.RLock()
        self._load_signature: str | None = None
        self._active_calls = 0
        self._pins: set[ProviderLease] = set()
        self._shutting_down = False
        self._idle = threading.Event()
        self._idle.set()
        self._shutdown_lock = threading.Lock()

    def _backend_reason(self) -> str:
        if self.backend == ServingBackend.llama_server:
            return "llama-server available" if shutil.which("llama-server") else "llama-server is not installed"
        if self.backend == ServingBackend.vllm_http:
            return "vLLM available" if shutil.which("vllm") else "vllm is not installed in this runtime"
        if llama_cpp is None:
            return "llama-cpp-python is not installed in this runtime"
        return "Backend available"

    def _backend_available(self) -> bool:
        if self.backend == ServingBackend.llama_server:
            return shutil.which("llama-server") is not None
        if self.backend == ServingBackend.vllm_http:
            return shutil.which("vllm") is not None
        return llama_cpp is not None

    def _backend_availability(self) -> dict[str, bool]:
        return {
            "llama_server": shutil.which("llama-server") is not None,
            "llama_cpp_inprocess": llama_cpp is not None,
            "vllm_http": shutil.which("vllm") is not None,
        }

    def status(self) -> dict[str, Any]:
        provider = self.provider
        health = provider.health() if provider is not None else {}
        loaded = provider is not None and bool(health.get("ok"))
        return {
            "backend_available": self._backend_available() if provider is None else True,
            "backends": self._backend_availability(),
            "reason": health.get("reason") or self._backend_reason(),
            "loaded": loaded,
            "model_path": self.model_path,
            "parameters": self.parameters,
            "adapters": self.adapters,
            "backend": self.backend.value,
            "port": health.get("port"),
            "platform": platform.system(),
            "python": sys.version.split()[0],
            "device": "auto",
        }

    def _ensure_idle_locked(self) -> None:
        if self._active_calls:
            raise InferenceBusyError(
                f"Model is busy: {self._active_calls} inference request(s) in progress; "
                "wait for them to finish before unloading or replacing the model"
            )

    def _ensure_accepting_locked(self) -> None:
        if self._shutting_down:
            raise InferenceBusyError("Inference is shutting down")

    def _acquire(self, pin: ProviderLease | None = None) -> Any:
        """Atomically capture the provider and reserve it against stop/replace."""
        with self._lock:
            self._ensure_accepting_locked()
            if pin is not None:
                if pin.manager is not self or not pin.active:
                    raise RuntimeError("Provider pin is no longer active")
                provider = pin.provider
            else:
                provider = self.provider
                if provider is None:
                    raise RuntimeError("No model is loaded")
            self._active_calls += 1
            self._idle.clear()
        return provider

    def pin(self) -> tuple[ProviderLease, dict[str, Any]]:
        """Pin the current provider and return (lease, status) atomically.

        The lease is acquired before chat validation so a concurrent load or
        unload cannot swap the provider between validation and first token, or
        between tool-loop calls. Release the lease in a finally block.
        """
        with self._lock:
            self._ensure_accepting_locked()
            provider = self.provider
            if provider is None:
                raise RuntimeError("No model is loaded")
            status = self.status()
            lease = ProviderLease(self, provider)
            self._pins.add(lease)
            self._active_calls += 1
            self._idle.clear()
            return lease, status

    def _release(self) -> None:
        with self._lock:
            self._active_calls = max(0, self._active_calls - 1)
            if self._active_calls == 0:
                self._idle.set()
                if self._shutting_down and self.backend == ServingBackend.llama_cpp_inprocess:
                    self._unload_locked()

    @staticmethod
    def _assert_ready(provider: Any) -> None:
        if not provider.health().get("ok"):
            raise RuntimeError("No model is loaded")

    def _owned_pid_path(self) -> Path | None:
        return owned_inference_pid_path(self.log_dir)

    def _record_owned_pid_locked(self) -> None:
        path = self._owned_pid_path()
        if path is None:
            return
        process = getattr(self.provider, "process", None)
        pid = getattr(process, "pid", None)
        # Record only processes we spawned. Fake test doubles must never be reaped.
        if isinstance(pid, int) and pid > 0 and hasattr(process, "args"):
            write_owned_pid_record(path, pid)
            return
        path.unlink(missing_ok=True)

    def _clear_owned_pid_locked(self) -> None:
        path = self._owned_pid_path()
        if path is not None:
            path.unlink(missing_ok=True)

    def _unload_locked(self) -> None:
        provider = self.provider
        self.provider = None
        self.model_path = None
        self.parameters = {}
        self.adapters = []
        self.backend = ServingBackend.llama_server
        self._load_signature = None
        if provider is not None:
            provider.stop()
        self._clear_owned_pid_locked()

    def unload(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_accepting_locked()
            self._ensure_idle_locked()
            self._unload_locked()
        return self.status()

    def shutdown(self, timeout: float | None = None) -> dict[str, Any]:
        """Drain active calls for a bounded time, then stop the owned provider.

        Unlike unload(), this path is reserved for process teardown. Ordinary
        unload and replacement still reject busy work with InferenceBusyError.
        """
        drain_s = self.shutdown_drain_s if timeout is None else timeout
        with self._shutdown_lock:
            with self._lock:
                if self.provider is None and self._active_calls == 0:
                    self._shutting_down = True
                    self._clear_owned_pid_locked()
                    return self.status()
                self._shutting_down = True
            self._idle.wait(timeout=max(0.0, drain_s))
            with self._lock:
                # Native inference shares our address space. Its last reservation
                # owns teardown if it outlives the shutdown deadline.
                if self._active_calls and self.backend == ServingBackend.llama_cpp_inprocess:
                    return self.status()
                try:
                    self._unload_locked()
                except Exception:
                    reap_owned_inference_children(self._owned_pid_path())
                    raise
            return self.status()

    @staticmethod
    def _merge_parameters(parameters: dict[str, Any] | None) -> dict[str, Any]:
        merged = dict(DEFAULT_PARAMETERS)
        if parameters:
            allowed = set(DEFAULT_PARAMETERS) | set(PASSTHROUGH_PARAMETERS)
            merged.update({key: value for key, value in parameters.items() if key in allowed})
        return merged

    def _make_provider(self, backend: ServingBackend) -> Any:
        if backend == ServingBackend.llama_server:
            return LlamaServerProvider(log_dir=self.log_dir)
        if backend == ServingBackend.vllm_http:
            return VllmHttpProvider(log_dir=self.log_dir)
        if backend == ServingBackend.llama_cpp_inprocess:
            return LlamaCppInprocessProvider()
        raise RuntimeError(f"Unsupported backend: {backend}")

    def load(
        self,
        model_path: str,
        parameters: dict[str, Any] | None = None,
        loras: list[dict[str, Any]] | None = None,
        backend: str | ServingBackend | None = None,
        port: int | None = None,
        launch_flags: list[str] | None = None,
    ) -> dict[str, Any]:
        selected = ServingBackend(backend) if backend else ServingBackend.llama_cpp_inprocess
        path = Path(model_path).expanduser()
        if selected != ServingBackend.vllm_http and not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")

        merged = self._merge_parameters(parameters)
        adapter_configs = [dict(adapter) for adapter in (loras or [])]
        # `id` is the caller's adapter identity (DB row id / name). llama-server
        # addresses adapters by their --lora launch-order position, which is a
        # different number, so the slot index is carried separately.
        slots: list[dict[str, Any]] = []
        for index, adapter in enumerate(adapter_configs):
            slot = dict(adapter)
            slot["slot"] = index
            slot.setdefault("scale", adapter.get("alpha", 1.0))
            slots.append(slot)

        resolved_model = str(path.resolve()) if path.exists() else model_path
        resolved_port = port or (18081 if selected == ServingBackend.llama_server else 18082)
        signature = json.dumps(
            {
                "backend": selected.value,
                "model": resolved_model,
                "parameters": merged,
                "adapters": [[slot.get("path"), slot.get("scale"), slot.get("slot"), slot.get("enabled", True)] for slot in slots],
                "port": resolved_port,
                "launch_flags": list(launch_flags or []),
            },
            sort_keys=True,
            default=str,
        )
        with self._lock:
            self._ensure_accepting_locked()
            if (
                self.provider is not None
                and self._load_signature == signature
                and bool(self.provider.health().get("ok"))
            ):
                # Duplicate load of the exact same configuration: keep the
                # already-running server instead of restarting it.
                return self.status()
            self._ensure_idle_locked()
            self._unload_locked()
            provider = self._make_provider(selected)
            profile = {
                "base_model": resolved_model,
                "parameters": merged,
                "adapter_slots": slots,
                "launch_flags": launch_flags or [],
                "port": resolved_port,
            }
            try:
                provider.start(profile)
            except Exception:
                # Never leave an orphaned server behind after a failed start.
                try:
                    provider.stop()
                except Exception:
                    pass
                raise
            self.provider = provider
            self.backend = selected
            self.model_path = profile["base_model"]
            self.parameters = merged
            self.adapters = slots
            self._load_signature = signature
            self._record_owned_pid_locked()
        return self.status()

    def supports_tools(self) -> bool:
        return isinstance(self.provider, LlamaServerProvider)

    def complete(
        self,
        messages: list[dict[str, Any]],
        parameters: dict[str, Any] | None = None,
        adapters: list[dict[str, Any]] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        pin: ProviderLease | None = None,
    ) -> dict[str, Any]:
        provider = self._acquire(pin)
        try:
            self._assert_ready(provider)
            if not hasattr(provider, "complete"):
                raise RuntimeError("Loaded backend does not support tool calling")
            sampling = self._merge_parameters(parameters)
            request_adapters = [dict(adapter) for adapter in (adapters or [])]
            scales = [float(adapter.get("scale", 1.0)) for adapter in request_adapters]
            return provider.complete(
                messages,
                request_adapters,
                scales,
                sampling,
                tools=tools,
                tool_choice=tool_choice,
            )
        finally:
            self._release()

    def stream(
        self,
        messages: list[dict[str, str]],
        parameters: dict[str, Any] | None = None,
        adapters: list[dict[str, Any]] | None = None,
        pin: ProviderLease | None = None,
    ) -> Iterator[str]:
        provider = self._acquire(pin)
        try:
            self._assert_ready(provider)
            sampling = self._merge_parameters(parameters)
            request_adapters = [dict(adapter) for adapter in (adapters or [])]
            scales = [float(adapter.get("scale", 1.0)) for adapter in request_adapters]
            yield from provider.chat(messages, request_adapters, scales, sampling)
        finally:
            self._release()

    def stream_deltas(
        self,
        messages: list[dict[str, Any]],
        parameters: dict[str, Any] | None = None,
        adapters: list[dict[str, Any]] | None = None,
        pin: ProviderLease | None = None,
    ) -> Iterator[tuple[str, str]]:
        """Yield (kind, text) deltas where kind is 'reasoning' or 'content'."""
        provider = self._acquire(pin)
        try:
            self._assert_ready(provider)
            sampling = self._merge_parameters(parameters)
            request_adapters = [dict(adapter) for adapter in (adapters or [])]
            scales = [float(adapter.get("scale", 1.0)) for adapter in request_adapters]
            deltas = getattr(provider, "chat_deltas", None)
            if callable(deltas):
                yield from deltas(messages, request_adapters, scales, sampling)
                return
            for token in provider.chat(messages, request_adapters, scales, sampling):
                yield ("content", str(token))
        finally:
            self._release()
