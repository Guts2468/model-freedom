"""Provider lifecycle and request-scoped provider leases.

Chat streams, evaluations and manual compaction reserve their provider for
one request. A separate HTTP request may use a different provider.
"""

from __future__ import annotations

import errno
import secrets
import json
import os
import platform
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Generator, Iterator

from app import resources
from app.resources import (
    normalize_ownership_token,
    owned_pid_filename,
    ownership_token_from_env,
)
from app.evals.refusal_harness import model_hash as cheap_model_hash
from app.model_integrity import file_signature
from app.providers.base import ServingBackend
from app.providers.llama_cpp_inprocess import DEFAULT_PARAMETERS, LlamaCppInprocessProvider
from app.providers.llama_server import LlamaServerProvider, resolve_lora_path
from app.providers.vllm_http import VllmHttpProvider

try:
    import llama_cpp  # type: ignore
except Exception:
    llama_cpp = None  # type: ignore


# Request-scoped keys that are not part of the sampler defaults but must still
# reach the provider (e.g. a bench run that asks for 16 tokens).
PASSTHROUGH_PARAMETERS: tuple[str, ...] = ("max_tokens",)


def _validate_lora_adapter_path(raw: str) -> None:
    path = Path(str(raw)).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"LoRA adapter not found: {path}")
    if not path.is_file():
        raise RuntimeError(f"LoRA adapter path must be a regular file: {path}")



DEFAULT_SHUTDOWN_DRAIN_S = 2.0
_PIDFD_UNSUPPORTED_ERRNOS = frozenset({errno.ENOSYS, errno.EINVAL, errno.EPERM})


def owned_inference_pid_path(
    log_dir: Path | None, ownership_token: str | None = None
) -> Path | None:
    if log_dir is None:
        return None
    return Path(log_dir) / owned_pid_filename(ownership_token)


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


def _open_owned_pid_handle(pid: int, record: dict[str, Any]) -> tuple[int | None, bool]:
    """Pin the recorded process identity before signaling.

    Returns (pidfd, verified). Where pidfd is supported, holding the descriptor
    prevents PID reuse while identity is checked and signals go through
    signal.pidfd_send_signal(fd, ...), which is bound to that exact process.
    Without pidfd, returns (None, True) only after an identity check and the
    caller rechecks immediately before each os.kill.
    """
    pidfd_open = getattr(os, "pidfd_open", None)
    pidfd_send = getattr(signal, "pidfd_send_signal", None)
    if callable(pidfd_open) and callable(pidfd_send):
        try:
            fd = pidfd_open(pid, 0)
        except ProcessLookupError:
            return None, False
        except OSError as error:
            if error.errno not in _PIDFD_UNSUPPORTED_ERRNOS and error.errno not in {errno.EMFILE, errno.ENFILE}:
                raise
        else:
            # The descriptor pins this process instance, so /proc/<pid>/stat
            # cannot refer to a recycled PID while it is open.
            recorded_start = record.get("starttime")
            current = read_process_identity(pid)
            if (
                recorded_start is None
                or current is None
                or str(recorded_start) != str(current.get("starttime"))
                or not _pid_alive(pid)
            ):
                os.close(fd)
                # Opening pidfd can consume the last descriptor and hide /proc.
                if _identity_matches(record) and _pid_alive(pid):
                    return None, True
                return None, False
            return fd, True
    return (None, True) if _identity_matches(record) and _pid_alive(pid) else (None, False)


def _handle_alive(pid: int, fd: int | None) -> bool:
    if fd is not None:
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        # A readable pidfd means the process exited (including zombie).
        return not poller.poll(0)
    return _pid_alive(pid)


def _signal_owned_pid(pid: int, fd: int | None, record: dict[str, Any], sig: int) -> None:
    if fd is not None:
        signal.pidfd_send_signal(fd, sig)
        return
    if not _identity_matches(record):
        raise ProcessLookupError("Cannot verify inference process identity")
    os.kill(pid, sig)


def _is_orphan(pid: int) -> bool:
    """Legacy records lack a launch token. Only trust reparenting to init."""
    try:
        if Path("/proc/self/stat").is_file():
            line = Path(f"/proc/{pid}/stat").read_bytes()
            return line.rsplit(b")", 1)[1].split()[1] == b"1"
        if os.name == "posix":
            return subprocess.check_output(
                ["ps", "-p", str(pid), "-o", "ppid="], timeout=1,
                stderr=subprocess.DEVNULL,
            ).strip() == b"1"
    except (OSError, IndexError, subprocess.SubprocessError):
        pass
    return False


def reap_owned_inference_children(
    pid_file: Path | None, timeout_s: float = 1.0, *, legacy_orphan_only: bool = False
) -> None:
    """Stop a previously recorded owned inference child. Never scans other PIDs."""
    if pid_file is None:
        return
    path = Path(pid_file)
    if not path.is_file():
        return
    record = _load_pid_record(path)
    if record is None:
        # A transient read failure must not destroy the only ownership record.
        return

    def forget_record() -> None:
        if not legacy_orphan_only:
            path.unlink(missing_ok=True)
            return
        # Legacy writers do not share a lock. Claim the entry atomically and
        # only unlink the private name, never a subsequent publication.
        claimed = path.with_name(f".{path.name}.{secrets.token_hex(16)}")
        try:
            os.replace(path, claimed)
        except OSError:
            return
        if _load_pid_record(claimed) != record:
            try:
                # Restore a replacement without overwriting a newer writer.
                os.link(claimed, path, follow_symlinks=False)
            except FileExistsError:
                pass
            except OSError:
                # Keep the claimed file for recovery on link failure.
                return
        claimed.unlink(missing_ok=True)

    try:
        pid = int(record["pid"])
    except (KeyError, TypeError, ValueError):
        forget_record()
        return
    if pid <= 0 or pid == os.getpid():
        forget_record()
        return
    if legacy_orphan_only and not _is_orphan(pid):
        return
    try:
        fd, verified = _open_owned_pid_handle(pid, record)
    except OSError:
        return
    if not verified:
        current = read_process_identity(pid)
        if not _pid_alive(pid) or (
            current is not None and str(current.get("starttime")) != str(record.get("starttime"))
        ):
            forget_record()
        return
    try:
        if _handle_alive(pid, fd):
            _signal_owned_pid(pid, fd, record, signal.SIGTERM)
            deadline = time.monotonic() + max(0.0, timeout_s)
            while time.monotonic() < deadline and _handle_alive(pid, fd):
                time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
            if _handle_alive(pid, fd):
                _signal_owned_pid(pid, fd, record, getattr(signal, "SIGKILL", signal.SIGTERM))
    except OSError:
        # Preserve the record for retry if identity or signaling was unavailable.
        return
    else:
        forget_record()
    finally:
        if fd is not None:
            os.close(fd)


class InferenceBusyError(RuntimeError):
    """Raised when a load or unload would disturb in-flight inference."""


class ProviderLease:
    """Pinned provider identity for the lifetime of one request.

    A lease holds a reservation (and therefore blocks replacement/unload) until
    the caller releases it. Calls made with this
    lease always target the captured provider, never a later replacement.
    """

    def __init__(self, manager: InferenceManager, provider: Any) -> None:
        self._manager = manager
        self.provider = provider
        self.active = True
        self._reserved = True

    @property
    def manager(self) -> InferenceManager:
        return self._manager

    def _invalidate(self) -> None:
        self.active = False

    def release(self) -> None:
        manager = self._manager
        with manager._lock:
            if not self._reserved:
                return
            self._reserved = False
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
        ownership_token: str | None = None,
    ) -> None:
        self.log_dir = log_dir
        self.shutdown_drain_s = shutdown_drain_s
        if ownership_token is not None:
            self._ownership_token = normalize_ownership_token(ownership_token)
        else:
            env_token = ownership_token_from_env()
            self._ownership_token = env_token or secrets.token_hex(16)
        self.provider: Any = None
        self._runtime: dict[str, Any] = {}
        self.backend = ServingBackend.llama_server
        self.model_path: str | None = None
        self.requested_model_path: str | None = None
        self.verified_sha256: str | None = None
        self.verified_size_bytes: int | None = None
        self.model_hash: str | None = None
        self.model_size_bytes: int | None = None
        self._loaded_file_signature: str | None = None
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

    @staticmethod
    def _vram_sample() -> dict[str, Any] | None:
        # Device telemetry is best effort and never gates a lifecycle transition.
        try:
            reading = resources.vram_status()
            free = reading.get("free_bytes")
            if reading.get("available") and type(free) is int and 0 <= free < 2**53:
                return {"free_bytes": free, "device": reading.get("name")}
        except Exception:
            pass
        return None

    def status(self) -> dict[str, Any]:
        # The same reentrant lock protects load, unload and pin snapshots.
        with self._lock:
            return self._status_locked()

    def _status_locked(self) -> dict[str, Any]:
        provider = self.provider
        health = provider.health() if provider is not None else {}
        loaded = provider is not None and bool(health.get("ok"))
        runtime = dict(self._runtime)
        if isinstance(provider, LlamaServerProvider):
            runtime["codes"] = provider.diagnostic_codes()
        model_file_changed = False
        if (
            provider is not None
            and self.backend != ServingBackend.vllm_http
            and self._loaded_file_signature is not None
        ):
            current = self._file_signature(self.model_path)
            model_file_changed = current != self._loaded_file_signature
        return {
            "backend_available": self._backend_available() if provider is None else True,
            "backends": self._backend_availability(),
            "reason": health.get("reason") or self._backend_reason(),
            "loaded": loaded,
            "runtime_diagnostics": runtime or None,
            "model_path": self.model_path,
            "requested_model_path": self.requested_model_path,
            "verified_sha256": self.verified_sha256,
            "verified_size_bytes": self.verified_size_bytes,
            "model_hash": self.model_hash,
            "model_size_bytes": self.model_size_bytes,
            "model_file_changed": model_file_changed,
            "parameters": self.parameters,
            "adapters": self.adapters,
            "backend": self.backend.value,
            "port": health.get("port"),
            "platform": platform.system(),
            "python": sys.version.split()[0],
            "device": "auto",
        }

    @staticmethod
    def _file_signature(path: str | Path | None) -> str | None:
        if not path:
            return None
        try:
            return file_signature(Path(path).expanduser().stat())
        except OSError:
            return None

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
        """Atomically capture the provider and reserve it against stop/replace.

        A pin that was already active before shutdown may keep using its
        captured provider until the drain deadline; new pins and unpinned calls
        are rejected as soon as shutdown starts.
        """
        with self._lock:
            if pin is not None:
                if (
                    pin.manager is not self
                    or not pin.active
                    or pin not in self._pins
                ):
                    raise RuntimeError("Provider pin is no longer active")
                provider = pin.provider
            else:
                self._ensure_accepting_locked()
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
        return owned_inference_pid_path(self.log_dir, self._ownership_token)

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
        self.requested_model_path = None
        self.verified_sha256 = None
        self.verified_size_bytes = None
        self.model_hash = None
        self.model_size_bytes = None
        self._loaded_file_signature = None
        self.parameters = {}
        self.adapters = []
        self.backend = ServingBackend.llama_server
        self._load_signature = None
        if provider is not None:
            provider.stop()
            if isinstance(provider, LlamaServerProvider):
                self._runtime = {**self._runtime, "codes": provider.diagnostic_codes()}
        self._clear_owned_pid_locked()

    def unload(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_accepting_locked()
            self._ensure_idle_locked()
            sample = isinstance(self.provider, LlamaServerProvider)
            self._unload_locked()
            if sample:
                self._runtime = {**self._runtime, "phase": "unloaded", "after_unload": self._vram_sample()}
            return self._status_locked()

    def _invalidate_pins_locked(self) -> None:
        for lease in list(self._pins):
            lease._invalidate()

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
                    self._invalidate_pins_locked()
                    self._clear_owned_pid_locked()
                    return self.status()
                self._shutting_down = True
            self._idle.wait(timeout=max(0.0, drain_s))
            with self._lock:
                # The drain deadline expired: pins held past it can no longer
                # start further calls, even within the same eval request.
                self._invalidate_pins_locked()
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
        *,
        force_reload: bool = False,
        verified_snapshot: str | None = None,
        verified_sha256: str | None = None,
    ) -> dict[str, Any]:
        selected = ServingBackend(backend) if backend else ServingBackend.llama_cpp_inprocess
        path = Path(model_path).expanduser()
        if selected != ServingBackend.vllm_http and not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")

        if bool(verified_snapshot) != bool(verified_sha256):
            raise ValueError("Verified loads require both snapshot and digest")
        verified_size = Path(verified_snapshot).stat().st_size if verified_snapshot else None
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

        if selected == ServingBackend.llama_server:
            for slot in slots:
                if slot.get("path"):
                    # Validate before unloading the active provider so an
                    # unsupported adapter path cannot replace a working model.
                    _validate_lora_adapter_path(str(slot["path"]))
                    resolve_lora_path(str(slot["path"]))

        resolved_model = str(path.resolve()) if path.exists() else model_path
        resolved_port = port or (18081 if selected == ServingBackend.llama_server else 18082)
        signature = json.dumps(
            {
                "backend": selected.value,
                "model": resolved_model,
                "verified_sha256": verified_sha256,
                "parameters": merged,
                "adapters": [
                    [
                        slot.get("id"),
                        slot.get("adapter_id"),
                        slot.get("name"),
                        slot.get("path"),
                        slot.get("scale"),
                        slot.get("slot"),
                        slot.get("enabled", True),
                    ]
                    for slot in slots
                ],
                "port": resolved_port,
                "launch_flags": list(launch_flags or []),
            },
            sort_keys=True,
            default=str,
        )
        with self._lock:
            self._ensure_accepting_locked()
            reusable = (
                not force_reload and verified_snapshot is None
                and self.provider is not None
                and self._load_signature == signature
                and bool(self.provider.health().get("ok"))
            )
            if reusable and selected != ServingBackend.vllm_http:
                current_signature = self._file_signature(resolved_model)
                reusable = (
                    current_signature is not None
                    and current_signature == self._loaded_file_signature
                )
            if reusable:
                # Duplicate load of the exact same configuration: keep the
                # already-running server instead of restarting it.
                return self.status()
            self._ensure_idle_locked()
            pinned_file_signature = None
            pinned_hash = None
            pinned_size = verified_size
            if selected != ServingBackend.vllm_http:
                info = Path(resolved_model).stat()
                pinned_file_signature = file_signature(info)
                if verified_sha256:
                    pinned_hash = f"sha256-{verified_sha256}"
                else:
                    pinned_hash = cheap_model_hash(resolved_model)
                    pinned_size = info.st_size
                    if pinned_file_signature != self._file_signature(resolved_model):
                        raise RuntimeError("Model file changed while preparing to load")
            self._unload_locked()
            self._runtime = {}
            provider = self._make_provider(selected)
            if isinstance(provider, LlamaServerProvider):
                self._runtime = {"phase": "loading", "before_load": self._vram_sample()}
            profile = {
                "base_model": verified_snapshot or resolved_model,
                "parameters": merged,
                "adapter_slots": slots,
                "launch_flags": launch_flags or [],
                "port": resolved_port,
            }
            try:
                provider.start(profile)
                if (not verified_snapshot and pinned_file_signature is not None
                        and self._file_signature(resolved_model) != pinned_file_signature):
                    raise RuntimeError("Model file changed during startup. Retry the load.")
            except Exception:
                # Never leave an orphaned server behind after a failed start.
                try:
                    provider.stop()
                except Exception:
                    pass
                if isinstance(provider, LlamaServerProvider):
                    self._runtime = {**self._runtime, "phase": "failed", "codes": provider.diagnostic_codes()}
                raise
            if self._runtime:
                self._runtime = {**self._runtime, "phase": "started"}
            self.provider = provider
            self.backend = selected
            self.model_path = resolved_model
            self.requested_model_path = str(path)
            self.verified_sha256 = verified_sha256
            self.verified_size_bytes = verified_size
            self.model_hash = pinned_hash
            self.model_size_bytes = pinned_size
            self._loaded_file_signature = pinned_file_signature
            self.parameters = merged
            self.adapters = slots
            self._load_signature = signature
            self._record_owned_pid_locked()
            return self._status_locked()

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
    ) -> Generator[tuple[str, str], None, dict[str, Any] | None]:
        """Yield (kind, text) deltas where kind is 'reasoning' or 'content'."""
        provider = self._acquire(pin)
        try:
            self._assert_ready(provider)
            sampling = self._merge_parameters(parameters)
            request_adapters = [dict(adapter) for adapter in (adapters or [])]
            scales = [float(adapter.get("scale", 1.0)) for adapter in request_adapters]
            deltas = getattr(provider, "chat_deltas", None)
            if callable(deltas):
                return (yield from deltas(messages, request_adapters, scales, sampling))
            for token in provider.chat(messages, request_adapters, scales, sampling):
                yield ("content", str(token))
        finally:
            self._release()
