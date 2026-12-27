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
import platform
import shutil
import sys
import threading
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
            manager._active_calls = max(0, manager._active_calls - 1)

    def __enter__(self) -> ProviderLease:
        return self

    def __exit__(self, *args: Any) -> None:
        self.release()


class InferenceManager:
    def __init__(self, log_dir: Path | None = None) -> None:
        self.log_dir = log_dir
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

    def _acquire(self, pin: ProviderLease | None = None) -> Any:
        """Atomically capture the provider and reserve it against stop/replace."""
        with self._lock:
            if pin is not None:
                if pin.manager is not self or not pin.active:
                    raise RuntimeError("Provider pin is no longer active")
                provider = pin.provider
            else:
                provider = self.provider
                if provider is None:
                    raise RuntimeError("No model is loaded")
            self._active_calls += 1
        return provider

    def pin(self) -> tuple[ProviderLease, dict[str, Any]]:
        """Pin the current provider and return (lease, status) atomically.

        The lease is acquired before chat validation so a concurrent load or
        unload cannot swap the provider between validation and first token, or
        between tool-loop calls. Release the lease in a finally block.
        """
        with self._lock:
            provider = self.provider
            if provider is None:
                raise RuntimeError("No model is loaded")
            status = self.status()
            lease = ProviderLease(self, provider)
            self._pins.add(lease)
            self._active_calls += 1
            return lease, status

    def _release(self) -> None:
        with self._lock:
            self._active_calls = max(0, self._active_calls - 1)

    @staticmethod
    def _assert_ready(provider: Any) -> None:
        if not provider.health().get("ok"):
            raise RuntimeError("No model is loaded")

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

    def unload(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_idle_locked()
            self._unload_locked()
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
