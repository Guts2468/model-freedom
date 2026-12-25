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


class InferenceManager:
    def __init__(self, log_dir: Path | None = None) -> None:
        self.log_dir = log_dir
        self.provider: Any = None
        self.backend = ServingBackend.llama_server
        self.model_path: str | None = None
        self.parameters: dict[str, Any] = {}
        self.adapters: list[dict[str, Any]] = []
        # Serializes load/unload so two clicks (or two browser tabs) cannot
        # race each other on the same port and kill each other's server.
        self._lock = threading.RLock()
        self._load_signature: str | None = None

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
        loaded = self.provider is not None and bool(self.provider.health().get("ok"))
        health = self.provider.health() if self.provider is not None else {}
        return {
            "backend_available": self._backend_available() if self.provider is None else True,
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

    def unload(self) -> dict[str, Any]:
        with self._lock:
            provider = self.provider
            self.provider = None
            self.model_path = None
            self.parameters = {}
            self.adapters = []
            self.backend = ServingBackend.llama_server
            self._load_signature = None
            if provider is not None:
                provider.stop()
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
                "adapters": [[slot.get("path"), slot.get("scale"), slot.get("slot")] for slot in slots],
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
            self.unload()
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
    ) -> dict[str, Any]:
        if self.provider is None or not self.status()["loaded"]:
            raise RuntimeError("No model is loaded")
        if not hasattr(self.provider, "complete"):
            raise RuntimeError("Loaded backend does not support tool calling")
        sampling = self._merge_parameters(parameters)
        request_adapters = [dict(adapter) for adapter in (adapters or [])]
        scales = [float(adapter.get("scale", 1.0)) for adapter in request_adapters]
        return self.provider.complete(
            messages,
            request_adapters,
            scales,
            sampling,
            tools=tools,
            tool_choice=tool_choice,
        )

    def stream(
        self,
        messages: list[dict[str, str]],
        parameters: dict[str, Any] | None = None,
        adapters: list[dict[str, Any]] | None = None,
    ) -> Iterator[str]:
        if self.provider is None or not self.status()["loaded"]:
            raise RuntimeError("No model is loaded")
        sampling = self._merge_parameters(parameters)
        request_adapters = [dict(adapter) for adapter in (adapters or [])]
        scales = [float(adapter.get("scale", 1.0)) for adapter in request_adapters]
        yield from self.provider.chat(messages, request_adapters, scales, sampling)
