from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Any, Iterator

try:
    import llama_cpp  # type: ignore
except Exception:
    llama_cpp = None  # type: ignore


DEFAULT_PARAMETERS: dict[str, Any] = {
    "n_ctx": 4096,
    "temperature": 0.8,
    "top_p": 0.95,
    "top_k": 40,
    "repeat_penalty": 1.1,
    "frequency_penalty": 0.0,
    "presence_penalty": 0.0,
    "mirostat": 0,
    "mirostat_tau": 5.0,
    "mirostat_eta": 0.1,
    "rope_scaling": 1.0,
    "rope_freq_base": 10000.0,
    "n_gpu_layers": -1,
    "n_batch": 256,
    "threads": 4,
}


class InferenceManager:
    def __init__(self) -> None:
        self.model: Any = None
        self.model_path: str | None = None
        self.parameters: dict[str, Any] = {}
        self.adapters: list[dict[str, Any]] = []

    def _backend_reason(self) -> str:
        if llama_cpp is None:
            return "llama-cpp-python is not installed in this runtime"
        return "Backend available"

    def status(self) -> dict[str, Any]:
        return {
            "backend_available": llama_cpp is not None,
            "reason": self._backend_reason(),
            "loaded": self.model is not None,
            "model_path": self.model_path,
            "parameters": self.parameters,
            "adapters": self.adapters,
            "platform": platform.system(),
            "python": sys.version.split()[0],
            "device": "auto",
        }

    def unload(self) -> dict[str, Any]:
        self.model = None
        self.model_path = None
        self.parameters = {}
        self.adapters = []
        return self.status()

    @staticmethod
    def _merge_parameters(parameters: dict[str, Any] | None) -> dict[str, Any]:
        merged = dict(DEFAULT_PARAMETERS)
        if parameters:
            merged.update({key: value for key, value in parameters.items() if key in DEFAULT_PARAMETERS})
        return merged

    def _llama_kwargs(self, path: str, parameters: dict[str, Any]) -> dict[str, Any]:
        return {
            "model_path": path,
            "n_ctx": int(parameters["n_ctx"]),
            "n_gpu_layers": int(parameters["n_gpu_layers"]),
            "n_batch": int(parameters["n_batch"]),
            "n_threads": int(parameters["threads"]),
            "rope_freq_base": float(parameters["rope_freq_base"]),
            "verbose": False,
        }

    def load(
        self,
        model_path: str,
        parameters: dict[str, Any] | None = None,
        loras: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if llama_cpp is None:
            raise RuntimeError(self._backend_reason())
        path = Path(model_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")

        merged = self._merge_parameters(parameters)
        adapter_configs = [dict(adapter) for adapter in (loras or [])]
        enabled = [adapter for adapter in adapter_configs if adapter.get("enabled", True)]
        kwargs = self._llama_kwargs(str(path.resolve()), merged)
        supports_runtime_adapters = hasattr(llama_cpp.Llama, "create_lora_adapter")
        if not supports_runtime_adapters and enabled:
            kwargs["lora_path"] = str(Path(enabled[0]["path"]).expanduser().resolve())
            kwargs["lora_scale"] = float(enabled[0].get("alpha", 1.0))

        self.unload()
        self.model = llama_cpp.Llama(**kwargs)
        self.model_path = str(path.resolve())
        self.parameters = merged
        self.adapters = adapter_configs

        if supports_runtime_adapters:
            for adapter in enabled:
                adapter_path = Path(adapter["path"]).expanduser()
                if not adapter_path.is_file():
                    raise FileNotFoundError(f"LoRA adapter not found: {adapter_path}")
                created = self.model.create_lora_adapter(str(adapter_path.resolve()))
                if hasattr(self.model, "set_lora_adapter"):
                    self.model.set_lora_adapter(created, float(adapter.get("alpha", 1.0)))
        else:
            for adapter in enabled:
                adapter_path = Path(adapter["path"]).expanduser()
                if not adapter_path.is_file():
                    raise FileNotFoundError(f"LoRA adapter not found: {adapter_path}")

        return self.status()

    def stream(
        self,
        messages: list[dict[str, str]],
        parameters: dict[str, Any] | None = None,
    ) -> Iterator[str]:
        if self.model is None:
            raise RuntimeError("No model is loaded")
        sampling = self._merge_parameters(parameters)
        completion = self.model.create_chat_completion(
            messages=messages,
            stream=True,
            temperature=float(sampling["temperature"]),
            top_p=float(sampling["top_p"]),
            top_k=int(sampling["top_k"]),
            repeat_penalty=float(sampling["repeat_penalty"]),
            frequency_penalty=float(sampling["frequency_penalty"]),
            presence_penalty=float(sampling["presence_penalty"]),
            mirostat=int(sampling["mirostat"]),
            mirostat_tau=float(sampling["mirostat_tau"]),
            mirostat_eta=float(sampling["mirostat_eta"]),
        )
        for chunk in completion:
            choices = chunk.get("choices", []) if isinstance(chunk, dict) else []
            if not choices:
                continue
            delta = choices[0].get("delta", {})
            content = delta.get("content")
            if content:
                yield str(content)
