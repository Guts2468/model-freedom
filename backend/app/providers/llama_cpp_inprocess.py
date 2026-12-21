from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

from app import inference as inference_module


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


class LlamaCppInprocessProvider:
    """Legacy single-process llama-cpp-python backend."""

    def __init__(self) -> None:
        self.model: Any = None
        self.model_path: str | None = None
        self.parameters: dict[str, Any] = {}
        self.adapters: list[dict[str, Any]] = []
        self._loaded_adapters: dict[int, Any] = {}

    def start(self, profile: dict[str, Any]) -> None:
        llama_cpp = inference_module.llama_cpp
        if llama_cpp is None:
            raise RuntimeError("llama-cpp-python is not installed in this runtime")
        model_path = Path(str(profile["base_model"])).expanduser()
        if not model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        parameters = dict(DEFAULT_PARAMETERS)
        parameters.update(
            {key: value for key, value in (profile.get("parameters") or {}).items() if key in DEFAULT_PARAMETERS}
        )
        slots: list[dict[str, Any]] = []
        for index, slot in enumerate(profile.get("adapter_slots") or []):
            item = dict(slot)
            item["slot"] = index
            slots.append(item)
        enabled = [slot for slot in slots if slot.get("enabled", True) and slot.get("path")]
        kwargs: dict[str, Any] = {
            "model_path": str(model_path.resolve()),
            "n_ctx": int(parameters["n_ctx"]),
            "n_gpu_layers": int(parameters["n_gpu_layers"]),
            "n_batch": int(parameters["n_batch"]),
            "n_threads": int(parameters["threads"]),
            "rope_freq_base": float(parameters["rope_freq_base"]),
            "verbose": False,
        }
        supports_runtime_adapters = hasattr(llama_cpp.Llama, "create_lora_adapter")
        if not supports_runtime_adapters and enabled:
            kwargs["lora_path"] = str(Path(enabled[0]["path"]).expanduser().resolve())
            kwargs["lora_scale"] = float(enabled[0].get("scale", enabled[0].get("alpha", 1.0)))

        self.stop()
        self.model = llama_cpp.Llama(**kwargs)
        self.model_path = str(model_path.resolve())
        self.parameters = parameters
        self.adapters = slots
        self._loaded_adapters = {}

        if supports_runtime_adapters:
            for adapter in enabled:
                adapter_path = Path(adapter["path"]).expanduser()
                if not adapter_path.is_file():
                    raise FileNotFoundError(f"LoRA adapter not found: {adapter_path}")
                created = self.model.create_lora_adapter(str(adapter_path.resolve()))
                scale = float(adapter.get("scale", adapter.get("alpha", 1.0)))
                if hasattr(self.model, "set_lora_adapter"):
                    self.model.set_lora_adapter(created, scale)
                self._loaded_adapters[int(adapter["slot"])] = created
        else:
            for adapter in enabled:
                adapter_path = Path(adapter["path"]).expanduser()
                if not adapter_path.is_file():
                    raise FileNotFoundError(f"LoRA adapter not found: {adapter_path}")

    def stop(self) -> None:
        self.model = None
        self.model_path = None
        self.parameters = {}
        self.adapters = []
        self._loaded_adapters = {}

    def list_adapters(self) -> list[dict[str, Any]]:
        return list(self.adapters)

    def load_adapter(self, adapter: dict[str, Any]) -> dict[str, Any]:
        if self.model is None:
            raise RuntimeError("No model is loaded")
        if not hasattr(self.model, "create_lora_adapter"):
            raise RuntimeError("Runtime LoRA adapters are not supported by this llama-cpp-python build")
        adapter_path = Path(adapter["path"]).expanduser()
        if not adapter_path.is_file():
            raise FileNotFoundError(f"LoRA adapter not found: {adapter_path}")
        created = self.model.create_lora_adapter(str(adapter_path.resolve()))
        scale = float(adapter.get("scale", adapter.get("alpha", 1.0)))
        if hasattr(self.model, "set_lora_adapter"):
            self.model.set_lora_adapter(created, scale)
        slot = int(adapter.get("slot", len(self.adapters)))
        record = dict(adapter)
        record["slot"] = slot
        self._loaded_adapters[slot] = created
        self.adapters.append(record)
        return record

    def unload_adapter(self, adapter_id: int | str) -> None:
        raise RuntimeError("In-process mode applies adapters at load time; reload to change adapters")

    def chat(
        self,
        messages: list[dict[str, str]],
        adapters: list[dict[str, Any]],
        scales: list[float],
        params: dict[str, Any],
    ) -> Iterator[str]:
        if self.model is None:
            raise RuntimeError("No model is loaded")
        if adapters:
            self._apply_request_adapters(adapters, scales)
        sampling = dict(DEFAULT_PARAMETERS)
        sampling.update(
            {
                key: value
                for key, value in (params or {}).items()
                if key in DEFAULT_PARAMETERS or key == "max_tokens"
            }
        )
        request: dict[str, Any] = {
            "messages": messages,
            "stream": True,
            "temperature": float(sampling["temperature"]),
            "top_p": float(sampling["top_p"]),
            "top_k": int(sampling["top_k"]),
            "repeat_penalty": float(sampling["repeat_penalty"]),
            "frequency_penalty": float(sampling["frequency_penalty"]),
            "presence_penalty": float(sampling["presence_penalty"]),
            "mirostat": int(sampling["mirostat"]),
            "mirostat_tau": float(sampling["mirostat_tau"]),
            "mirostat_eta": float(sampling["mirostat_eta"]),
        }
        if sampling.get("max_tokens"):
            request["max_tokens"] = int(sampling["max_tokens"])
        completion = self.model.create_chat_completion(**request)
        for chunk in completion:
            choices = chunk.get("choices", []) if isinstance(chunk, dict) else []
            if not choices:
                continue
            delta = choices[0].get("delta", {})
            content = delta.get("content")
            if content:
                yield str(content)

    def health(self) -> dict[str, Any]:
        llama_cpp = inference_module.llama_cpp
        return {
            "ok": self.model is not None,
            "backend": "llama_cpp_inprocess",
            "backend_available": llama_cpp is not None,
            "reason": "Backend available" if llama_cpp is not None else "llama-cpp-python is not installed in this runtime",
            "model_path": self.model_path,
        }

    def _apply_request_adapters(self, adapters: list[dict[str, Any]], scales: list[float]) -> None:
        if not hasattr(self.model, "set_lora_adapter"):
            raise RuntimeError("This llama-cpp-python build cannot switch adapters per request")
        for index, adapter in enumerate(adapters):
            scale = scales[index] if index < len(scales) else float(adapter.get("scale", 1.0))
            slot = self._resolve_slot(adapter)
            handle = self._loaded_adapters.get(slot)
            if handle is None:
                label = adapter.get("name") or adapter.get("id") or adapter.get("path")
                raise RuntimeError(f"Adapter {label!r} is not loaded in this process; reload to add it")
            self.model.set_lora_adapter(handle, float(scale))

    def _resolve_slot(self, adapter: dict[str, Any]) -> int | None:
        if adapter.get("slot") is not None:
            return int(adapter["slot"])
        for item in self.adapters:
            for key in ("id", "name", "path"):
                value = adapter.get(key)
                if value is None or item.get(key) is None:
                    continue
                if str(item.get(key)) == str(value):
                    return int(item.get("slot", 0))
        return None
