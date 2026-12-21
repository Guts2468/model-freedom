from __future__ import annotations

from enum import Enum
from typing import Any, Iterator, Protocol


class ServingBackend(str, Enum):
    llama_server = "llama_server"
    vllm_http = "vllm_http"
    llama_cpp_inprocess = "llama_cpp_inprocess"


class AdapterFormat(str, Enum):
    gguf = "gguf"
    peft_safetensors = "peft_safetensors"


class AdapterRole(str, Enum):
    writer = "writer"
    reviewer = "reviewer"
    critic = "critic"
    general = "general"


class ServingProvider(Protocol):
    def start(self, profile: dict[str, Any]) -> None: ...

    def stop(self) -> None: ...

    def list_adapters(self) -> list[dict[str, Any]]: ...

    def load_adapter(self, adapter: dict[str, Any]) -> dict[str, Any]: ...

    def unload_adapter(self, adapter_id: int | str) -> None: ...

    def chat(
        self,
        messages: list[dict[str, str]],
        adapters: list[dict[str, Any]],
        scales: list[float],
        params: dict[str, Any],
    ) -> Iterator[str]: ...

    def health(self) -> dict[str, Any]: ...
