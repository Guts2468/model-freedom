import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app import file_tools
from app.discovery import model_load_roots
from app.inference import InferenceManager
from app.providers.base import ServingBackend
from app.routers.profiles import InferenceParameters, LoraAdapter


class LoadModelRequest(BaseModel):
    model_path: str = Field(min_length=1)
    parameters: InferenceParameters = Field(default_factory=InferenceParameters)
    loras: list[LoraAdapter] = Field(default_factory=list)
    backend: str | None = None
    port: int | None = Field(default=None, ge=1, le=65535)
    launch_flags: list[str] = Field(default_factory=list)


class ChatAdapterSelection(BaseModel):
    id: int | str
    scale: float = 1.0
    slot: int | None = None


class ChatStreamRequest(BaseModel):
    message: str = Field(min_length=1)
    system_prompt: str = ""
    history: list[dict[str, str]] = Field(default_factory=list)
    parameters: InferenceParameters | None = None
    adapters: list[ChatAdapterSelection] = Field(default_factory=list)


def create_inference_router() -> APIRouter:
    router = APIRouter(prefix="/api", tags=["inference"])

    def manager(request: Request) -> InferenceManager:
        return request.app.state.inference

    @router.get("/inference/status")
    def status(request: Request) -> dict[str, Any]:
        return manager(request).status()

    @router.post("/inference/load")
    def load(request: Request, payload: LoadModelRequest) -> dict[str, Any]:
        store = request.app.state.store
        backend = payload.backend or ServingBackend.llama_cpp_inprocess.value
        try:
            selected = ServingBackend(backend)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=f"Unsupported backend: {backend}") from error
        if selected == ServingBackend.vllm_http and not bool(store.get_setting("vllm_opt_in", False)):
            raise HTTPException(
                status_code=403,
                detail="vLLM is opt-in only. Enable vllm_opt_in in settings; quantized weights are required on 16 GB VRAM.",
            )
        load_roots = model_load_roots(
            store.list_scan_roots(),
            list(store.get_setting("auto_model_dirs", []) or []),
        )
        try:
            if selected != ServingBackend.vllm_http:
                file_tools.ensure_within_roots(Path(payload.model_path), load_roots)
            for adapter in payload.loras:
                if adapter.enabled:
                    file_tools.ensure_within_roots(Path(adapter.path), store.list_scan_roots())
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        try:
            dumped = []
            for adapter in payload.loras:
                item = adapter.model_dump()
                if item.get("scale") is None:
                    item["scale"] = item.get("alpha", 1.0)
                dumped.append(item)
            return manager(request).load(
                payload.model_path,
                payload.parameters.model_dump(),
                dumped,
                backend=selected.value,
                port=payload.port,
                launch_flags=payload.launch_flags,
            )
        except FileNotFoundError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @router.post("/inference/unload")
    def unload(request: Request) -> dict[str, Any]:
        return manager(request).unload()

    @router.post("/chat/stream")
    def chat_stream(request: Request, payload: ChatStreamRequest) -> StreamingResponse:
        active = manager(request)
        if not active.status()["loaded"]:
            raise HTTPException(status_code=409, detail="No model is loaded")

        messages: list[dict[str, str]] = []
        if payload.system_prompt:
            messages.append({"role": "system", "content": payload.system_prompt})
        messages.extend(payload.history)
        messages.append({"role": "user", "content": payload.message})

        sampling = payload.parameters.model_dump() if payload.parameters else {}
        adapters = [adapter.model_dump(exclude_none=True) for adapter in payload.adapters]

        def events():
            try:
                for token in active.stream(messages, sampling, adapters=adapters):
                    yield "data: " + json.dumps({"token": token}) + "\n\n"
                yield "data: " + json.dumps({"done": True}) + "\n\n"
            except RuntimeError as error:
                yield "event: error\ndata: " + json.dumps({"detail": str(error)}) + "\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return router
