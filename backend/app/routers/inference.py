from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from pathlib import Path

from app import file_tools
from app.inference import InferenceManager
from app.routers.profiles import InferenceParameters, LoraAdapter


class LoadModelRequest(BaseModel):
    model_path: str = Field(min_length=1)
    parameters: InferenceParameters = Field(default_factory=InferenceParameters)
    loras: list[LoraAdapter] = Field(default_factory=list)


class ChatStreamRequest(BaseModel):
    message: str = Field(min_length=1)
    system_prompt: str = ""
    history: list[dict[str, str]] = Field(default_factory=list)
    parameters: InferenceParameters | None = None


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
        try:
            file_tools.ensure_within_roots(Path(payload.model_path), store.list_scan_roots())
            for adapter in payload.loras:
                if adapter.enabled:
                    file_tools.ensure_within_roots(Path(adapter.path), store.list_scan_roots())
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        try:
            return manager(request).load(
                payload.model_path,
                payload.parameters.model_dump(),
                [adapter.model_dump() for adapter in payload.loras],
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

        def events():
            import json

            try:
                for token in active.stream(messages, sampling):
                    yield "data: " + json.dumps({"token": token}) + "\n\n"
                yield "data: " + json.dumps({"done": True}) + "\n\n"
            except RuntimeError as error:
                yield "event: error\ndata: " + json.dumps({"detail": str(error)}) + "\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return router
