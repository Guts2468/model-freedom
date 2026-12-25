import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app import file_tools
from app.agent_runtime import AgentBudget, run_tool_loop
from app.context_compiler import compile_context
from app.discovery import model_load_roots
from app.hooks import combined_output, run_event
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
    chat_id: int | None = None
    skills: list[str] = Field(default_factory=list)
    use_tools: bool | None = None


def _next_item(iterator: Any) -> tuple[bool, Any]:
    """Capture StopIteration inside the worker thread, not inside a Future."""
    try:
        return True, next(iterator)
    except StopIteration as stop:
        return False, stop.value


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
                if Path(payload.model_path).suffix.lower() != ".gguf":
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            "llama-server only loads GGUF files (got "
                            f"{Path(payload.model_path).suffix or 'no extension'}). "
                            "Convert the Hugging Face safetensors model to GGUF first."
                        ),
                    )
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
        provider_status = active.status()
        if not provider_status["loaded"]:
            raise HTTPException(status_code=409, detail="No model is loaded")

        store = request.app.state.store
        skills_dir = Path(request.app.state.skills_dir)
        configured_hooks = store.get_setting("hooks", [])
        configured_hooks = configured_hooks if isinstance(configured_hooks, list) else []
        tools_enabled = (
            payload.use_tools
            if payload.use_tools is not None
            else bool(store.get_setting("file_tools_enabled", False))
        )
        roots = store.list_scan_roots()
        tools_enabled = bool(tools_enabled and roots and active.supports_tools())
        loaded_parameters = provider_status.get("parameters") or {}
        loaded_n_ctx = loaded_parameters.get("n_ctx") if isinstance(loaded_parameters, dict) else None
        try:
            compiled = compile_context(
                store,
                provider_status,
                loaded_n_ctx,
                payload,
                skills_dir,
                configured_hooks,
                payload.message,
                payload.history,
                payload.chat_id,
                inference=active,
                allow_compaction=True,
                tools_enabled=tools_enabled,
            )
        except KeyError as error:
            raise HTTPException(status_code=404, detail="Chat not found") from error
        messages: list[dict[str, Any]] = compiled["messages"]

        sampling = payload.parameters.model_dump() if payload.parameters else {}
        adapters = [adapter.model_dump(exclude_none=True) for adapter in payload.adapters]

        budget = AgentBudget()
        budget_data = asdict(budget)
        if tools_enabled:
            budget_data["tools_enabled"] = True
        run_id = store.create_run(payload.chat_id, budget_data)
        cancel_state = {"disconnected": False}

        def is_cancelled() -> bool:
            return cancel_state["disconnected"] or bool(
                request.app.state.run_cancellations.get(run_id, False)
            )

        def complete(
            complete_messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            tool_choice: str = "auto",
        ) -> dict[str, Any]:
            return active.complete(
                complete_messages,
                sampling,
                adapters=adapters,
                tools=tools,
                tool_choice=tool_choice,
            )

        def sse(event: dict[str, Any]) -> str:
            return "data: " + json.dumps(event) + "\n\n"

        def error_sse(error: str) -> str:
            return "event: error\ndata: " + json.dumps({"detail": error}) + "\n\n"

        async def events() -> AsyncIterator[str]:
            status = "running"
            final_text = ""
            error: str | None = None
            timings: dict[str, Any] | None = None
            finalized = False

            def finalize(final_status: str, final_error: str | None) -> None:
                nonlocal finalized
                if finalized:
                    return
                finalized = True
                store.finish_run(run_id, final_status, final_text, final_error)
                run_status_payload: dict[str, Any] = {"run_status": final_status}
                if timings:
                    run_status_payload["timings"] = timings
                store.add_run_event(run_id, "run_status", run_status_payload)
                request.app.state.run_cancellations.pop(run_id, None)

            try:
                yield sse({"run_id": run_id})
                try:
                    if tools_enabled:
                        iterator = run_tool_loop(
                            messages=messages,
                            complete=complete,
                            roots=roots,
                            hooks=configured_hooks,
                            chat_id=payload.chat_id,
                            budget=budget,
                            is_cancelled=is_cancelled,
                        )
                        while True:
                            if await request.is_disconnected():
                                cancel_state["disconnected"] = True
                            has_event, value = await asyncio.to_thread(_next_item, iterator)
                            if not has_event:
                                if not isinstance(value, dict):
                                    raise RuntimeError("Agent runtime returned no result")
                                status = value["status"]
                                final_text = value["final_text"]
                                error = value.get("error")
                                timings = value.get("timings")
                                break
                            event = value
                            if "activity" in event:
                                store.add_run_event(run_id, "activity", event)
                            elif "tool_call" in event:
                                store.add_run_event(run_id, "tool_call", event["tool_call"])
                            elif "tool_result" in event:
                                store.add_run_event(run_id, "tool_result", event["tool_result"])
                            yield sse(event)
                        if status == "failed" and error:
                            yield error_sse(error)
                    else:
                        iterator = active.stream(messages, sampling, adapters=adapters)
                        while True:
                            disconnected = await request.is_disconnected()
                            if disconnected:
                                cancel_state["disconnected"] = True
                            if disconnected or is_cancelled():
                                status = "cancelled"
                                error = "Client disconnected" if disconnected else "Cancelled by user"
                                yield sse({"activity": "Cancelled"})
                                break
                            has_token, token = await asyncio.to_thread(_next_item, iterator)
                            if not has_token:
                                status = "completed"
                                break
                            final_text += str(token)
                            yield sse({"token": str(token)})
                        if status == "cancelled":
                            close = getattr(iterator, "close", None)
                            if callable(close):
                                close()

                    if status not in {"cancelled", "failed"}:
                        post_results = run_event(
                            configured_hooks,
                            "post_response",
                            {"chat_id": payload.chat_id, "message": payload.message},
                        )
                        post_note = combined_output(post_results)
                        if post_note:
                            note = "\n\n" + post_note
                            final_text += note
                            yield sse({"token": note})
                except Exception as exc:
                    status = "failed"
                    error = str(exc)
                    yield error_sse(error)

                finalize(status, error)
                run_status: dict[str, Any] = {
                    "run_status": status,
                    "prompt_tokens": compiled["total_tokens"],
                    "context_budget": compiled["budget_tokens"],
                    "compacted": compiled["compacted"],
                    "retrieved": compiled["retrieved"],
                }
                if timings:
                    run_status["timings"] = timings
                yield sse(run_status)
                yield sse({"done": True})
            finally:
                # If the client closes the stream early, the generator receives
                # GeneratorExit here; still record a terminal run status.
                if not finalized:
                    cancel_state["disconnected"] = True
                    abandoned_status = "cancelled" if status == "running" else status
                    abandoned_error = error or (
                        "Stream closed before completion" if status == "running" else None
                    )
                    finalize(abandoned_status, abandoned_error)

        return StreamingResponse(events(), media_type="text/event-stream")

    return router
