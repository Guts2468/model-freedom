import asyncio
import json
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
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
from app.inference import InferenceBusyError, InferenceManager
from app.providers.base import ServingBackend
from app.routers.core import is_split_gguf_name
from app.routers.profiles import InferenceParameters, LoraAdapter
from app.store import Store


class LoadModelRequest(BaseModel):
    model_path: str = Field(min_length=1)
    parameters: InferenceParameters = Field(default_factory=InferenceParameters)
    loras: list[LoraAdapter] = Field(default_factory=list)
    backend: str | None = None
    port: int | None = Field(default=None, ge=1, le=65535)
    launch_flags: list[str] = Field(default_factory=list)


class VerifiedLoadRequest(BaseModel):
    job_id: str = Field(min_length=1)
    parameters: InferenceParameters = Field(default_factory=InferenceParameters)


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
    rerun_from_message_id: int | None = None
    expected_transcript_version: int | None = None


def _tool_signature(name: str, arguments: Any) -> str:
    return name + json.dumps(arguments, sort_keys=True)


def _replay_executor(events: list[dict[str, Any]]) -> Callable[[str, Any, list[str]], str]:
    """Replay recorded tool results in occurrence order without executing tools."""
    pending: dict[str, list[int]] = {}
    occurrences: list[dict[str, Any]] = []
    for event in events:
        kind = event.get("kind")
        payload = event.get("payload") or {}
        call_id = str(payload.get("id", ""))
        if kind == "tool_call":
            name = str(payload.get("name", ""))
            arguments = payload.get("arguments") or {}
            occurrences.append(
                {
                    "signature": _tool_signature(name, arguments),
                    "result": None,
                    "used": False,
                }
            )
            pending.setdefault(call_id, []).append(len(occurrences) - 1)
        elif kind == "tool_result":
            waiting = pending.get(call_id) or []
            if waiting:
                index = waiting.pop(0)
                occurrences[index]["result"] = str(
                    payload.get("content") or payload.get("content_preview") or ""
                )

    def replay(name: str, arguments: Any, roots: list[str]) -> str:
        signature = _tool_signature(name, arguments)
        for occurrence in occurrences:
            if (
                not occurrence["used"]
                and occurrence["result"] is not None
                and occurrence["signature"] == signature
            ):
                occurrence["used"] = True
                return str(occurrence["result"])
        return (
            "Error: tool execution disabled during rerun to prevent duplicate "
            f"side effects ({name})."
        )

    return replay


def _prepare_rerun(store: Store, payload: ChatStreamRequest) -> dict[str, Any]:
    if payload.chat_id is None:
        raise HTTPException(status_code=400, detail="Rerun requires chat_id")
    chat = store.get_chat(payload.chat_id)
    if chat is None:
        raise HTTPException(status_code=404, detail="Chat not found")
    version = store.get_chat_version(payload.chat_id)
    if version != payload.expected_transcript_version:
        raise HTTPException(
            status_code=409, detail="Transcript changed; reload the chat before rerunning"
        )
    messages = chat["messages"]
    index = next(
        (i for i, message in enumerate(messages) if int(message["id"]) == payload.rerun_from_message_id),
        None,
    )
    if index is None:
        raise HTTPException(status_code=409, detail="Message to rerun no longer exists")
    if messages[index]["role"] != "assistant":
        raise HTTPException(status_code=400, detail="Rerun target must be an assistant message")
    user_index = index - 1
    while user_index >= 0 and messages[user_index]["role"] != "user":
        user_index -= 1
    if user_index < 0:
        raise HTTPException(status_code=400, detail="Rerun target has no preceding user message")
    user_message = messages[user_index]["content"]
    if payload.message != user_message:
        raise HTTPException(status_code=409, detail="Rerun message does not match the stored user message")
    user_message_id = int(messages[user_index]["id"])
    original_run = store.get_run_for_assistant_message(payload.chat_id, payload.rerun_from_message_id)
    return {
        "user_message": user_message,
        "history": [
            {"role": message["role"], "content": message["content"]}
            for message in messages[:user_index]
        ],
        "user_message_id": user_message_id,
        "from_message_id": int(payload.rerun_from_message_id),
        "expected_version": int(version),
        "cutoff_event_id": store.get_tool_result_cutoff_event_id(payload.chat_id, user_message_id),
        "replay_executor": _replay_executor(original_run["events"] if original_run else []),
    }


def _stream_timings(value: Any) -> dict[str, int | float] | None:
    """Only expose safe numeric llama-server metrics on chat streams."""
    if not isinstance(value, dict):
        return None
    metrics = {}
    for phase in ("prompt", "predicted"):
        for unit in ("n", "ms", "per_second"):
            key = f"{phase}_{unit}"
            number = value.get(key)
            if type(number) not in (int, float) or not 0 <= number <= 2**53 - 1:
                continue
            if unit == "n" and type(number) is not int:
                continue
            metrics[key] = number
    return metrics or None


def _next_item(iterator: Any) -> tuple[bool, Any]:
    """Capture StopIteration inside the worker thread, not inside a Future."""
    try:
        return True, next(iterator)
    except StopIteration as stop:
        return False, stop.value


async def _finish_cleanup(awaitable: Any) -> None:
    """Wait for worker cleanup even if the surrounding task was cancelled."""
    task = asyncio.ensure_future(awaitable)
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            pass
    task.result()


class _IteratorDriver:
    """Own one synchronous iterator on a single dedicated worker thread.

    next() and close() run on the same thread, so a running generator is never
    closed from another thread and closing waits for an in-flight next() to
    finish before the provider reservation is released.
    """

    def __init__(self, iterator: Any) -> None:
        self._iterator = iterator
        self._loop = asyncio.get_running_loop()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chat-stream")

    async def next(self) -> tuple[bool, Any]:
        return await self._loop.run_in_executor(self._executor, _next_item, self._iterator)

    async def aclose(self) -> None:
        try:
            await _finish_cleanup(
                self._loop.run_in_executor(self._executor, self._close)
            )
        finally:
            self._executor.shutdown(wait=True)

    def _close(self) -> None:
        close = getattr(self._iterator, "close", None)
        if callable(close):
            close()


class PinnedStreamingResponse(StreamingResponse):
    """StreamingResponse that closes its generator and releases a provider pin."""

    def __init__(self, content: Any, *, pin: Any = None, **kwargs: Any) -> None:
        super().__init__(content, **kwargs)
        self._pin = pin

    async def stream_response(self, send: Any) -> None:
        try:
            await super().stream_response(send)
        finally:
            try:
                aclose = getattr(self.body_iterator, "aclose", None)
                if callable(aclose):
                    await _finish_cleanup(aclose())
            finally:
                if self._pin is not None:
                    self._pin.release()


def create_inference_router() -> APIRouter:
    router = APIRouter(prefix="/api", tags=["inference"])

    def manager(request: Request) -> InferenceManager:
        return request.app.state.inference

    @router.get("/inference/status")
    def status(request: Request) -> dict[str, Any]:
        return manager(request).status()

    @router.post("/inference/load")
    def load(request: Request, payload: LoadModelRequest) -> dict[str, Any]:
        return load_model(request, payload)

    @router.post("/inference/load/verified")
    def load_verified(request: Request, payload: VerifiedLoadRequest) -> dict[str, Any]:
        downloads = request.app.state.downloads
        job = downloads.snapshot(payload.job_id)
        if job is None:
            raise HTTPException(status_code=409, detail="Verified download is no longer available")
        if is_split_gguf_name(Path(job["path"]).name):
            raise HTTPException(status_code=409, detail="Verified loading requires a single GGUF file")
        model = LoadModelRequest(
            model_path=job["path"], parameters=payload.parameters,
            backend=ServingBackend.llama_server.value,
        )
        return load_model(request, model, verified_job=job)

    def load_model(
        request: Request, payload: LoadModelRequest, *, verified_job: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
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
            if verified_job is not None:
                with request.app.state.downloads.verified_load(verified_job["job_id"], payload.model_path) as snapshot:
                    return manager(request).load(
                        payload.model_path, payload.parameters.model_dump(), [],
                        backend=selected.value, force_reload=True, verified_snapshot=snapshot,
                        verified_sha256=verified_job["sha256"],
                    )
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
        try:
            return manager(request).unload()
        except InferenceBusyError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @router.post("/chat/stream")
    def chat_stream(request: Request, payload: ChatStreamRequest) -> StreamingResponse:
        active = manager(request)
        pin_fn = getattr(active, "pin", None)
        pinned = None
        if callable(pin_fn):
            try:
                pinned, provider_status = active.pin()
            except RuntimeError as error:
                raise HTTPException(status_code=409, detail=str(error)) from error
        else:
            provider_status = active.status()
        try:
            if not provider_status["loaded"]:
                raise HTTPException(status_code=409, detail="No model is loaded")

            store = request.app.state.store
            skills_dir = Path(request.app.state.skills_dir)
            if (payload.rerun_from_message_id is None) != (payload.expected_transcript_version is None):
                raise HTTPException(
                    status_code=400,
                    detail="Rerun requires both rerun_from_message_id and expected_transcript_version",
                )
            rerun = (
                _prepare_rerun(store, payload)
                if payload.rerun_from_message_id is not None
                else None
            )
            configured_hooks = [] if rerun is not None else store.get_setting("hooks", [])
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
            if rerun is not None:
                user_message = rerun["user_message"]
                history = rerun["history"]
                trigger_message_id = rerun["user_message_id"]
                max_tool_result_event_id = rerun["cutoff_event_id"]
            else:
                user_message = payload.message
                history = payload.history
                chat = store.get_chat(payload.chat_id) if payload.chat_id is not None else None
                trigger_message_id = (
                    max((int(message["id"]) for message in chat["messages"]), default=None)
                    if chat is not None
                    else None
                )
                max_tool_result_event_id = None
            try:
                compiled = compile_context(
                    store,
                    provider_status,
                    loaded_n_ctx,
                    payload,
                    skills_dir,
                    configured_hooks,
                    user_message,
                    history,
                    payload.chat_id,
                    inference=active,
                    allow_compaction=rerun is None,
                    tools_enabled=tools_enabled,
                    prefix_max_message_id=rerun["user_message_id"] if rerun is not None else None,
                    max_tool_result_event_id=max_tool_result_event_id,
                    sync_fts=rerun is None,
                )
            except KeyError as error:
                raise HTTPException(status_code=404, detail="Chat not found") from error
            messages: list[dict[str, Any]] = compiled["messages"]
            pin_kwargs = {"pin": pinned} if pinned is not None else {}
            sampling = payload.parameters.model_dump() if payload.parameters else {}
            adapters = [adapter.model_dump(exclude_none=True) for adapter in payload.adapters]

            budget = AgentBudget()
            budget_data = asdict(budget)
            if tools_enabled:
                budget_data["tools_enabled"] = True
            run_id = store.create_run(
                payload.chat_id, budget_data, trigger_message_id=trigger_message_id, retrievable=rerun is None
            )
        except BaseException:
            if pinned is not None:
                pinned.release()
            raise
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
                **pin_kwargs,
            )

        def sse(event: dict[str, Any]) -> str:
            return "data: " + json.dumps(event) + "\n\n"

        def error_sse(error: str) -> str:
            return "event: error\ndata: " + json.dumps({"detail": error}) + "\n\n"

        async def events() -> AsyncIterator[str]:
            status = "running"
            final_text = ""
            reasoning_text = ""
            error: str | None = None
            timings: dict[str, Any] | None = None
            finalized = False
            error_sent = False
            rerun_committed = False
            committed_message_id: int | None = None
            committed_version: int | None = None
            driver: _IteratorDriver | None = None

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
                            execute_tool_fn=rerun["replay_executor"] if rerun is not None else None,
                        )
                        driver = _IteratorDriver(iterator)
                        while True:
                            if await request.is_disconnected():
                                cancel_state["disconnected"] = True
                            has_event, value = await driver.next()
                            if not has_event:
                                if not isinstance(value, dict):
                                    raise RuntimeError("Agent runtime returned no result")
                                status = value["status"]
                                final_text = value["final_text"]
                                error = value.get("error")
                                timings = _stream_timings(value.get("timings"))
                                break
                            event = value
                            if "reasoning" in event:
                                reasoning_text += str(event["reasoning"])
                                store.add_run_event(run_id, "reasoning", {"text": event["reasoning"]})
                            elif "activity" in event:
                                store.add_run_event(run_id, "activity", event)
                            elif "tool_call" in event:
                                store.add_run_event(run_id, "tool_call", event["tool_call"])
                            elif "tool_result" in event:
                                store.add_run_event(run_id, "tool_result", event["tool_result"])
                            yield sse(event)
                        if status == "failed" and error:
                            error_sent = True
                            yield error_sse(error)
                    else:
                        deltas_fn = getattr(active, "stream_deltas", None)
                        if callable(deltas_fn):
                            iterator = deltas_fn(messages, sampling, adapters=adapters, **pin_kwargs)
                        else:
                            iterator = (
                                ("content", token)
                                for token in active.stream(messages, sampling, adapters=adapters, **pin_kwargs)
                            )
                        driver = _IteratorDriver(iterator)
                        while True:
                            disconnected = await request.is_disconnected()
                            if disconnected:
                                cancel_state["disconnected"] = True
                            if disconnected or is_cancelled():
                                status = "cancelled"
                                error = "Client disconnected" if disconnected else "Cancelled by user"
                                yield sse({"activity": "Cancelled"})
                                break
                            has_token, item = await driver.next()
                            if not has_token:
                                timings = _stream_timings(item)
                                status = "completed"
                                break
                            kind, text = item
                            if kind == "reasoning":
                                reasoning_text += text
                                yield sse({"reasoning": text})
                            else:
                                final_text += text
                                yield sse({"token": text})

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
                    error_sent = True
                    yield error_sse(error)

                if rerun is not None:
                    # Only a completed, nonempty replacement may touch the original
                    # transcript; every other outcome leaves it fully intact.
                    if status == "completed" and (await request.is_disconnected() or is_cancelled()):
                        status, error = "cancelled", "Rerun cancelled before replacement"
                    if status == "completed" and not error and (final_text or reasoning_text).strip():
                        try:
                            committed_message_id, committed_version = store.commit_rerun(
                                payload.chat_id,
                                rerun["expected_version"],
                                rerun["from_message_id"],
                                final_text,
                                reasoning_text,
                                trigger_message_id=rerun["user_message_id"],
                                run_id=run_id,
                            )
                            rerun_committed = True
                        except Exception as exc:
                            status = "failed"
                            error = f"Rerun replacement failed; original response preserved: {exc}"
                            if not error_sent:
                                error_sent = True
                                yield error_sse(error)
                    elif not error_sent:
                        error_sent = True
                        yield error_sse(error or "Rerun did not complete; original response preserved")

                finalize(status, error)
                if rerun is not None:
                    rerun_status: dict[str, Any] = {"rerun_committed": rerun_committed}
                    if rerun_committed:
                        rerun_status["message_id"] = committed_message_id
                        rerun_status["transcript_version"] = committed_version
                    yield sse(rerun_status)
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
                # Close on the owning worker thread before releasing the pin so
                # no provider can be stopped while its generator is still active.
                if driver is not None:
                    await _finish_cleanup(driver.aclose())
                # If the client closes the stream early, the generator receives
                # GeneratorExit here; still record a terminal run status.
                if not finalized:
                    cancel_state["disconnected"] = True
                    abandoned_status = "cancelled" if status == "running" else status
                    abandoned_error = error or (
                        "Stream closed before completion" if status == "running" else None
                    )
                    finalize(abandoned_status, abandoned_error)
                if pinned is not None:
                    pinned.release()

        return PinnedStreamingResponse(events(), pin=pinned, media_type="text/event-stream")

    return router
