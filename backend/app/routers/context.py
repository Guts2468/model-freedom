from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from app.compaction import compact_chat
from app.inference import InferenceBusyError
from app.context_compiler import compile_context
from app.store import CHAT_STATE_LIST_FIELDS, Store


class TaskStatePatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    goal: str = ""
    constraints: list[str] = Field(default_factory=list)
    definition_of_done: list[str] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)
    completed: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    next_action: str = ""
    artifacts: list[str] = Field(default_factory=list)


def create_context_router(store: Store, skills_dir: Path | None = None) -> APIRouter:
    router = APIRouter(prefix="/api/chats", tags=["context"])
    skills_root = skills_dir or store.path.parent / "skills"

    @router.get("/{chat_id}/state")
    def get_chat_state(chat_id: int) -> dict[str, Any]:
        if store.get_chat(chat_id) is None:
            raise HTTPException(status_code=404, detail="Chat not found")
        return store.get_chat_state(chat_id)

    @router.patch("/{chat_id}/state")
    def patch_chat_state(chat_id: int, payload: TaskStatePatch) -> dict[str, Any]:
        if store.get_chat(chat_id) is None:
            raise HTTPException(status_code=404, detail="Chat not found")
        supplied = payload.model_dump(exclude_unset=True)
        fields = {
            field: (
                [item.strip() for item in value if item.strip()]
                if field in CHAT_STATE_LIST_FIELDS
                else value.strip()
            )
            for field, value in supplied.items()
        }
        return store.upsert_chat_state(chat_id, fields)

    @router.post("/{chat_id}/compact")
    def compact(chat_id: int, request: Request) -> dict[str, Any]:
        if store.get_chat(chat_id) is None:
            raise HTTPException(status_code=404, detail="Chat not found")
        manager = request.app.state.inference
        pin_fn = getattr(manager, "pin", None)
        pinned = None
        try:
            if callable(pin_fn):
                try:
                    pinned, provider_status = pin_fn()
                except InferenceBusyError as error:
                    raise HTTPException(status_code=409, detail=str(error)) from error
                except RuntimeError:
                    # Never switch to a model loaded after the failed reservation.
                    provider_status = {"loaded": False}
            else:
                provider_status = manager.status()
            parameters = provider_status.get("parameters") or {}
            loaded_n_ctx = parameters.get("n_ctx") if isinstance(parameters, dict) else None
            n_ctx = int(loaded_n_ctx or 4096)
            token_provider = (
                getattr(pinned, "provider", None) if pinned is not None else manager
            ) or provider_status
            deps: dict[str, Any] = {
                "inference": manager,
                "provider_status": provider_status,
                "token_provider": token_provider,
                "allow_compaction": True,
            }
            if pinned is not None:
                deps["pin"] = pinned
            return compact_chat(store, deps, chat_id, n_ctx, force=True)
        finally:
            if pinned is not None:
                pinned.release()

    @router.get("/{chat_id}/context")
    def context_preview(chat_id: int, request: Request, message: str = "") -> dict[str, Any]:
        chat = store.get_chat(chat_id)
        if chat is None:
            raise HTTPException(status_code=404, detail="Chat not found")
        manager = request.app.state.inference
        provider_status = manager.status()
        parameters = provider_status.get("parameters") or {}
        loaded_n_ctx = parameters.get("n_ctx") if isinstance(parameters, dict) else None
        payload = SimpleNamespace(
            system_prompt="",
            skills=list(chat.get("skills") or []),
            parameters=None,
            use_tools=None,
        )
        hooks = store.get_setting("hooks", [])
        hooks = hooks if isinstance(hooks, list) else []
        tools_enabled = bool(
            store.get_setting("file_tools_enabled", False)
            and store.list_scan_roots()
            and manager.supports_tools()
        )
        compiled = compile_context(
            store,
            provider_status,
            loaded_n_ctx,
            payload,
            skills_root,
            hooks,
            message,
            [],
            chat_id,
            inference=manager,
            allow_compaction=False,
            tools_enabled=tools_enabled,
        )
        return {
            "sections": compiled["sections"],
            "budget_tokens": compiled["budget_tokens"],
            "total_tokens": compiled["total_tokens"],
            "truncated": compiled["truncated"],
            "compacted": compiled["compacted"],
            "summary_updated": compiled["summary_updated"],
            "retrieved": compiled["retrieved"],
        }

    return router
