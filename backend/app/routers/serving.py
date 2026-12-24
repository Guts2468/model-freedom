from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from app import file_tools
from app.discovery import model_load_roots
from app.inference import InferenceManager
from app.providers.base import ServingBackend
from app.routers.profiles import InferenceParameters
from app.store import Store


class ServingProfilePayload(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    backend: str = ServingBackend.llama_server.value
    base_model: str = Field(min_length=1)
    adapter_slots: list[dict[str, Any]] = Field(default_factory=list)
    parameters: InferenceParameters = Field(default_factory=InferenceParameters)
    launch_flags: list[str] = Field(default_factory=list)
    port: int = Field(default=18081, ge=1, le=65535)


def create_serving_router(store: Store) -> APIRouter:
    router = APIRouter(prefix="/api/serving-profiles", tags=["serving"])

    def manager(request: Request) -> InferenceManager:
        return request.app.state.inference

    @router.get("", response_model=list[dict[str, Any]])
    def list_profiles() -> list[dict[str, Any]]:
        return store.list_serving_profiles()

    @router.post("", status_code=201, response_model=dict[str, Any])
    def save_profile(payload: ServingProfilePayload) -> dict[str, Any]:
        try:
            ServingBackend(payload.backend)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=f"Unsupported backend: {payload.backend}") from error
        return store.save_serving_profile(payload.model_dump())

    @router.get("/{profile_id}", response_model=dict[str, Any])
    def get_profile(profile_id: int) -> dict[str, Any]:
        profile = store.get_serving_profile(profile_id)
        if profile is None:
            raise HTTPException(status_code=404, detail="Serving profile not found")
        return profile

    @router.delete("/{profile_id}", status_code=204)
    def delete_profile(profile_id: int, response: Response) -> None:
        if not store.delete_serving_profile(profile_id):
            raise HTTPException(status_code=404, detail="Serving profile not found")
        response.status_code = 204

    @router.post("/{profile_id}/apply", response_model=dict[str, Any])
    def apply_profile(profile_id: int, request: Request) -> dict[str, Any]:
        """Load a saved serving profile into the active inference manager."""
        profile = store.get_serving_profile(profile_id)
        if profile is None:
            raise HTTPException(status_code=404, detail="Serving profile not found")
        backend_name = profile.get("backend") or ServingBackend.llama_server.value
        try:
            selected = ServingBackend(backend_name)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=f"Unsupported backend: {backend_name}") from error
        if selected == ServingBackend.vllm_http and not bool(store.get_setting("vllm_opt_in", False)):
            raise HTTPException(
                status_code=403,
                detail="vLLM is opt-in only. Enable vllm_opt_in in settings; quantized weights are required on 16 GB VRAM.",
            )

        loras: list[dict[str, Any]] = []
        try:
            load_roots = model_load_roots(
                store.list_scan_roots(),
                list(store.get_setting("auto_model_dirs", []) or []),
            )
            if selected != ServingBackend.vllm_http:
                file_tools.ensure_within_roots(Path(profile["base_model"]), load_roots)
            for adapter in profile.get("adapter_slots") or []:
                item = dict(adapter)
                if not item.get("path"):
                    continue
                if item.get("enabled", True) and selected != ServingBackend.vllm_http:
                    file_tools.ensure_within_roots(Path(item["path"]), store.list_scan_roots())
                if item.get("scale") is None:
                    item["scale"] = item.get("alpha", 1.0)
                loras.append(item)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

        try:
            status = manager(request).load(
                profile["base_model"],
                parameters=profile.get("parameters") or {},
                loras=loras,
                backend=selected.value,
                port=profile.get("port"),
                launch_flags=profile.get("launch_flags") or [],
            )
        except FileNotFoundError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        return {"profile_id": profile_id, "status": status}

    return router
