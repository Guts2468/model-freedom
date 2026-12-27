from typing import Any

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from app.store import Store


class InferenceParameters(BaseModel):
    n_ctx: int = Field(default=4096, ge=128, le=1048576)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    top_k: int = Field(default=40, ge=0, le=100000)
    repeat_penalty: float = Field(default=1.1, ge=0.0, le=3.0)
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    mirostat: int = Field(default=0, ge=0, le=2)
    mirostat_tau: float = Field(default=5.0, ge=0.0, le=20.0)
    mirostat_eta: float = Field(default=0.1, ge=0.0, le=1.0)
    rope_scaling: float = Field(default=1.0, ge=0.0, le=100.0)
    rope_freq_base: float = Field(default=10000.0, gt=0.0)
    n_gpu_layers: int = Field(default=-1, ge=-1, le=100000)
    n_batch: int = Field(default=256, ge=1, le=65536)
    threads: int = Field(default=4, ge=1, le=1024)


class LoraAdapter(BaseModel):
    path: str
    alpha: float = Field(default=1.0, ge=0.0, le=100.0)
    enabled: bool = True
    id: int | str | None = None
    name: str | None = None
    role: str = "general"
    base_model: str | None = None
    format: str | None = None
    rank: int | None = None
    scale: float | None = Field(default=None, ge=0.0, le=100.0)
    hash: str | None = None
    created_at: str | None = None


class ProfilePayload(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    model_path: str = Field(min_length=1)
    system_prompt: str = ""
    prompt_template: str = ""
    description: str = Field(default="", max_length=500)
    icon: str = Field(default="", max_length=16)
    skills: list[str] = Field(default_factory=list)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    parameters: InferenceParameters = Field(default_factory=InferenceParameters)
    loras: list[LoraAdapter] = Field(default_factory=list)


def create_profiles_router(store: Store) -> APIRouter:
    router = APIRouter(prefix="/api/profiles", tags=["profiles"])

    @router.get("", response_model=list[dict[str, Any]])
    def list_profiles() -> list[dict[str, Any]]:
        return store.list_profiles()

    @router.post("", status_code=201, response_model=dict[str, Any])
    def save_profile(payload: ProfilePayload) -> dict[str, Any]:
        profile_id = store.save_profile(payload.model_dump())
        profile = store.get_profile(profile_id)
        if profile is None:
            raise HTTPException(status_code=500, detail="Saved profile could not be read")
        return profile

    @router.patch("/{profile_id}", response_model=dict[str, Any])
    def update_profile(profile_id: int, payload: ProfilePayload) -> dict[str, Any]:
        fields = payload.model_dump(exclude_unset=True)
        if payload.temperature is not None:
            fields["parameters"] = {**fields.get("parameters", {}), "temperature": payload.temperature}
        fields.pop("temperature", None)
        updated = store.update_profile(profile_id, fields)
        if updated is None:
            raise HTTPException(status_code=404, detail="Profile not found")
        return updated

    @router.get("/{profile_id}", response_model=dict[str, Any])
    def get_profile(profile_id: int) -> dict[str, Any]:
        profile = store.get_profile(profile_id)
        if profile is None:
            raise HTTPException(status_code=404, detail="Profile not found")
        return profile

    @router.delete("/{profile_id}", status_code=204)
    def delete_profile(profile_id: int, response: Response) -> None:
        if store.get_profile(profile_id) is None:
            raise HTTPException(status_code=404, detail="Profile not found")
        store.delete_profile(profile_id)
        response.status_code = 204

    return router
