from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Response, status
from pydantic import BaseModel, Field

from app import hooks as hook_lib
from app import skills as skill_lib
from app.file_tools import is_within_roots
from app.store import Store


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)
    path: str = Field(default="", max_length=2000)


class ProjectUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=500)
    path: str | None = Field(default=None, max_length=2000)


class ChatUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    project_id: int | None = None
    skills: list[str] | None = None


class AttachmentCreate(BaseModel):
    path: str = Field(min_length=1)


class SkillUpsert(BaseModel):
    id: str | None = None
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=300)
    content: str = Field(min_length=1)


class SkillImport(BaseModel):
    path: str = Field(min_length=1, max_length=2000)
    overwrite: bool = False


class HookCreate(BaseModel):
    name: str = Field(default="", max_length=120)
    event: str = Field(default="pre_prompt")
    command: str = Field(min_length=1)
    enabled: bool = True
    timeout_s: float = 10.0


class HookUpdate(BaseModel):
    name: str | None = None
    event: str | None = None
    command: str | None = None
    enabled: bool | None = None
    timeout_s: float | None = None


def create_agent_router(store: Store, skills_dir: Path) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["projects", "skills", "hooks", "attachments"])

    # ------------------------------------------------------------------ projects

    def _resolve_project_path(raw: str) -> str:
        """Projects may be bound to a repo/folder; empty means chats-only."""
        text = raw.strip()
        if not text:
            return ""
        candidate = Path(text).expanduser()
        if not candidate.is_absolute():
            raise HTTPException(status_code=400, detail="Project folder path must be absolute")
        if not candidate.exists() or not candidate.is_dir():
            raise HTTPException(status_code=400, detail=f"Project folder not found: {candidate}")
        resolved = candidate.resolve()
        if not is_within_roots(resolved, store.list_scan_roots()):
            raise HTTPException(status_code=403, detail="Choose a folder inside a scan root configured in Settings.")
        return str(resolved)

    @router.get("/projects")
    def list_projects() -> list[dict[str, Any]]:
        return store.list_projects()

    @router.post("/projects", status_code=status.HTTP_201_CREATED)
    def create_project(payload: ProjectCreate) -> dict[str, Any]:
        path = _resolve_project_path(payload.path)
        return store.create_project(payload.name.strip(), payload.description.strip(), path)

    @router.patch("/projects/{project_id}")
    def update_project(project_id: int, payload: ProjectUpdate) -> dict[str, Any]:
        if store.get_project(project_id) is None:
            raise HTTPException(status_code=404, detail="Project not found")
        fields = payload.model_dump(exclude_unset=True)
        if fields.get("path") is not None:
            fields["path"] = _resolve_project_path(str(fields["path"]))
        updated = store.update_project(project_id, fields)
        if updated is None:
            raise HTTPException(status_code=404, detail="Project not found")
        return updated

    @router.delete("/projects/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_project(project_id: int, response: Response) -> None:
        if not store.delete_project(project_id):
            raise HTTPException(status_code=404, detail="Project not found")
        response.status_code = status.HTTP_204_NO_CONTENT

    # ------------------------------------------------------------- chat metadata

    @router.patch("/chats/{chat_id}")
    def update_chat(chat_id: int, payload: ChatUpdate) -> dict[str, Any]:
        fields = payload.model_dump(exclude_unset=True)
        if "project_id" in fields and fields["project_id"] is not None:
            if store.get_project(int(fields["project_id"])) is None:
                raise HTTPException(status_code=404, detail="Project not found")
        updated = store.update_chat(chat_id, fields)
        if updated is None:
            raise HTTPException(status_code=404, detail="Chat not found")
        return updated

    # --------------------------------------------------------------- attachments

    @router.post("/chats/{chat_id}/attachments", status_code=status.HTTP_201_CREATED)
    def add_attachment(chat_id: int, payload: AttachmentCreate) -> dict[str, Any]:
        if store.get_chat(chat_id) is None:
            raise HTTPException(status_code=404, detail="Chat not found")
        raw = payload.path.strip()
        path = Path(raw).expanduser()
        if not path.is_absolute():
            raise HTTPException(status_code=400, detail="Attachment path must be absolute")
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Path not found: {path}")
        path = path.resolve()
        kind = "folder" if path.is_dir() else "file"
        return store.add_attachment(chat_id, str(path), kind, path.name or str(path))

    @router.delete(
        "/chats/{chat_id}/attachments/{attachment_id}",
        status_code=status.HTTP_204_NO_CONTENT,
    )
    def remove_attachment(chat_id: int, attachment_id: int, response: Response) -> None:
        if not store.remove_attachment(chat_id, attachment_id):
            raise HTTPException(status_code=404, detail="Attachment not found")
        response.status_code = status.HTTP_204_NO_CONTENT

    # -------------------------------------------------------------------- skills

    @router.get("/skills")
    def list_skills() -> list[dict[str, Any]]:
        return skill_lib.list_skills(skills_dir)

    @router.post("/skills", status_code=status.HTTP_201_CREATED)
    def save_skill(payload: SkillUpsert) -> dict[str, Any]:
        skill_id = (payload.id or payload.name).strip().lower()
        skill_id = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in skill_id)[:64]
        try:
            return skill_lib.save_skill(skills_dir, skill_id, payload.name, payload.description, payload.content)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @router.delete("/skills/{skill_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_skill(skill_id: str, response: Response) -> None:
        if not skill_lib.delete_skill(skills_dir, skill_id):
            raise HTTPException(status_code=404, detail="Skill not found")
        response.status_code = status.HTTP_204_NO_CONTENT

    @router.get("/skills/import-sources")
    def skill_import_sources() -> list[dict[str, Any]]:
        home = Path.home()
        candidates = [
            ("Hermes skills", home / ".hermes" / "skills"),
            ("Superpowers", home / ".hermes" / "plugins" / "superpowers" / "skills"),
            ("Godmode profile", home / ".hermes" / "profiles" / "godmode" / "skills"),
            ("Hermes optional skills", home / ".hermes" / "hermes-agent" / "optional-skills"),
            ("Claude Code skills", home / ".claude" / "skills"),
            ("Codex skills", home / ".codex" / "skills"),
            ("OpenCode skills", home / ".opencode" / "skills"),
        ]
        return [
            {"label": label, "path": str(path), "skill_count": skill_lib.count_source_skills(path)}
            for label, path in candidates
            if path.is_dir()
        ]

    @router.post("/skills/import", status_code=status.HTTP_201_CREATED)
    def import_skills(payload: SkillImport) -> dict[str, Any]:
        source = Path(payload.path).expanduser()
        if not source.is_absolute():
            raise HTTPException(status_code=400, detail="Skill folder path must be absolute")
        if not source.exists() or not source.is_dir():
            raise HTTPException(status_code=400, detail=f"Skill folder not found: {source}")
        try:
            return skill_lib.import_skills_from_dir(skills_dir, source, overwrite=payload.overwrite)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    # --------------------------------------------------------------------- hooks

    def _hooks() -> list[dict[str, Any]]:
        stored = store.get_setting("hooks", [])
        return stored if isinstance(stored, list) else []

    @router.get("/hooks")
    def list_hooks() -> list[dict[str, Any]]:
        return _hooks()

    @router.post("/hooks", status_code=status.HTTP_201_CREATED)
    def create_hook(payload: HookCreate) -> dict[str, Any]:
        try:
            hook = hook_lib.normalize_hook(payload.model_dump())
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        items = _hooks() + [hook]
        store.set_setting("hooks", items)
        return hook

    @router.patch("/hooks/{hook_id}")
    def update_hook(hook_id: str, payload: HookUpdate) -> dict[str, Any]:
        items = _hooks()
        for index, item in enumerate(items):
            if item.get("id") == hook_id:
                merged = {**item, **payload.model_dump(exclude_unset=True)}
                try:
                    items[index] = hook_lib.normalize_hook(merged, existing_id=hook_id)
                except ValueError as error:
                    raise HTTPException(status_code=400, detail=str(error)) from error
                store.set_setting("hooks", items)
                return items[index]
        raise HTTPException(status_code=404, detail="Hook not found")

    @router.delete("/hooks/{hook_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_hook(hook_id: str, response: Response) -> None:
        items = _hooks()
        remaining = [item for item in items if item.get("id") != hook_id]
        if len(remaining) == len(items):
            raise HTTPException(status_code=404, detail="Hook not found")
        store.set_setting("hooks", remaining)
        response.status_code = status.HTTP_204_NO_CONTENT

    return router
