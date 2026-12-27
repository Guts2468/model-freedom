from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Response, status
from pydantic import BaseModel, Field

from app import file_tools
from app.store import Store


class FileWriteRequest(BaseModel):
    path: str
    content: str


class ChatCreateRequest(BaseModel):
    title: str = Field(default="New chat", min_length=1, max_length=200)
    project_id: int | None = None
    skills: list[str] = Field(default_factory=list)


class ChatMessageRequest(BaseModel):
    role: str = Field(pattern="^(user|assistant|system)$")
    content: str
    reasoning: str = ""


class ChatImport(BaseModel):
    title: str = "Imported chat"
    messages: list[dict[str, Any]] = Field(default_factory=list)


def create_files_chat_router(store: Store) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["files", "chats"])

    def roots() -> list[str]:
        return store.list_scan_roots()

    def require_file_tools() -> None:
        if not bool(store.get_setting("file_tools_enabled", False)):
            raise HTTPException(status_code=403, detail="File tools are disabled")

    @router.get("/files")
    def list_files(path: str) -> dict[str, Any]:
        require_file_tools()
        try:
            entries = file_tools.list_directory(Path(path), roots())
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {"entries": entries}

    @router.get("/files/read")
    def read_file(path: str) -> dict[str, Any]:
        require_file_tools()
        try:
            content = file_tools.read_file(Path(path), roots())
        except (ValueError, OSError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {"path": str(Path(path).expanduser().resolve()), "content": content}

    @router.post("/files/write")
    def write_file(payload: FileWriteRequest) -> dict[str, Any]:
        require_file_tools()
        try:
            return file_tools.write_file(Path(payload.path), payload.content, roots())
        except (ValueError, OSError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @router.get("/chats", response_model=list[dict[str, Any]])
    def list_chats() -> list[dict[str, Any]]:
        return store.list_chats()

    @router.post("/chats", status_code=status.HTTP_201_CREATED, response_model=dict[str, Any])
    def create_chat(payload: ChatCreateRequest) -> dict[str, Any]:
        chat_id = store.create_chat(payload.model_dump())
        chat = store.get_chat(chat_id)
        if chat is None:
            raise HTTPException(status_code=500, detail="Chat could not be read")
        return chat

    @router.get("/chats/{chat_id}", response_model=dict[str, Any])
    def get_chat(chat_id: int) -> dict[str, Any]:
        chat = store.get_chat(chat_id)
        if chat is None:
            raise HTTPException(status_code=404, detail="Chat not found")
        return chat

    @router.post("/chats/{chat_id}/messages", status_code=status.HTTP_201_CREATED)
    def append_message(chat_id: int, payload: ChatMessageRequest) -> dict[str, Any]:
        if store.get_chat(chat_id) is None:
            raise HTTPException(status_code=404, detail="Chat not found")
        store.append_message(chat_id, payload.role, payload.content, payload.reasoning)
        chat = store.get_chat(chat_id)
        if chat is None:
            raise HTTPException(status_code=500, detail="Chat could not be read")
        return chat

    @router.delete("/chats/{chat_id}/messages/{message_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_messages_from(chat_id: int, message_id: int) -> None:
        if not store.delete_messages_from(chat_id, message_id):
            raise HTTPException(status_code=404, detail="Message not found")

    @router.get("/chats/{chat_id}/export")
    def export_chat(chat_id: int) -> dict[str, Any]:
        try:
            return store.export_chat(chat_id)
        except KeyError as error:
            raise HTTPException(status_code=404, detail="Chat not found") from error

    @router.post("/chats/import", status_code=status.HTTP_201_CREATED)
    def import_chat(payload: ChatImport) -> dict[str, Any]:
        chat_id = store.import_chat(payload.model_dump())
        chat = store.get_chat(chat_id)
        if chat is None:
            raise HTTPException(status_code=500, detail="Chat could not be read")
        return chat

    @router.delete("/chats/{chat_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_chat(chat_id: int, response: Response) -> None:
        if not store.delete_chat(chat_id):
            raise HTTPException(status_code=404, detail="Chat not found")
        response.status_code = status.HTTP_204_NO_CONTENT

    return router
