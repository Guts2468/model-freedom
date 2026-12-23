import hashlib
import re
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from app import file_tools
from app.discovery import detect_format, parse_gguf_metadata, parse_safetensors_metadata, scan_roots
from app.resources import gpu_status, llama_server_status
from app.store import Store


class ScanRootRequest(BaseModel):
    path: str


class SettingsUpdate(BaseModel):
    hf_opt_in: bool | None = None
    file_tools_enabled: bool | None = None
    vllm_opt_in: bool | None = None
    setup_complete: bool | None = None


class DeleteModelRequest(BaseModel):
    path: str


class DeleteModelFileRequest(BaseModel):
    path: str
    confirm: bool = False


class VerifyModelRequest(BaseModel):
    path: str


class RegisterModelRequest(BaseModel):
    path: str


class HubDownloadRequest(BaseModel):
    repo_id: str
    filename: str
    destination: str


def create_core_router(store: Store) -> APIRouter:
    router = APIRouter(prefix="/api")

    @router.get("/health")
    def health(request: Request) -> dict[str, Any]:
        inference = request.app.state.inference.status()
        roots = store.list_scan_roots()
        models = store.list_models()
        database_path = Path(request.app.state.database_path)
        llama = llama_server_status()
        gpu = gpu_status()
        return {
            "status": "ok",
            "local_only": True,
            "database": "ok",
            "telemetry": False,
            "database_path": str(database_path),
            "data_dir": str(database_path.parent),
            "scan_roots": roots,
            "model_count": len(models),
            "setup_complete": bool(store.get_setting("setup_complete", False)),
            "llama_server": llama,
            "gpu": gpu,
            "inference": {
                "backend_available": inference["backend_available"],
                "loaded": inference["loaded"],
                "reason": inference["reason"],
                "llama_server_available": llama["available"],
                "gpu": gpu,
            },
        }

    @router.get("/settings")
    def get_settings() -> dict[str, Any]:
        return {
            "hf_opt_in": bool(store.get_setting("hf_opt_in", False)),
            "file_tools_enabled": bool(store.get_setting("file_tools_enabled", False)),
            "vllm_opt_in": bool(store.get_setting("vllm_opt_in", False)),
            "setup_complete": bool(store.get_setting("setup_complete", False)),
        }

    @router.post("/settings")
    def update_settings(payload: SettingsUpdate) -> dict[str, Any]:
        if payload.hf_opt_in is not None:
            store.set_setting("hf_opt_in", payload.hf_opt_in)
        if payload.file_tools_enabled is not None:
            store.set_setting("file_tools_enabled", payload.file_tools_enabled)
        if payload.vllm_opt_in is not None:
            store.set_setting("vllm_opt_in", payload.vllm_opt_in)
        if payload.setup_complete is not None:
            store.set_setting("setup_complete", payload.setup_complete)
        return get_settings()

    @router.get("/scan-roots")
    def list_scan_roots() -> dict[str, Any]:
        return {"roots": store.list_scan_roots()}

    @router.post("/scan-roots")
    def add_scan_root(payload: ScanRootRequest) -> dict[str, Any]:
        path = Path(payload.path).expanduser()
        if not path.is_absolute():
            raise HTTPException(status_code=400, detail="Scan root must be an absolute path")
        store.add_scan_root(str(path))
        return {"roots": store.list_scan_roots()}

    @router.post("/scan")
    def scan() -> dict[str, Any]:
        found = scan_roots(store.list_scan_roots(), store)
        return {"found": found, "total": len(store.list_models())}

    @router.get("/models")
    def list_models() -> list[dict[str, Any]]:
        return store.list_models()

    @router.post("/models/register")
    def register_model(payload: RegisterModelRequest) -> dict[str, Any]:
        path = Path(payload.path).expanduser()
        if not path.is_absolute():
            raise HTTPException(status_code=400, detail="Model path must be absolute")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Model file not found")
        fmt = detect_format(path)
        if fmt is None:
            raise HTTPException(status_code=400, detail="Unsupported model format")
        parent = str(path.resolve().parent)
        if parent not in store.list_scan_roots():
            store.add_scan_root(parent)
        metadata: dict[str, Any] = {}
        if fmt == "gguf":
            metadata = parse_gguf_metadata(path) or {}
        elif fmt == "safetensors":
            metadata = parse_safetensors_metadata(path) or {}
        stat = path.stat()
        record = {
            "path": str(path.resolve()),
            "name": path.name,
            "format": fmt,
            "size_bytes": stat.st_size,
            "modified_at": stat.st_mtime,
            "metadata": metadata,
        }
        store.upsert_model(record)
        return {"model": record, "roots": store.list_scan_roots()}

    @router.get("/fs/browse")
    def browse_filesystem(path: str | None = None) -> dict[str, Any]:
        target = Path(path).expanduser() if path else Path.home()
        if not target.is_absolute():
            raise HTTPException(status_code=400, detail="Browse path must be absolute")
        if not target.exists():
            raise HTTPException(status_code=404, detail="Path not found")
        directory = target if target.is_dir() else target.parent
        entries: list[dict[str, Any]] = []
        try:
            children = sorted(directory.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower()))
        except OSError as error:
            raise HTTPException(status_code=403, detail=str(error)) from error
        for entry in children:
            try:
                stat = entry.stat()
            except OSError:
                continue
            entries.append(
                {
                    "name": entry.name,
                    "path": str(entry.resolve()),
                    "is_dir": entry.is_dir(),
                    "size_bytes": stat.st_size,
                }
            )
        parent = str(directory.parent) if directory.parent != directory else None
        return {"path": str(directory.resolve()), "parent": parent, "entries": entries}

    @router.delete("/models")
    def delete_model(payload: DeleteModelRequest) -> dict[str, Any]:
        model = next(
            (item for item in store.list_models() if item["path"] == payload.path),
            None,
        )
        if model is None:
            raise HTTPException(status_code=404, detail="Model not found in index")
        store.delete_model(payload.path)
        # Index removal only - file stays on disk
        return {"deleted": payload.path, "file_removed": False}

    @router.delete("/models/file")
    def delete_model_file(payload: DeleteModelFileRequest) -> dict[str, Any]:
        if not payload.confirm:
            raise HTTPException(status_code=400, detail="confirm=true required to delete the file")
        try:
            path = file_tools.ensure_within_roots(Path(payload.path), store.list_scan_roots())
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        model = next(
            (item for item in store.list_models() if item["path"] in {payload.path, str(path)}),
            None,
        )
        if not path.exists() or not path.is_file():
            raise HTTPException(status_code=404, detail="Model file not found on disk")
        path.unlink()
        if model is not None:
            store.delete_model(model["path"])
        return {"deleted": str(path), "file_removed": True}

    @router.post("/models/verify")
    def verify_model(payload: VerifyModelRequest) -> dict[str, Any]:
        try:
            path = file_tools.ensure_within_roots(Path(payload.path), store.list_scan_roots())
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Model file not found")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        value = digest.hexdigest()
        store.set_checksum(str(path), "sha256", value)
        return {"path": str(path), "algorithm": "sha256", "sha256": value}

    @router.get("/hub/search")
    def hub_search(query: str, limit: int = 20) -> dict[str, Any]:
        if not bool(store.get_setting("hf_opt_in", False)):
            raise HTTPException(status_code=403, detail="Hugging Face access is disabled")
        response = httpx.get(
            "https://huggingface.co/api/models",
            params={"search": query, "limit": max(1, min(limit, 100))},
            timeout=15.0,
        )
        if response.status_code != 200:
            raise HTTPException(status_code=502, detail="Hugging Face search failed")
        payload = response.json()
        if not isinstance(payload, list):
            raise HTTPException(status_code=502, detail="Unexpected Hugging Face response")
        models = [
            {
                "id": item.get("id", ""),
                "downloads": item.get("downloads", 0),
                "lastModified": item.get("lastModified", ""),
                "pipeline_tag": item.get("pipeline_tag", ""),
            }
            for item in payload
            if isinstance(item, dict) and item.get("id")
        ]
        return {"models": models}

    @router.post("/hub/download")
    def hub_download(payload: HubDownloadRequest) -> dict[str, Any]:
        if not bool(store.get_setting("hf_opt_in", False)):
            raise HTTPException(status_code=403, detail="Hugging Face access is disabled")
        if not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]*\/[A-Za-z0-9][A-Za-z0-9_.-]*",
            payload.repo_id,
        ):
            raise HTTPException(status_code=400, detail="Invalid repository id")
        if not payload.filename or Path(payload.filename).name != payload.filename:
            raise HTTPException(status_code=400, detail="Invalid filename")
        try:
            target = file_tools.ensure_within_roots(
                Path(payload.destination) / payload.filename,
                store.list_scan_roots(),
            )
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        url = f"https://huggingface.co/{payload.repo_id}/resolve/main/{payload.filename}"
        target.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as response:
            if response.status_code != 200:
                raise HTTPException(status_code=502, detail="Hugging Face download failed")
            with target.open("wb") as handle:
                for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                    written += handle.write(chunk)
        return {"path": str(target), "size_bytes": written}

    return router
