import os
import re
import stat
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, field_validator

from app import file_tools
from app.discovery import (
    detect_format,
    index_model_file,
    model_load_roots,
    parse_gguf_metadata,
    parse_safetensors_metadata,
    prepare_auto_discovery,
    scan_roots,
)
from app.hub import (
    DownloadManager,
    classify_fit,
    fetch_repo_variants,
    load_recommended_catalog,
    validate_expected_sha256,
    validate_repo_id,
)
from app.memory_estimate_api import MemoryEstimateRequestError, estimate_discovered_model
from app.model_integrity import file_signature, hash_model_file
from app.resources import (
    DeviceStatusCache,
    device_status,
    disk_free_bytes,
    llama_server_status,
    managed_models_dir,
    vram_status,
)
from app.store import Store


class ScanRootRequest(BaseModel):
    path: str


_ADVISORY_CACHE_TYPES = {
    "f32",
    "fp32",
    "f16",
    "fp16",
    "bf16",
    "q4_0",
    "q4_1",
    "q5_0",
    "q5_1",
    "q8_0",
}
_MAX_SAFE_INTEGER = 2**53 - 1
_ADVISORY_SETTING_KEYS = (
    "memory_estimate_cache_type_k",
    "memory_estimate_cache_type_v",
    "memory_estimate_runtime_overhead_bytes",
    "memory_estimate_reserve_bytes",
)
_BOOLEAN_SETTING_DEFAULTS = {
    "hf_opt_in": False,
    "file_tools_enabled": False,
    "vllm_opt_in": False,
    "setup_complete": False,
    "skill_router_enabled": True,
}
_SETTING_KEYS = (*_BOOLEAN_SETTING_DEFAULTS, *_ADVISORY_SETTING_KEYS)


def _settings_response(values: dict[str, Any]) -> dict[str, Any]:
    response: dict[str, Any] = {}
    for key, default in _BOOLEAN_SETTING_DEFAULTS.items():
        response[key] = bool(values.get(key, default))
    for key in _ADVISORY_SETTING_KEYS:
        response[key] = values.get(key)
    return response


class SettingsUpdate(BaseModel):
    hf_opt_in: bool | None = None
    file_tools_enabled: bool | None = None
    vllm_opt_in: bool | None = None
    setup_complete: bool | None = None
    skill_router_enabled: bool | None = None
    memory_estimate_cache_type_k: str | None = None
    memory_estimate_cache_type_v: str | None = None
    memory_estimate_runtime_overhead_bytes: int | None = None
    memory_estimate_reserve_bytes: int | None = None

    @field_validator(
        "memory_estimate_cache_type_k",
        "memory_estimate_cache_type_v",
        mode="before",
    )
    @classmethod
    def validate_advisory_cache_type(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("cache type must be a supported format string")
        kind = value.strip().lower()
        if kind not in _ADVISORY_CACHE_TYPES:
            raise ValueError(f"unsupported cache format: {value}")
        return kind

    @field_validator(
        "memory_estimate_runtime_overhead_bytes",
        "memory_estimate_reserve_bytes",
        mode="before",
    )
    @classmethod
    def validate_advisory_byte_count(cls, value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("byte count must be a nonnegative integer")
        if value < 0 or value > _MAX_SAFE_INTEGER:
            raise ValueError("byte count must be a nonnegative integer within MAX_SAFE_INTEGER")
        return value


class DeleteModelRequest(BaseModel):
    path: str


class DeleteModelFileRequest(BaseModel):
    path: str
    confirm: bool = False


class VerifyModelRequest(BaseModel):
    path: str


class RegisterModelRequest(BaseModel):
    path: str


class MemoryEstimateRequest(BaseModel):
    model_path: str
    n_ctx: int | None = None
    n_gpu_layers: int | None = None


_SHARD_GGUF = re.compile(
    r"^(?P<basename>.+)-(?P<part>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE
)
_MAX_SPLIT_PARTS = 1000
_MAX_FOLDER_SCAN_ENTRIES = 10_000
_MAX_FOLDER_SCAN_DEPTH = 4


def is_split_gguf_name(name: str) -> bool:
    match = _SHARD_GGUF.fullmatch(name)
    if match is None:
        return False
    part = int(match.group("part"))
    total = int(match.group("total"))
    return not (part == 1 and total == 1)


def _iter_folder_files(folder: Path) -> list[Path]:
    """Walk a model folder without following symlinks, within fixed bounds."""
    found: list[Path] = []
    pending = [(folder, 0)]
    remaining = _MAX_FOLDER_SCAN_ENTRIES
    while pending:
        current, depth = pending.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    remaining -= 1
                    if remaining < 0:
                        raise ValueError("Model folder exceeds the bounded scan limit")
                    if entry.is_dir(follow_symlinks=False):
                        if depth < _MAX_FOLDER_SCAN_DEPTH:
                            pending.append((Path(entry.path), depth + 1))
                    elif entry.is_file(follow_symlinks=False):
                        found.append(Path(entry.path))
        except OSError as error:
            raise ValueError(f"Cannot read model folder: {current}") from error
    found.sort()
    return found


def _is_gguf_helper(name: str) -> bool:
    lowered = name.lower()
    return (
        lowered.startswith("mmproj")
        or lowered.startswith("mtp-")
        or bool(re.search(r"(?:^|[._ -])(?:lora|adapter)(?:[._ -]|$)", lowered))
        or lowered.endswith(".part")
    )


def _validate_split_families(families: dict[tuple[Path, str], dict[str, Any]]) -> None:
    for (parent, basename), family in families.items():
        total = family["total"]
        parts = family["parts"]
        if len(parts) != total or min(parts) != 1 or max(parts) != total:
            raise ValueError(
                f"Incomplete split GGUF set for {basename} in {parent}: "
                f"expected parts 1..{total}, found {sorted(parts)}"
            )


def resolve_model_folder(folder: Path) -> Path:
    """Resolve a model folder to the GGUF file llama-server should load.

    Picks the single loadable GGUF (first shard of a validated split set).
    Raises a ValueError with an actionable message when a split set is
    incomplete/inconsistent, the folder has several models, only safetensors,
    or nothing usable.
    """
    files = _iter_folder_files(folder)
    candidates: list[Path] = []
    families: dict[tuple[Path, str], dict[str, Any]] = {}
    for path in files:
        if path.suffix.lower() != ".gguf" or not path.is_file():
            continue
        if _is_gguf_helper(path.name):
            continue
        match = _SHARD_GGUF.fullmatch(path.name)
        if match is None:
            candidates.append(path)
            continue
        total = int(match.group("total"))
        part = int(match.group("part"))
        if not 1 <= total <= _MAX_SPLIT_PARTS or not 1 <= part <= total:
            raise ValueError(f"Invalid split GGUF part number in {path.name}")
        key = (path.parent.resolve(), match.group("basename"))
        family = families.get(key)
        if family is None:
            family = {"total": total, "parts": {}}
            families[key] = family
        elif family["total"] != total:
            raise ValueError(
                f"Inconsistent split GGUF total in {path.parent}: "
                f"{match.group('basename')} declares {total} and {family['total']} parts"
            )
        if part in family["parts"]:
            raise ValueError(f"Duplicate split GGUF part {part} in {path.parent}: {path.name}")
        family["parts"][part] = path
    _validate_split_families(families)
    for family in families.values():
        candidates.append(family["parts"][1])  # llama-server loads split sets from the first shard
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        names = ", ".join(item.name for item in candidates[:6])
        more = f" (+{len(candidates) - 6} more)" if len(candidates) > 6 else ""
        raise ValueError(
            f"Folder contains {len(candidates)} GGUF models: {names}{more}. "
            "Pick a specific file, or point at a folder with one model."
        )
    if any(item.suffix.lower() == ".safetensors" for item in files):
        raise ValueError(
            "This folder is a Hugging Face safetensors model. llama-server only serves GGUF files; "
            "convert it first with llama.cpp's convert_hf_to_gguf.py, then load the resulting .gguf."
        )
    raise ValueError("No loadable GGUF model file found in that folder")


class HubDownloadRequest(BaseModel):
    repo_id: str
    filename: str
    destination: str | None = None
    expected_sha256: str | None = None

    @field_validator("expected_sha256", mode="before")
    @classmethod
    def _validate_expected_sha256(cls, value: Any) -> str | None:
        return validate_expected_sha256(value)


class VerifiedHubDownloadRequest(HubDownloadRequest):
    expected_sha256: str


def _distinct_scan_roots(paths: list[str]) -> list[str]:
    """Resolve aliases before removing directories covered by a recursive parent."""
    roots: dict[Path, None] = {}
    for path in paths:
        try:
            root = Path(path).expanduser().resolve(strict=True)
            if root.is_dir():
                roots[root] = None
        except (OSError, RuntimeError, ValueError):
            continue
    return [str(root) for root in roots if not any(parent in roots for parent in root.parents)]


def create_core_router(store: Store) -> APIRouter:
    router = APIRouter(prefix="/api")
    device_cache = DeviceStatusCache()

    def model_file_roots() -> list[str]:
        return model_load_roots(
            store.list_scan_roots(),
            list(store.get_setting("auto_model_dirs", []) or []),
        )

    @router.get("/health")
    def health(request: Request) -> dict[str, Any]:
        inference = request.app.state.inference.status()
        roots = store.list_scan_roots()
        models = store.list_models()
        database_path = Path(request.app.state.database_path)
        llama = llama_server_status()
        device = device_status()
        gpu = device["gpu"]
        ram = device["ram"]
        vram = device["vram"]
        auto_dirs = list(store.get_setting("auto_model_dirs", []) or [])
        managed = str(managed_models_dir(database_path))
        return {
            "status": "ok",
            "local_only": True,
            "database": "ok",
            "telemetry": False,
            "database_path": str(store.path),
            "data_dir": str(database_path.parent),
            "scan_roots": roots,
            "auto_model_dirs": auto_dirs,
            "managed_models_dir": managed,
            "model_count": len(models),
            "setup_complete": bool(store.get_setting("setup_complete", False)),
            "llama_server": llama,
            "gpu": gpu,
            "ram": ram,
            "vram": vram,
            "inference": {
                "backend_available": inference["backend_available"],
                "loaded": inference["loaded"],
                "reason": inference["reason"],
                "llama_server_available": llama["available"],
                "gpu": gpu,
            },
        }

    @router.get("/device")
    def device() -> dict[str, Any]:
        return device_cache.get(device_status)

    @router.get("/settings")
    def get_settings() -> dict[str, Any]:
        return _settings_response(store.get_settings(_SETTING_KEYS))

    @router.post("/settings")
    def update_settings(payload: SettingsUpdate, request: Request) -> dict[str, Any]:
        # Older panels always sent three switches, even for memory-only edits.
        fields = payload.model_fields_set
        declared = request.headers.get("X-Settings-Fields")
        legacy_form = {"hf_opt_in", "file_tools_enabled", "vllm_opt_in"} <= fields and bool(
            fields.intersection(_ADVISORY_SETTING_KEYS)
        )
        if declared is not None:
            if {key.strip() for key in declared.split(",") if key.strip()} != fields:
                raise HTTPException(status_code=409, detail="Settings fields changed. Please reload and retry.")
        elif legacy_form:
            raise HTTPException(status_code=409, detail="Please reload the app before saving these settings.")
        updates = payload.model_dump(exclude_unset=True, exclude_none=True)
        deletes = [
            key for key in _ADVISORY_SETTING_KEYS
            if key in payload.model_fields_set and getattr(payload, key) is None
        ]
        if not updates and not deletes:
            return get_settings()
        snapshot = store.update_settings(
            updates,
            deletes=deletes,
            snapshot_keys=_SETTING_KEYS,
        )
        return _settings_response(snapshot)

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
    def scan(request: Request) -> dict[str, Any]:
        if store.path == Path(":memory:"):
            managed = str(managed_models_dir(request.app.state.database_path).resolve())
            roots = _distinct_scan_roots([managed, *store.list_scan_roots()])
        else:
            prepare_auto_discovery(store, request.app.state.database_path)
            roots = store.list_scan_roots()
        found = scan_roots(roots, store)
        # Drop records whose files disappeared so stale paths do not linger in
        # the model picker.
        removed = 0
        for model in store.list_models():
            if not Path(str(model["path"])).exists():
                store.delete_model(str(model["path"]))
                removed += 1
        return {"found": found, "removed": removed, "total": len(store.list_models())}

    @router.get("/models")
    def list_models() -> list[dict[str, Any]]:
        device: dict[str, Any] | None = None
        models = store.list_models()
        checksums = store.model_checksums()
        roots = []
        for root in model_file_roots():
            try:
                roots.append(Path(root).expanduser().resolve())
            except (OSError, RuntimeError, ValueError):
                continue
        for model in models:
            path = Path(model["path"])
            model.update(exists=False, inventory_status="unavailable", current_size_bytes=None,
                         sha256=None, duplicate_count=0, fit="unknown")
            try:
                # HF snapshot entries may be links to blobs inside the cache.
                resolved = path.resolve()
                if not any(resolved.is_relative_to(root) for root in roots):
                    continue
                info = resolved.lstat()
            except FileNotFoundError:
                model["inventory_status"] = "missing"
                continue
            except (OSError, RuntimeError, ValueError):
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            model.update(exists=True, current_size_bytes=info.st_size)
            if info.st_size != model["size_bytes"] or info.st_mtime != model["modified_at"]:
                model["inventory_status"] = "changed"
                continue
            cached = checksums.get(str(resolved))
            if cached and cached[1] and cached[1] != file_signature(info):
                model["inventory_status"] = "changed"
                continue
            model["inventory_status"] = "present"
            if cached and cached[1] == file_signature(info) and re.fullmatch(r"[0-9a-f]{64}", cached[0]):
                model["sha256"] = cached[0]
            metadata = model.get("metadata") or {}
            if not is_split_gguf_name(path.name) and metadata.get("split.count", 1) == 1:
                if device is None:
                    device = device_status()
                model["fit"] = classify_fit(info.st_size, device)
        counts = Counter(row["sha256"] for row in models if row["sha256"])
        for model in models:
            if model["sha256"]:
                model["duplicate_count"] = counts[model["sha256"]] - 1
        return models

    @router.post("/models/memory-estimate")
    def memory_estimate(payload: MemoryEstimateRequest, request: Request) -> dict[str, Any]:
        try:
            return estimate_discovered_model(
                store,
                request.app.state.inference,
                model_path=payload.model_path,
                n_ctx=payload.n_ctx,
                n_gpu_layers=payload.n_gpu_layers,
            )
        except MemoryEstimateRequestError as error:
            raise HTTPException(status_code=error.status_code, detail=str(error)) from error

    @router.post("/models/register")
    def register_model(payload: RegisterModelRequest) -> dict[str, Any]:
        path = Path(payload.path).expanduser()
        if not path.is_absolute():
            raise HTTPException(status_code=400, detail="Model path must be absolute")
        if path.is_dir():
            try:
                path = resolve_model_folder(path)
            except ValueError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Model file not found")
        fmt = detect_format(path)
        if fmt is None:
            raise HTTPException(status_code=400, detail="Unsupported model format")
        parent = str(path.expanduser().resolve().parent)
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
            path = file_tools.ensure_within_roots(Path(payload.path), model_file_roots())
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
            path = file_tools.ensure_within_roots(Path(payload.path), model_file_roots())
        except (ValueError, OSError, RuntimeError) as error:
            raise HTTPException(status_code=400, detail="Invalid model path or outside configured roots") from error
        try:
            value, signature = hash_model_file(path)
        except FileNotFoundError as error:
            raise HTTPException(status_code=404, detail="Model file not found") from error
        except ValueError as error:
            raise HTTPException(status_code=409, detail="Model changed or is not a regular file. Refresh and retry.") from error
        except OSError as error:
            raise HTTPException(status_code=400, detail="Cannot read model file") from error
        try:
            store.set_checksum(str(path), "sha256", value, file_signature=signature, require_current=True)
        except (OSError, ValueError) as error:
            raise HTTPException(status_code=409, detail="Model changed before checksum save. Refresh and retry.") from error
        return {"path": str(path), "algorithm": "sha256", "sha256": value}

    def require_hf_opt_in() -> None:
        if not bool(store.get_setting("hf_opt_in", False)):
            raise HTTPException(status_code=403, detail="Hugging Face access is disabled")

    def downloads(request: Request) -> DownloadManager:
        manager = getattr(request.app.state, "downloads", None)
        if manager is None:
            manager = DownloadManager()
            request.app.state.downloads = manager
        return manager

    def resolve_download_target(request: Request, filename: str, destination: str | None) -> Path:
        managed = managed_models_dir(request.app.state.database_path)
        if not destination:
            target = (managed / filename).resolve()
            managed_resolved = managed.resolve()
            if managed_resolved not in target.parents and target != managed_resolved:
                raise HTTPException(status_code=400, detail="Invalid managed download path")
            return target
        dest_root = Path(destination).expanduser()
        if dest_root.resolve() == managed.resolve():
            target = (managed / filename).resolve()
            if managed.resolve() not in target.parents:
                raise HTTPException(status_code=400, detail="Invalid managed download path")
            return target
        try:
            return file_tools.ensure_within_roots(dest_root / filename, store.list_scan_roots())
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @router.get("/hub/recommended")
    def hub_recommended() -> dict[str, Any]:
        return {"models": load_recommended_catalog()}

    @router.get("/hub/search")
    def hub_search(query: str, limit: int = 20) -> dict[str, Any]:
        require_hf_opt_in()
        query = query.strip()
        if not query:
            raise HTTPException(status_code=422, detail="Enter a model name")
        limit = max(1, min(limit, 100))
        try:
            response = httpx.get(
                "https://huggingface.co/api/models",
                params={"search": query, "limit": limit},
                timeout=15.0,
            )
        except httpx.TimeoutException:
            raise HTTPException(status_code=504, detail="Hugging Face search timed out. Try again.") from None
        except httpx.HTTPError:
            raise HTTPException(status_code=502, detail="Could not reach Hugging Face. Try again.") from None
        require_hf_opt_in()
        if response.status_code == 429:
            raise HTTPException(status_code=429, detail="Hugging Face search limit reached. Try again later.")
        if response.status_code != 200:
            raise HTTPException(status_code=502, detail="Hugging Face search failed")
        try:
            payload = response.json()
        except (ValueError, RecursionError):
            raise HTTPException(status_code=502, detail="Invalid Hugging Face response") from None
        if not isinstance(payload, list):
            raise HTTPException(status_code=502, detail="Unexpected Hugging Face response")
        models = []
        seen: set[str] = set()
        for item in payload:
            if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                continue
            repo_id = item["id"].strip()
            if repo_id in seen:
                continue
            try:
                validate_repo_id(repo_id)
            except ValueError:
                continue
            seen.add(repo_id)
            count = item.get("downloads")
            models.append({
                "id": repo_id,
                "downloads": count if type(count) is int and count >= 0 else 0,
                "lastModified": item.get("lastModified") if isinstance(item.get("lastModified"), str) else "",
                "pipeline_tag": item.get("pipeline_tag") if isinstance(item.get("pipeline_tag"), str) else "",
            })
            if len(models) == limit:
                break
        require_hf_opt_in()
        return {"models": models}

    @router.get("/hub/repo/{repo_id:path}/variants")
    def hub_variants(repo_id: str, request: Request) -> dict[str, Any]:
        require_hf_opt_in()
        try:
            validate_repo_id(repo_id)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        try:
            result = fetch_repo_variants(repo_id)
        except RuntimeError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        return {**result, **hub_space(request)}

    @router.get("/hub/space")
    def hub_space(request: Request) -> dict[str, int | None]:
        require_hf_opt_in()
        try:
            directory = managed_models_dir(request.app.state.database_path)
            free, available = downloads(request).space_snapshot(directory, disk_free_bytes)
        except OSError:
            free, available = None, None
        return {
            "managed_free_bytes": free,
            "managed_available_bytes": available,
        }

    @router.post("/hub/download/verified")
    def verified_download(payload: VerifiedHubDownloadRequest, request: Request) -> dict[str, Any]:
        return hub_download(payload, request)

    @router.post("/hub/download")
    def hub_download(payload: HubDownloadRequest, request: Request) -> dict[str, Any]:
        require_hf_opt_in()
        try:
            validate_repo_id(payload.repo_id)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        relative = Path(payload.filename)
        if (
            not payload.filename
            or relative.is_absolute()
            or ".." in relative.parts
            or not payload.filename.lower().endswith(".gguf")
        ):
            raise HTTPException(status_code=400, detail="Invalid filename")
        target = resolve_download_target(request, payload.filename, payload.destination)

        def index_downloaded(path: Path) -> bool:
            return index_model_file(path, store)

        try:
            job = downloads(request).start(
                repo_id=payload.repo_id,
                filename=payload.filename,
                target=target,
                on_complete=index_downloaded,
                expected_sha256=payload.expected_sha256,
            )
        except RuntimeError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        return job

    @router.get("/hub/downloads/{job_id}")
    def hub_download_status(job_id: str, request: Request) -> dict[str, Any]:
        job = downloads(request).snapshot(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Download job not found")
        job.pop("cancel_requested", None)
        return job

    @router.post("/hub/downloads/{job_id}/cancel")
    def hub_download_cancel(job_id: str, request: Request) -> dict[str, Any]:
        job = downloads(request).cancel(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Download job not found")
        job.pop("cancel_requested", None)
        return job

    return router
