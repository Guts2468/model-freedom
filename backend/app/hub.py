"""Hugging Face hub helpers: catalog, variants, fit hints, and download jobs."""
from __future__ import annotations

import json
import re
import threading
import uuid
from pathlib import Path
from typing import Any, Callable

import httpx

from app.discovery import parse_quantization_from_name
from app.resources import device_status

REPO_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\/[A-Za-z0-9][A-Za-z0-9_.-]*")
MAX_DOWNLOAD_BYTES = 1024 * 1024 * 1024 * 1024  # 1 TiB sanity cap
CATALOG_PATH = Path(__file__).resolve().parent / "data" / "recommended_models.json"


def validate_repo_id(repo_id: str) -> str:
    if not REPO_ID_RE.fullmatch(repo_id):
        raise ValueError("Invalid repository id")
    return repo_id


def load_recommended_catalog() -> list[dict[str, Any]]:
    payload = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        return []
    models = []
    for item in payload:
        if isinstance(item, dict) and item.get("repo_id"):
            models.append(
                {
                    "repo_id": item["repo_id"],
                    "display_name": item.get("display_name") or item["repo_id"],
                    "description": item.get("description") or "",
                    "param_size": item.get("param_size") or "",
                }
            )
    return models


def classify_fit(size_bytes: int, device: dict[str, Any] | None = None) -> str:
    info = device if device is not None else device_status()
    vram = info.get("vram") or {}
    use_vram = vram.get("available")
    memory = vram if use_vram else (info.get("ram") or {})
    budget = memory.get("free_bytes" if use_vram else "available_bytes")
    total = memory.get("total_bytes")
    # Capacity alone cannot tell us how much memory is currently available.
    if type(budget) is not int or budget < 0 or size_bytes <= 0:
        return "unknown"
    if total is not None and (type(total) is not int or total <= 0 or budget > total):
        return "unknown"
    if size_bytes * 10 <= budget * 7:
        return "fits"
    if size_bytes * 10 <= budget * 9:
        return "tight"
    return "too-large"


def parse_variants(payload: dict[str, Any], device: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    siblings = payload.get("siblings") or payload.get("gguf") or []
    variants: list[dict[str, Any]] = []
    if not isinstance(siblings, list):
        return variants
    for item in siblings:
        if not isinstance(item, dict):
            continue
        filename = str(item.get("rfilename") or item.get("filename") or "")
        if not filename.lower().endswith(".gguf"):
            continue
        relative = Path(filename)
        if relative.is_absolute() or ".." in relative.parts:
            continue
        size = item.get("size")
        if size is None and isinstance(item.get("lfs"), dict):
            size = item["lfs"].get("size")
        try:
            size_bytes = int(size or 0)
        except (TypeError, ValueError):
            size_bytes = 0
        variants.append(
            {
                "filename": filename,
                "size_bytes": size_bytes,
                "quantization": parse_quantization_from_name(filename),
                "fit": classify_fit(size_bytes, device),
            }
        )
    variants.sort(key=lambda row: (row["size_bytes"], row["filename"]))
    return variants


def fetch_repo_variants(repo_id: str, getter: Callable[..., Any] | None = None) -> dict[str, Any]:
    validate_repo_id(repo_id)
    http_get = getter or httpx.get
    response = http_get(
        f"https://huggingface.co/api/models/{repo_id}",
        params={"blobs": "true"},
        timeout=15.0,
    )
    status_code = getattr(response, "status_code", 0)
    if status_code != 200:
        raise RuntimeError("Hugging Face model lookup failed")
    payload = response.json()
    if not isinstance(payload, dict):
        raise RuntimeError("Unexpected Hugging Face response")
    device = device_status()
    return {
        "repo_id": repo_id,
        "variants": parse_variants(payload, device),
        "device": device,
    }


class DownloadManager:
    def __init__(self) -> None:
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def snapshot(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def start(
        self,
        *,
        repo_id: str,
        filename: str,
        target: Path,
        stream_factory: Callable[..., Any] | None = None,
        on_complete: Callable[[Path], None] | None = None,
    ) -> dict[str, Any]:
        resolved_target = str(target)
        with self._lock:
            for existing in self._jobs.values():
                if existing.get("path") == resolved_target and existing.get("status") in {"queued", "running"}:
                    raise RuntimeError("A download for this file is already running")
        job_id = uuid.uuid4().hex
        job = {
            "job_id": job_id,
            "status": "queued",
            "repo_id": repo_id,
            "filename": filename,
            "path": str(target),
            "bytes_downloaded": 0,
            "total_bytes": None,
            "error": None,
            "cancel_requested": False,
        }
        with self._lock:
            self._jobs[job_id] = job
        thread = threading.Thread(
            target=self._run,
            args=(job_id, repo_id, filename, target, stream_factory, on_complete),
            daemon=True,
        )
        thread.start()
        return self.snapshot(job_id) or job

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job["status"] in {"complete", "error", "cancelled"}:
                return dict(job)
            job["cancel_requested"] = True
            job["status"] = "cancelled"
            return dict(job)

    def _update(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.update(fields)

    def _run(
        self,
        job_id: str,
        repo_id: str,
        filename: str,
        target: Path,
        stream_factory: Callable[..., Any] | None,
        on_complete: Callable[[Path], None] | None,
    ) -> None:
        part = target.with_name(f"{target.name}.{job_id}.part")
        self._update(job_id, status="running")
        opener = stream_factory or httpx.stream
        url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
        written = 0
        total_bytes = None
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with opener("GET", url, follow_redirects=True, timeout=60.0) as response:
                status_code = getattr(response, "status_code", 0)
                if status_code != 200:
                    raise RuntimeError("Hugging Face download failed")
                headers = getattr(response, "headers", {}) or {}
                total = headers.get("content-length") or headers.get("Content-Length")
                total_bytes = int(total) if total and str(total).isdigit() else None
                if total_bytes is not None and total_bytes > MAX_DOWNLOAD_BYTES:
                    raise RuntimeError("Download exceeds the maximum allowed size")
                self._update(job_id, total_bytes=total_bytes)
                with part.open("wb") as handle:
                    for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                        snapshot = self.snapshot(job_id) or {}
                        if snapshot.get("cancel_requested"):
                            raise InterruptedError("cancelled")
                        written += handle.write(chunk)
                        if written > MAX_DOWNLOAD_BYTES:
                            raise RuntimeError("Download exceeds the maximum allowed size")
                        self._update(job_id, bytes_downloaded=written, status="running")
            snapshot = self.snapshot(job_id) or {}
            if snapshot.get("cancel_requested"):
                raise InterruptedError("cancelled")
            if written <= 0:
                raise RuntimeError("Downloaded file was empty")
            snapshot = self.snapshot(job_id) or {}
            if snapshot.get("cancel_requested"):
                raise InterruptedError("cancelled")
            part.replace(target)
            snapshot = self.snapshot(job_id) or {}
            if snapshot.get("cancel_requested"):
                if target.exists():
                    target.unlink()
                raise InterruptedError("cancelled")
            if on_complete is not None:
                on_complete(target)
            current = self.snapshot(job_id) or {}
            if current.get("status") == "cancelled" or current.get("cancel_requested"):
                raise InterruptedError("cancelled")
            self._update(
                job_id,
                status="complete",
                bytes_downloaded=written,
                total_bytes=total_bytes or written,
                path=str(target),
            )
        except InterruptedError:
            if part.exists():
                part.unlink()
            self._update(job_id, status="cancelled", error=None, bytes_downloaded=written)
        except Exception as error:  # noqa: BLE001 - job status must capture any failure
            if part.exists():
                part.unlink()
            current = self.snapshot(job_id) or {}
            if current.get("cancel_requested"):
                self._update(job_id, status="cancelled", error=None)
            else:
                self._update(job_id, status="error", error=str(error), bytes_downloaded=written)
