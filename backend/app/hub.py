"""Hugging Face hub helpers: catalog, variants, fit hints, and download jobs."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
import re
import stat
import tempfile
import threading
import uuid
from weakref import WeakValueDictionary
from pathlib import Path
from typing import Any, Callable

import httpx

from app.discovery import parse_gguf_metadata, parse_quantization_from_name
from app.model_integrity import file_signature, hash_model_file
from app.resources import device_status, disk_free_bytes

# Optional namespace and a 1–96 character name, with no edge dots or hyphens.
REPO_ID_RE = re.compile(r"(?:\b[\w.-]{1,96}\b/)?\b[\w.-]{1,96}\b", re.ASCII)
SHA256_HEX_RE = re.compile(r"[0-9a-fA-F]{64}")
DOWNLOAD_BATCH_BYTES = 1024 * 1024
MAX_DOWNLOAD_BYTES = 1024 * 1024 * 1024 * 1024  # 1 TiB sanity cap
CATALOG_PATH = Path(__file__).resolve().parent / "data" / "recommended_models.json"


def validate_repo_id(repo_id: str) -> str:
    if (
        not REPO_ID_RE.fullmatch(repo_id)
        or ".." in repo_id
        or "--" in repo_id
        or repo_id.endswith(".git")
    ):
        raise ValueError("Invalid repository id")
    return repo_id


def validate_expected_sha256(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not SHA256_HEX_RE.fullmatch(value):
        raise ValueError("expected_sha256 must be exactly 64 hexadecimal characters")
    return value.lower()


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
        self._indexing: set[str] = set()
        # job -> (filesystem, bytes promised but not yet written)
        self._reservations: dict[str, tuple[int, int]] = {}
        self._writing: set[str] = set()
        # Private publication identity per job: (dev, ino, size, mtime_ns, ctime_ns).
        self._published_identities: dict[str, str] = {}
        # Destination paths reserved by active verified_load contexts.
        self._verified_loads: set[str] = set()
        # Monotonic per-device revision bumped on reservation/write changes.
        self._revisions: dict[int, int] = {}
        self._threads: WeakValueDictionary[str, threading.Thread] = WeakValueDictionary()
        self._shutting_down = False

    def _revision_locked(self, dev: int) -> int:
        return self._revisions.get(dev, 0)

    def _bump_revision_locked(self, dev: int) -> None:
        self._revisions[dev] = self._revisions.get(dev, 0) + 1

    def _release_reservation_locked(self, job_id: str) -> None:
        released = self._reservations.pop(job_id, None)
        if released is not None:
            self._bump_revision_locked(released[0])

    def _reserved_bytes_locked(self, dev: int) -> int:
        return sum(n for device, n in self._reservations.values() if device == dev)

    def _writing_on_device_locked(self, dev: int) -> bool:
        for job_id in self._writing:
            reservation = self._reservations.get(job_id)
            if reservation is not None and reservation[0] == dev:
                return True
        return False

    def space_snapshot(
        self, directory: Path, probe: Callable[[Path], int | None] | None = None
    ) -> tuple[int | None, int | None]:
        """Return raw free and unreserved bytes from one filesystem sample."""
        sample = probe or disk_free_bytes
        try:
            dev = directory.stat().st_dev
        except OSError:
            dev = None
        if dev is None:
            rev = None
        else:
            with self._lock:
                rev = self._revision_locked(dev)
        try:
            raw = sample(directory)
        except OSError:
            raw = None
        if type(raw) is not int or raw < 0:
            return None, None
        if dev is None:
            return raw, None
        with self._lock:
            if (
                self._revision_locked(dev) != rev
                or self._writing_on_device_locked(dev)
            ):
                return raw, None
            reserved = self._reserved_bytes_locked(dev)
            return raw, max(0, raw - reserved)

    def _reserve(self, job_id: str, directory: Path, needed: int) -> None:
        dev = directory.stat().st_dev
        with self._lock:
            if self._jobs[job_id]["cancel_requested"]:
                raise InterruptedError("cancelled")
            free = disk_free_bytes(directory)
            reserved = self._reserved_bytes_locked(dev)
            if free is not None and free - reserved < needed:
                raise RuntimeError(
                    f"Insufficient disk space: need {needed} bytes, {max(0, free - reserved)} available"
                )
            previous = self._reservations.get(job_id)
            if previous is not None and previous[0] != dev:
                self._bump_revision_locked(previous[0])
            self._reservations[job_id] = (dev, needed)
            self._bump_revision_locked(dev)

    def _write_chunk(self, job_id: str, handle: Any, chunk: bytes) -> None:
        with self._lock:
            if self._jobs[job_id]["cancel_requested"]:
                raise InterruptedError("cancelled")
            self._writing.add(job_id)
            dev = self._reservations[job_id][0]
            self._bump_revision_locked(dev)
        # Keep credit until the bytes leave the Python buffer. Never hold the
        # manager lock during file writes. The error path releases on failure.
        if handle.write(chunk) != len(chunk):
            raise OSError("Incomplete model write")
        handle.flush()
        with self._lock:
            dev, remaining = self._reservations[job_id]
            if self._jobs[job_id]["cancel_requested"]:
                raise InterruptedError("cancelled")
            self._writing.remove(job_id)
            self._reservations[job_id] = (dev, remaining - len(chunk))
            self._bump_revision_locked(dev)

    @contextmanager
    def verified_load(self, job_id: str, model_path: str):
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise RuntimeError("Unknown download job")
            if job.get("status") != "complete" or not job.get("checksum_verified"):
                raise RuntimeError("Download job is not complete and checksum verified")
            if job.get("path") != model_path:
                raise RuntimeError("Model path does not match the verified download target")
            for pending in self._jobs.values():
                if (
                    pending.get("path") == model_path
                    and pending.get("status") in {"queued", "running"}
                ):
                    raise RuntimeError("A same-target download is still pending")
            expected_identity = self._published_identities.get(job_id)
            if expected_identity is None:
                raise RuntimeError("Published model identity is unavailable")
            try:
                current = os.lstat(model_path)
            except OSError as error:
                raise RuntimeError("Verified model file is missing or inaccessible") from error
            if not stat.S_ISREG(current.st_mode):
                raise RuntimeError("Verified model path is not a regular file")
            if file_signature(current) != expected_identity:
                raise RuntimeError("Verified model file changed after publication")
            if model_path in self._verified_loads:
                raise RuntimeError("A verified load is already in progress")
            self._verified_loads.add(model_path)
        source = Path(model_path)
        try:
            with ExitStack() as stack:
                try:
                    self._reserve(job_id, source.parent, current.st_size)
                    directory = stack.enter_context(
                        tempfile.TemporaryDirectory(dir=source.parent, prefix=".verified-")
                    )
                    snapshot = Path(directory) / "model.gguf.part"
                    with snapshot.open("xb") as output:
                        digest, identity = hash_model_file(
                            source, expected_signature=expected_identity,
                            on_chunk=lambda chunk: self._write_chunk(job_id, output, chunk),
                        )
                    if parse_gguf_metadata(snapshot).get("split.count", 1) != 1:
                        raise RuntimeError("Verified loading requires a single GGUF file")
                except (OSError, ValueError) as error:
                    raise RuntimeError(f"Verified model snapshot failed: {error}") from error
                if identity != expected_identity or digest != job["sha256"]:
                    raise RuntimeError("Model changed while preparing verified load")
                with self._lock:
                    self._release_reservation_locked(job_id)
                yield str(snapshot)
        finally:
            with self._lock:
                self._release_reservation_locked(job_id)
                self._writing.discard(job_id)
                self._verified_loads.discard(model_path)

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
        on_complete: Callable[[Path], bool | None] | None = None,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        expected_sha256 = validate_expected_sha256(expected_sha256)
        resolved_target = str(target)
        with self._lock:
            if self._shutting_down:
                raise RuntimeError("Download manager is shutting down")
            if resolved_target in self._verified_loads:
                raise RuntimeError("Model file is reserved by an active verified load")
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
                "sha256": None,
                "checksum_verified": False,
            }
            self._jobs[job_id] = job
            thread = threading.Thread(
                target=self._run,
                args=(job_id, repo_id, filename, target, stream_factory, on_complete, expected_sha256),
                daemon=True,
            )
            self._threads[job_id] = thread
            initial = dict(job)
            try:
                thread.start()
            except RuntimeError:
                self._jobs.pop(job_id, None)
                self._threads.pop(job_id, None)
                raise
        return initial

    def _cancel_locked(self, job_id: str) -> dict[str, Any] | None:
        job = self._jobs.get(job_id)
        if job is None:
            return None
        if job_id in self._indexing or job["status"] in {"complete", "error", "cancelled"}:
            return dict(job)
        if job_id not in self._writing:
            self._release_reservation_locked(job_id)
        job["cancel_requested"] = True
        job["status"] = "cancelled"
        return dict(job)

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._cancel_locked(job_id)

    def shutdown(self) -> None:
        """Reject new downloads, cancel active jobs, and join workers outside the lock."""
        with self._lock:
            self._shutting_down = True
            for job_id, job in self._jobs.items():
                if job["status"] in {"queued", "running"}:
                    self._cancel_locked(job_id)
            threads = [
                thread
                for thread in self._threads.values()
                if thread is not threading.current_thread()
            ]
        # Workers acquire self._lock while unwinding; never hold it across join.
        for thread in threads:
            thread.join()
        with self._lock:
            self._threads.clear()

    def _download_batches(self, job_id: str, response: Any, total: int | None) -> Iterator[bytes]:
        """Check every network read but reserve, flush and report in bounded batches."""
        pending = bytearray()
        received = 0
        for frame in response.iter_bytes(chunk_size=None):
            if self._is_cancelled(job_id):
                raise InterruptedError("cancelled")
            received += len(frame)
            if received > MAX_DOWNLOAD_BYTES:
                raise RuntimeError("Download exceeds the maximum allowed size")
            if total is not None and received > total:
                raise RuntimeError("Download size does not match Content-Length")
            view = memoryview(frame)
            while view:
                count = min(DOWNLOAD_BATCH_BYTES - len(pending), len(view))
                pending.extend(view[:count])
                view = view[count:]
                if len(pending) == DOWNLOAD_BATCH_BYTES:
                    yield bytes(pending)
                    pending.clear()
        if pending:
            yield bytes(pending)

    def _is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            return job is None or bool(job.get("cancel_requested")) or job.get("status") == "cancelled"

    def _progress(self, job_id: str, **fields: int | None) -> None:
        with self._lock:
            job = self._jobs[job_id]
            if job["status"] == "running":
                job.update(fields)

    def _run(
        self,
        job_id: str,
        repo_id: str,
        filename: str,
        target: Path,
        stream_factory: Callable[..., Any] | None,
        on_complete: Callable[[Path], bool | None] | None,
        expected_sha256: str | None = None,
    ) -> None:
        part = target.with_name(f"{target.name}.{job_id}.part")
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            if job.get("cancel_requested") or job.get("status") == "cancelled":
                return
            job["status"] = "running"
        opener = stream_factory or httpx.stream
        url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
        written = 0
        total_bytes = None
        hasher = hashlib.sha256()
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with opener(
                "GET",
                url,
                follow_redirects=True,
                timeout=60.0,
                headers={"Accept-Encoding": "identity"},
            ) as response:
                status_code = getattr(response, "status_code", 0)
                if status_code != 200:
                    raise RuntimeError("Hugging Face download failed")
                headers = httpx.Headers(getattr(response, "headers", {}) or {})
                if headers.get("content-encoding", "identity").lower() != "identity":
                    raise RuntimeError("Unexpected download encoding")
                length = headers.get("content-length")
                if length is not None:
                    if not re.fullmatch(r"[0-9]+", length.strip()):
                        raise RuntimeError("Malformed Content-Length header")
                    total_bytes = int(length)
                if total_bytes == 0:
                    raise RuntimeError("Downloaded file was empty")
                if total_bytes is not None and total_bytes > MAX_DOWNLOAD_BYTES:
                    raise RuntimeError("Download exceeds the maximum allowed size")
                if total_bytes is not None:
                    self._reserve(job_id, target.parent, total_bytes)
                self._progress(job_id, total_bytes=total_bytes)
                if self._is_cancelled(job_id):
                    raise InterruptedError("cancelled")
                with part.open("wb") as handle:
                    for chunk in self._download_batches(job_id, response, total_bytes):
                        chunk_len = len(chunk)
                        if total_bytes is None:
                            self._reserve(job_id, target.parent, chunk_len)
                        self._write_chunk(job_id, handle, chunk)
                        hasher.update(chunk)
                        written += chunk_len
                        self._progress(job_id, bytes_downloaded=written)
            if self._is_cancelled(job_id):
                raise InterruptedError("cancelled")
            if written <= 0:
                raise RuntimeError("Downloaded file was empty")
            if total_bytes is not None and written != total_bytes:
                raise RuntimeError("Download size does not match Content-Length")
            actual_sha256 = hasher.hexdigest()
            if expected_sha256 is not None and actual_sha256 != expected_sha256:
                raise RuntimeError(
                    f"SHA-256 checksum mismatch: expected {expected_sha256}, got {actual_sha256}"
                )
            checksum_verified = expected_sha256 is not None
            # Cancellation and replacement have one decision point. Keep the
            # destination reserved while indexing, without locking out other jobs.
            with self._lock:
                job = self._jobs[job_id]
                if job["cancel_requested"]:
                    raise InterruptedError("cancelled")
                part.replace(target)
                if checksum_verified:
                    try:
                        published = os.lstat(target)
                    except OSError as error:
                        raise RuntimeError("Cannot identify the published model") from error
                    if not stat.S_ISREG(published.st_mode):
                        raise RuntimeError("Published model is not a regular file")
                    self._published_identities[job_id] = file_signature(published)
                self._indexing.add(job_id)
            indexed = on_complete(target) if on_complete is not None else None
            with self._lock:
                self._indexing.discard(job_id)
                self._writing.discard(job_id)
                self._release_reservation_locked(job_id)
                job.update(
                    indexed=indexed,
                    status="complete",
                    bytes_downloaded=written,
                    total_bytes=written,
                    sha256=actual_sha256,
                    checksum_verified=checksum_verified,
                )
        except Exception as error:
            try:
                part.unlink(missing_ok=True)
            except OSError as cleanup:
                error = RuntimeError(f"{error}. Partial file cleanup failed: {cleanup}")
            with self._lock:
                self._writing.discard(job_id)
                self._release_reservation_locked(job_id)
                self._indexing.discard(job_id)
                job = self._jobs[job_id]
                if not job["cancel_requested"]:
                    job.update(status="error", error=str(error), bytes_downloaded=written)
