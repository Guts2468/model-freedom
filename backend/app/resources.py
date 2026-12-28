"""Resolve bundled resources and user-data paths for source and frozen runs."""
from __future__ import annotations

import copy
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import platformdirs

APP_NAME = "model-freedom"
DB_FILENAME = "model-freedom.db"
OWNED_PID_FILENAME = "owned-inference.pid"
OWNERSHIP_TOKEN_ENV = "MODEL_FREEDOM_OWNERSHIP_TOKEN"


def normalize_ownership_token(raw: str) -> str:
    """Reject unsafe tokens without aliasing distinct owners."""
    if not 1 <= len(raw) <= 64 or not raw.isascii() or any(
        not (ch.isalnum() or ch in "-_") for ch in raw
    ):
        raise ValueError(f"Invalid ownership token for PID record filename: {raw!r}")
    return raw


def ownership_token_from_env() -> str | None:
    raw = os.getenv(OWNERSHIP_TOKEN_ENV, "")
    if not raw:
        return None
    try:
        return normalize_ownership_token(raw)
    except ValueError:
        return None


def owned_pid_filename(ownership_token: str | None = None) -> str:
    """Per-launch PID record basename; independent backends must not share a name."""
    token = ownership_token if ownership_token is not None else ownership_token_from_env()
    if not token:
        return OWNED_PID_FILENAME
    return f"owned-inference.{normalize_ownership_token(token)}.pid"


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"))


def bundle_root() -> Path:
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parents[2]


def source_root() -> Path:
    return Path(__file__).resolve().parents[2]


def frontend_dist() -> Path:
    override = os.getenv("MODEL_FREEDOM_FRONTEND_DIST")
    if override:
        return Path(override).expanduser()
    return bundle_root() / "frontend" / "dist"


def icon_path() -> Path:
    candidates = [
        bundle_root() / "frontend" / "public" / "icon.svg",
        bundle_root() / "icon.svg",
        source_root() / "frontend" / "public" / "icon.svg",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def repo_data_dir() -> Path:
    return (source_root() / "data").resolve()


def user_data_dir_path() -> Path:
    override = os.getenv("MODEL_FREEDOM_DATA_DIR")
    if override:
        return Path(override).expanduser()
    return Path(platformdirs.user_data_dir(APP_NAME))


def user_data_dir() -> Path:
    path = user_data_dir_path()
    path.mkdir(parents=True, exist_ok=True)
    (path / "logs").mkdir(parents=True, exist_ok=True)
    return path


def use_user_data_dir() -> bool:
    if os.getenv("MODEL_FREEDOM_DATA_DIR"):
        return True
    if os.getenv("MODEL_FREEDOM_USE_USER_DATA", "").strip() in {"1", "true", "yes"}:
        return True
    return is_frozen()


def default_db_path() -> Path:
    configured = os.getenv("MODEL_FREEDOM_DB")
    if configured:
        return Path(configured).expanduser()
    if use_user_data_dir():
        return user_data_dir() / DB_FILENAME
    return repo_data_dir() / DB_FILENAME


def legacy_db_candidates() -> list[Path]:
    candidates: list[Path] = []
    override = os.getenv("MODEL_FREEDOM_LEGACY_DB")
    if override:
        candidates.append(Path(override).expanduser())
    candidates.append(repo_data_dir() / DB_FILENAME)
    candidates.append(Path.cwd() / "data" / DB_FILENAME)
    if is_frozen():
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "data" / DB_FILENAME)
        candidates.append(exe_dir.parent / "data" / DB_FILENAME)
        candidates.append(exe_dir.parent.parent / "data" / DB_FILENAME)
    unique: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.expanduser()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(resolved)
    return unique


def migrate_legacy_db(destination: Path) -> bool:
    """Copy repo data/model-freedom.db into the user-data DB when the latter is absent."""
    if destination.exists():
        return False
    if os.getenv("MODEL_FREEDOM_DB"):
        return False
    destination_resolved = destination.expanduser().resolve()
    for legacy in legacy_db_candidates():
        if not legacy.is_file():
            continue
        if legacy.resolve() == destination_resolved:
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(legacy, destination)
        return True
    return False


def prepare_database(db_path: str | Path | None = None) -> Path:
    if db_path is not None:
        path = Path(db_path).expanduser()
    else:
        path = default_db_path()
        if use_user_data_dir() and not os.getenv("MODEL_FREEDOM_DB"):
            migrate_legacy_db(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def effective_db_path(
    db_path: str | Path | None = None, *, data_dir: str | Path | None = None
) -> Path:
    """Resolve the backend's effective DB path without creating or migrating it.

    `data_dir` is the backend's working directory / user-data directory; a
    relative MODEL_FREEDOM_DB resolves against it, exactly as the backend sees it.
    """
    if db_path is not None:
        path = Path(db_path).expanduser()
    elif os.getenv("MODEL_FREEDOM_DB"):
        path = Path(os.environ["MODEL_FREEDOM_DB"]).expanduser()
    elif data_dir is not None:
        path = Path(data_dir).expanduser() / DB_FILENAME
    else:
        configured = os.getenv("MODEL_FREEDOM_DB")
        if configured:
            path = Path(configured).expanduser()
        elif use_user_data_dir():
            path = user_data_dir_path() / DB_FILENAME
        else:
            path = repo_data_dir() / DB_FILENAME
    if not path.is_absolute() and data_dir is not None:
        path = Path(data_dir).expanduser() / path
    return path


def owned_inference_pid_file(
    db_path: str | Path | None = None,
    *,
    data_dir: str | Path | None = None,
    ownership_token: str | None = None,
) -> Path:
    """PID record path used by InferenceManager for the effective database."""
    return (
        effective_db_path(db_path, data_dir=data_dir).parent
        / "logs"
        / owned_pid_filename(ownership_token)
    )


def parse_meminfo(text: str) -> dict[str, int | None]:
    values: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, raw = line.split(":", 1)
        parts = raw.strip().split()
        if not parts:
            continue
        try:
            amount = int(parts[0])
        except ValueError:
            continue
        unit = parts[1].lower() if len(parts) > 1 else "kb"
        if unit not in {"kb", "kib", "b"}:
            continue
        multiplier = 1 if unit == "b" else 1024
        values[key.strip()] = amount * multiplier
    total = values.get("MemTotal")
    available = values.get("MemAvailable", values.get("MemFree"))
    return _ram_reading(total, available)


def _ram_reading(total: int | None, available: int | None) -> dict[str, int | None]:
    if total is not None and total <= 0:
        total = None
    if available is not None and available < 0:
        available = None
    if total is not None and available is not None and available > total:
        available = None
    return {"total_bytes": total, "available_bytes": available}


def _unknown_vram(detail: str) -> dict[str, Any]:
    return {
        "available": False,
        "name": None,
        "total_bytes": None,
        "free_bytes": None,
        "detail": detail,
    }


def parse_nvidia_smi_memory(text: str) -> dict[str, Any]:
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    if not isinstance(text, str):
        text = ""
    line = next((item.strip() for item in text.splitlines() if item.strip()), "")
    if not line:
        return _unknown_vram("nvidia-smi returned no GPU rows")
    parts = [part.strip() for part in line.split(",")]
    name = parts[0] if parts else ""
    if len(parts) != 3 or not name:
        return _unknown_vram("nvidia-smi returned malformed GPU data")
    total_bytes = _mib_to_bytes(parts[1])
    free_bytes = _mib_to_bytes(parts[2])
    if total_bytes is not None and total_bytes <= 0:
        total_bytes = None
    if total_bytes is not None and free_bytes is not None and free_bytes > total_bytes:
        free_bytes = None
    return {
        "available": True,
        "name": name,
        "total_bytes": total_bytes,
        "free_bytes": free_bytes,
        "detail": name,
    }


def _mib_to_bytes(raw: str) -> int | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().lower()
    if cleaned.endswith("mib"):
        cleaned = cleaned[:-3].strip()
    elif cleaned.endswith("mb"):
        cleaned = cleaned[:-2].strip()
    if not cleaned or cleaned in {"n/a", "[n/a]", "unknown", "[unknown]"}:
        return None
    try:
        value = float(cleaned)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    size = value * 1024 * 1024
    return int(size) if math.isfinite(size) else None


def ram_status() -> dict[str, int | None]:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            return parse_meminfo(meminfo.read_text(encoding="utf-8"))
        except OSError:
            pass
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        total_pages = os.sysconf("SC_PHYS_PAGES")
        avail_pages = os.sysconf("SC_AVPHYS_PAGES")
        if page_size <= 0:
            return _ram_reading(None, None)
        return _ram_reading(page_size * total_pages, page_size * avail_pages)
    except (ValueError, OSError, AttributeError):
        return {"total_bytes": None, "available_bytes": None}


def _probe_nvidia_smi() -> dict[str, Any]:
    try:
        nvidia_smi = shutil.which("nvidia-smi")
    except OSError as error:
        return _unknown_vram(f"nvidia-smi probe failed: {error}")
    if not nvidia_smi:
        return _unknown_vram("nvidia-smi is not available")
    try:
        output = subprocess.check_output(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            timeout=2,
            text=True,
            stderr=subprocess.STDOUT,
        )
    except subprocess.TimeoutExpired:
        return _unknown_vram("nvidia-smi timed out")
    except (OSError, subprocess.SubprocessError, UnicodeError) as error:
        return _unknown_vram(f"nvidia-smi failed: {error}")
    return parse_nvidia_smi_memory(output)


def vram_status() -> dict[str, Any]:
    return _probe_nvidia_smi()


def _drm_present() -> bool:
    drm = Path("/dev/dri")
    try:
        return drm.is_dir() and any(drm.iterdir())
    except OSError:
        return False


def _gpu_from_vram(vram: dict[str, Any]) -> dict[str, Any]:
    if vram.get("available"):
        name = vram.get("name") or "NVIDIA GPU"
        return {
            "available": True,
            "name": name,
            "detail": name,
            "memory_total_bytes": vram.get("total_bytes"),
            "memory_free_bytes": vram.get("free_bytes"),
        }
    if _drm_present():
        return {
            "available": True,
            "name": "DRM GPU",
            "detail": "/dev/dri is present",
            "memory_total_bytes": None,
            "memory_free_bytes": None,
        }
    return {
        "available": False,
        "name": None,
        "detail": vram.get("detail") or "No GPU detected",
        "memory_total_bytes": None,
        "memory_free_bytes": None,
    }


def device_status() -> dict[str, Any]:
    vram = vram_status()
    return {
        "ram": ram_status(),
        "vram": vram,
        "gpu": _gpu_from_vram(vram),
    }


def gpu_status() -> dict[str, Any]:
    return _gpu_from_vram(vram_status())


DEVICE_STATUS_CACHE_TTL_SECONDS = 1.0


def _monotonic() -> float:
    return time.monotonic()


class DeviceStatusCache:
    """App-scoped single-flight cache for lightweight device polling."""

    def __init__(self, ttl_seconds: float = DEVICE_STATUS_CACHE_TTL_SECONDS) -> None:
        self._ttl_seconds = max(0.0, min(float(ttl_seconds), 1.0))
        self._lock = threading.Lock()
        self._sample: dict[str, Any] | None = None
        self._sampled_at: float | None = None

    def get(self, loader: Any) -> dict[str, Any]:
        with self._lock:
            now = _monotonic()
            if (
                self._sample is not None
                and self._sampled_at is not None
                and now - self._sampled_at < self._ttl_seconds
            ):
                return copy.deepcopy(self._sample)
            sample = loader()
            self._sampled_at = _monotonic()
            self._sample = copy.deepcopy(sample)
            return copy.deepcopy(sample)


def disk_free_bytes(directory: Path) -> int | None:
    """Read available space on the destination filesystem without reserving it."""
    try:
        free = shutil.disk_usage(directory).free
    except OSError:
        return None
    return free if free >= 0 else None


def managed_models_dir(database_path: str | Path | None = None) -> Path:
    if database_path is not None:
        root = Path(database_path).expanduser().resolve().parent
    elif use_user_data_dir():
        root = user_data_dir()
    else:
        root = repo_data_dir()
    path = root / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def llama_server_status() -> dict[str, Any]:
    path = shutil.which("llama-server")
    return {
        "available": path is not None,
        "path": path,
        "detail": path or "llama-server is not on PATH",
    }
