"""Resolve bundled resources and user-data paths for source and frozen runs."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import platformdirs

APP_NAME = "model-freedom"
DB_FILENAME = "model-freedom.db"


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
    return source_root() / "data"


def user_data_dir() -> Path:
    override = os.getenv("MODEL_FREEDOM_DATA_DIR")
    if override:
        path = Path(override).expanduser()
    else:
        path = Path(platformdirs.user_data_dir(APP_NAME))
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


def gpu_status() -> dict[str, Any]:
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            output = subprocess.check_output(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                timeout=2,
                text=True,
                stderr=subprocess.STDOUT,
            )
            name = output.strip().splitlines()[0] if output.strip() else "NVIDIA GPU"
            return {"available": True, "name": name, "detail": name}
        except (OSError, subprocess.SubprocessError) as error:
            return {"available": False, "name": None, "detail": f"nvidia-smi failed: {error}"}
    drm = Path("/dev/dri")
    if drm.is_dir() and any(drm.iterdir()):
        return {"available": True, "name": "DRM GPU", "detail": "/dev/dri is present"}
    return {"available": False, "name": None, "detail": "No GPU detected"}


def llama_server_status() -> dict[str, Any]:
    path = shutil.which("llama-server")
    return {
        "available": path is not None,
        "path": path,
        "detail": path or "llama-server is not on PATH",
    }
