import ctypes
import os
import signal
import sys
import tempfile
from collections.abc import AsyncIterator
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.discovery import prepare_auto_discovery, scan_roots
from app.hub import DownloadManager
from app.inference import InferenceManager
from app.resources import (
    DB_FILENAME,
    bundle_root,
    default_db_path,
    frontend_dist,
    managed_models_dir,
    ownership_token_from_env,
    prepare_database,
)
from app.routers.adapters import create_adapters_router
from app.routers.agent import create_agent_router
from app.routers.core import create_core_router
from app.routers.context import create_context_router
from app.routers.evals import create_evals_router
from app.routers.files_chat import create_files_chat_router
from app.routers.inference import create_inference_router
from app.routers.profiles import create_profiles_router
from app.routers.runs import create_runs_router
from app.routers.serving import create_serving_router
from app.skills import seed_builtin_skills
from app.store import Store

BUILD_ROOT = bundle_root()
DEFAULT_DB = default_db_path()
FRONTEND_DIST = frontend_dist()


def _resolve_db_path(db_path: str | Path | None) -> Path:
    return prepare_database(db_path)


def _die_with_parent() -> None:
    if sys.platform != "linux":
        return
    if os.getenv("MODEL_FREEDOM_USE_USER_DATA", "").strip() not in {"1", "true", "yes"}:
        return
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except (AttributeError, OSError):
        return


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    with ExitStack() as cleanup:
        resources = getattr(app.state, "_memory_resources", None)
        if resources is not None:
            cleanup.callback(resources.close)
            cleanup.callback(app.state.downloads.shutdown)
        try:
            yield
        finally:
            inference = getattr(app.state, "inference", None)
            if inference is not None:
                shutdown = getattr(inference, "shutdown", None)
                if callable(shutdown):
                    shutdown()
                else:
                    inference.unload()


def create_app(
    db_path: str | Path | None = None,
    serve_frontend: bool | None = None,
) -> FastAPI:
    database_path = _resolve_db_path(db_path)
    if database_path != Path(":memory:"):
        return _build_app(database_path, Store(database_path), serve_frontend)

    with ExitStack() as resources:
        root = resources.enter_context(tempfile.TemporaryDirectory(prefix="model-freedom-memory-"))
        store = Store(database_path)
        resources.callback(lambda: store.close())
        app = _build_app(Path(root) / DB_FILENAME, store, serve_frontend)
        app.state._memory_resources = resources.pop_all()
        return app


def _build_app(database_path: Path, store: Store, serve_frontend: bool | None) -> FastAPI:
    should_serve_frontend = (
        serve_frontend
        if serve_frontend is not None
        else os.getenv("MODEL_FREEDOM_SERVE_FRONTEND", "1") != "0"
    )
    dist_root = frontend_dist()
    _die_with_parent()

    app = FastAPI(
        title="Model Freedom API",
        version="1.0.0",
        description="Local-first model discovery, configuration, and inference API.",
        lifespan=lifespan,
    )
    app.state.store = store
    app.state.database_path = database_path
    skills_dir = database_path.parent / "skills"
    seed_builtin_skills(skills_dir, Path(__file__).resolve().parent / "data" / "skills")
    app.state.skills_dir = skills_dir
    app.state.inference = InferenceManager(
        log_dir=database_path.parent / "logs",
        ownership_token=ownership_token_from_env(),
    )
    app.state.run_cancellations = {}
    app.state.last_bench = None
    app.state.last_refusals = None
    app.state.downloads = DownloadManager()
    if store.path == Path(":memory:"):
        roots = [str(managed_models_dir(database_path).resolve())]
        store.set_setting("auto_model_dirs", roots)
        scan_roots(roots, store)
    else:
        prepare_auto_discovery(store, database_path)

    origins = [
        "http://127.0.0.1:5173",
        "http://localhost:5173",
    ]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(create_core_router(store))
    app.include_router(create_profiles_router(store))
    app.include_router(create_files_chat_router(store))
    app.include_router(create_context_router(store, skills_dir))
    app.include_router(create_agent_router(store, skills_dir))
    app.include_router(create_runs_router())
    app.include_router(create_inference_router())
    app.include_router(create_adapters_router(store))
    app.include_router(create_serving_router(store))
    app.include_router(create_evals_router())

    if should_serve_frontend:
        if (dist_root / "assets").is_dir():
            app.mount("/assets", StaticFiles(directory=dist_root / "assets"), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def frontend_index(full_path: str) -> Any:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API route not found")
            candidate = (dist_root / full_path).resolve()
            dist_resolved = dist_root.resolve()
            if candidate.is_file() and (
                candidate == dist_resolved or dist_resolved in candidate.parents
            ):
                response = FileResponse(candidate)
                response.headers["Cache-Control"] = "no-store, max-age=0"
                return response
            index = dist_root / "index.html"
            if index.is_file():
                # Never cache the HTML shell: it names the hashed JS/CSS bundle,
                # and a stale copy keeps a rebuilt app on old code.
                response = FileResponse(index)
                response.headers["Cache-Control"] = "no-store, max-age=0"
                return response
            raise HTTPException(status_code=404, detail="Frontend build not found")

    return app


app = create_app() if "pytest" not in sys.modules else None
