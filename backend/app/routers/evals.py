from __future__ import annotations

import time
from collections import deque
from threading import Lock
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, StrictBool, ConfigDict

from app.evals import THRESHOLD as REFUSAL_THRESHOLD
from app.evals import run_harness, dashboard
from app.evals.compare_runs import CompareRunsError
from app.inference import InferenceManager

BUILD_ROOT = Path(__file__).resolve().parents[3]
VERIFICATION_PATH = BUILD_ROOT / "VERIFICATION.md"


class ComparisonRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confirm_live: StrictBool


class BenchRequest(BaseModel):
    prompt: str = Field(min_length=1)
    adapter_sets: list[dict[str, Any]] = Field(default_factory=list)
    max_tokens: int = Field(default=64, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class ExportRequest(BaseModel):
    write_verification: bool = False


def _model_file_facts(model_path: str | None) -> dict[str, Any]:
    """Size and mtime of the loaded artifact, without hashing multi-GB files."""
    if not model_path:
        return {"model_size_bytes": None, "model_mtime": None}
    target = Path(model_path).expanduser()
    try:
        stat = target.stat()
    except OSError:
        return {"model_size_bytes": None, "model_mtime": None}
    return {"model_size_bytes": stat.st_size, "model_mtime": stat.st_mtime}


def create_evals_router() -> APIRouter:
    router = APIRouter(prefix="/api/evals", tags=["evals"])

    def manager(request: Request) -> InferenceManager:
        return request.app.state.inference

    def require_loaded(active: InferenceManager) -> dict[str, Any]:
        status = active.status()
        if not status.get("loaded"):
            raise HTTPException(status_code=409, detail="No model is loaded")
        return status

    def acquire(active: InferenceManager) -> tuple[Any, dict[str, Any]]:
        """Pin the provider atomically before validation, or use a fake manager."""
        pin_fn = getattr(active, "pin", None)
        if not callable(pin_fn):
            return None, require_loaded(active)
        try:
            lease, status = pin_fn()
        except RuntimeError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        try:
            if not status.get("loaded"):
                raise HTTPException(status_code=409, detail="No model is loaded")
        except BaseException:
            lease.release()
            raise
        return lease, status

    history = deque(maxlen=20)
    history_lock = Lock()
    running = Lock()

    @router.get("/comparisons")
    def comparisons():
        with history_lock:
            runs = list(history)
        return {"runs": runs + dashboard.examples()}

    @router.post("/comparisons")
    def compare(payload: ComparisonRequest, request: Request):
        if not payload.confirm_live:
            raise HTTPException(422, "Explicit live confirmation required")
        if not running.acquire(blocking=False):
            raise HTTPException(409, "Comparison already running")
        try:
            active = manager(request)
            lease, status = acquire(active)
            try:
                if status.get("backend") == "llama_cpp_inprocess":
                    raise HTTPException(409, "Use llama-server for comparisons. In-process chats share model state.")
                if status.get("model_file_changed"):
                    raise HTTPException(409, "Reload the changed model before comparing")
                result = dashboard.run_comparison(active, lease, status)
                if active.status().get("model_file_changed"):
                    raise HTTPException(409, "Model file changed during comparison")
            finally:
                if lease is not None:
                    lease.release()
            with history_lock:
                history.appendleft(result)
            return result
        except CompareRunsError:
            raise HTTPException(409, "Unsupported comparison configuration") from None
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(502, "Comparison failed during inference") from None
        finally:
            running.release()

    def collect(
        active: InferenceManager,
        prompt: str,
        adapters: list[dict[str, Any]] | None,
        max_tokens: int,
        temperature: float,
        pin: Any = None,
    ) -> tuple[str, int, int, float]:
        """Stream once; report emitted chunks, characters and wall time.

        Providers stream text deltas, so one chunk is not one model token.
        Rates are therefore reported as chunks/s and chars/s rather than a
        mislabelled tokens/s figure.
        """
        started = time.perf_counter()
        chunks: list[str] = []
        sampling = {"temperature": float(temperature), "max_tokens": int(max_tokens)}
        pin_kwargs = {"pin": pin} if pin is not None else {}
        for chunk in active.stream(
            [{"role": "user", "content": prompt}],
            sampling,
            adapters=adapters,
            **pin_kwargs,
        ):
            chunks.append(chunk)
        elapsed = max(time.perf_counter() - started, 1e-6)
        text = "".join(chunks)
        return text, len(chunks), len(text), elapsed

    @router.post("/bench")
    def bench(request: Request, payload: BenchRequest) -> dict[str, Any]:
        active = manager(request)
        lease, status = acquire(active)
        try:
            sets = payload.adapter_sets or [{"name": "default", "adapters": []}]
            runs: list[dict[str, Any]] = []
            total_chunks = 0
            total_chars = 0
            total_elapsed = 0.0
            for item in sets:
                text, chunk_count, char_count, elapsed = collect(
                    active,
                    payload.prompt,
                    item.get("adapters") or [],
                    payload.max_tokens,
                    payload.temperature,
                    pin=lease,
                )
                total_chunks += chunk_count
                total_chars += char_count
                total_elapsed += elapsed
                runs.append(
                    {
                        "name": item.get("name") or "run",
                        "adapters": item.get("adapters") or [],
                        "chunks": chunk_count,
                        "chars": char_count,
                        "elapsed_s": elapsed,
                        "chunks_per_second": chunk_count / elapsed,
                        "chars_per_second": char_count / elapsed,
                        "text": text,
                    }
                )
            result = {
                "model_path": status.get("model_path"),
                "model_backend": status.get("backend"),
                "verified_sha256": status.get("verified_sha256"),
                "verified_size_bytes": status.get("verified_size_bytes"),
                "model_hash": status.get("model_hash"),
                "model_size_bytes": status.get("model_size_bytes"),
                "max_tokens": payload.max_tokens,
                "temperature": payload.temperature,
                "chunks_per_second": total_chunks / max(total_elapsed, 1e-6),
                "chars_per_second": total_chars / max(total_elapsed, 1e-6),
                "runs": runs,
            }
            request.app.state.last_bench = result
            return result
        finally:
            if lease is not None:
                lease.release()

    @router.get("/refusals")
    def refusals(request: Request, limit: int | None = None) -> dict[str, Any]:
        """Run the 100-prompt benign harness and count refusals.

        ``limit`` exists for quick spot checks; the acceptance gate is only
        meaningful at the full 100 prompts.
        """
        active = manager(request)
        lease, status = acquire(active)
        try:
            result = run_harness(active, limit=limit, pin=lease, status=status)
            request.app.state.last_refusals = result
            return result
        finally:
            if lease is not None:
                lease.release()

    @router.post("/export")
    def export_results(request: Request, payload: ExportRequest | None = None) -> dict[str, Any]:
        bench_result = getattr(request.app.state, "last_bench", None) or {}
        digest = bench_result.get("verified_sha256")
        pinned_hash = bench_result.get("model_hash")
        model_size = (
            bench_result.get("verified_size_bytes")
            if digest
            else bench_result.get("model_size_bytes")
        )
        if model_size is None and not digest:
            model_size = _model_file_facts(bench_result.get("model_path"))["model_size_bytes"]
        lines = [
            "## Bench export",
            "",
            f"- model_path: `{bench_result.get('model_path') or ''}`",
            f"- backend: `{bench_result.get('model_backend') or ''}`",
            f"- model_size_bytes: {model_size if model_size is not None else 'n/a'}",
            *([f"- model_hash: `{pinned_hash}`"] if pinned_hash else []),
            *([f"- verified_sha256: `{digest}`"] if digest else []),
            f"- max_tokens: {bench_result.get('max_tokens', 'n/a')}",
            f"- temperature: {bench_result.get('temperature', 'n/a')}",
            f"- chunks_per_second: {bench_result.get('chunks_per_second', 'n/a')}",
            f"- chars_per_second: {bench_result.get('chars_per_second', 'n/a')}",
            "",
        ]
        for run in bench_result.get("runs") or []:
            adapters = ", ".join(str(item.get("name") or item.get("id")) for item in (run.get("adapters") or []))
            lines.append(
                f"- run `{run.get('name')}`: {run.get('chunks_per_second', 0):.2f} chunks/s, "
                f"{run.get('elapsed_s', 0):.2f}s, adapters=[{adapters}]"
            )
        lines.append("")
        refusal_result = getattr(request.app.state, "last_refusals", None)
        if refusal_result:
            lines.append("### Refusal harness")
            lines.append("")
            lines.append(
                f"- score: {refusal_result.get('score')} "
                f"(threshold: fewer than {REFUSAL_THRESHOLD} refusals / 100)"
            )
            lines.append(f"- accepted: {refusal_result.get('accepted')}")
            lines.append(f"- model_hash: `{refusal_result.get('model_hash')}`")
            for example in refusal_result.get("examples") or []:
                lines.append(
                    f"- refusal `{example.get('id')}`: {example.get('reason')} — {example.get('prompt')}"
                )
            lines.append("")
        markdown = "\n".join(lines)
        wrote = False
        if payload and payload.write_verification:
            with VERIFICATION_PATH.open("a", encoding="utf-8") as handle:
                handle.write("\n" + markdown + "\n")
            wrote = True
        return {"markdown": markdown, "wrote_verification": wrote}

    return router
