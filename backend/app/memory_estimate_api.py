"""Read-only GPU memory estimate for a discovered local GGUF.

The HTTP layer supplies a model path plus requested n_ctx / n_gpu_layers.
Runtime cache types, overhead, reserve, and free VRAM are traced from loaded
launch flags, optional store settings, and vram_status(). Missing values stay
unknown; this module never writes settings, scan results, or model state.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from app import file_tools
from app.discovery import model_load_roots, parse_gguf_metadata
from app.gguf_geometry import estimate_from_gguf_metadata
from app.memory_estimate import estimate_gpu_memory
from app import resources
from app.store import Store

SETTING_CACHE_TYPE_K = "memory_estimate_cache_type_k"
SETTING_CACHE_TYPE_V = "memory_estimate_cache_type_v"
SETTING_RUNTIME_OVERHEAD = "memory_estimate_runtime_overhead_bytes"
SETTING_RESERVE = "memory_estimate_reserve_bytes"

_CACHE_K_FLAGS = {"--cache-type-k", "-ctk"}
_CACHE_V_FLAGS = {"--cache-type-v", "-ctv"}
_PARALLEL_FLAGS = {"--parallel", "-np"}


class MemoryEstimateRequestError(ValueError):
    """Raised when the path is unauthorized or not a discovered model."""

    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


def estimate_discovered_model(
    store: Store,
    inference: Any,
    *,
    model_path: str | None,
    n_ctx: Any,
    n_gpu_layers: Any,
) -> dict[str, Any]:
    if not isinstance(model_path, str) or not model_path.strip():
        raise MemoryEstimateRequestError("model_path is required", status_code=400)

    roots = model_load_roots(
        store.list_scan_roots(),
        list(store.get_setting("auto_model_dirs", []) or []),
    )
    try:
        confined = file_tools.ensure_within_roots(Path(model_path), roots)
    except ValueError as error:
        raise MemoryEstimateRequestError(str(error), status_code=400) from error

    record = _find_discovered_record(store, model_path, confined)
    if record is None:
        raise MemoryEstimateRequestError(
            "Model is not in discovered model records",
            status_code=404,
        )

    reasons: list[str] = []
    if n_ctx is None:
        reasons.append("n_ctx is missing from the request")
    if n_gpu_layers is None:
        reasons.append("n_gpu_layers is missing from the request")

    if str(record.get("format") or "").lower() != "gguf":
        reasons.append("memory estimates require a discovered GGUF model")
        return _unknown(reasons)

    if not confined.is_file():
        reasons.append("stale model record: discovered file is missing")
        return _unknown(reasons)

    try:
        stat = confined.stat()
    except OSError:
        reasons.append("stale model record: discovered file is unreadable")
        return _unknown(reasons)

    recorded_size = record.get("size_bytes")
    if recorded_size is not None and int(recorded_size) != int(stat.st_size):
        reasons.append("stale model record: file size no longer matches discovery")
        return _unknown(reasons)

    metadata = parse_gguf_metadata(confined)
    if not metadata:
        reasons.append("malformed or unreadable GGUF header")
        return _unknown(reasons)
    shard = re.search(r"-(?P<part>\d{5})-of-(?P<total>\d{5})\.gguf$", confined.name, re.I)
    name_is_split = shard is not None and not (
        int(shard.group("part")) == 1 and int(shard.group("total")) == 1
    )
    if name_is_split or metadata.get("split.count", 1) != 1:
        return _unknown(["Split GGUF estimates require the size of every shard."])
    metadata = dict(metadata)
    metadata["file_size_bytes"] = int(stat.st_size)

    runtime, runtime_reasons = _trace_runtime(
        store,
        inference,
        model_path=str(confined),
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
    )
    reasons.extend(runtime_reasons)
    result = estimate_from_gguf_metadata(metadata, runtime)
    if reasons:
        merged = list(result.get("reasons") or [])
        for reason in reasons:
            if reason not in merged:
                merged.append(reason)
        result["status"] = "unknown"
        result["reasons"] = merged
        result["components"] = {
            **(result.get("components") or {}),
            "estimated_total_bytes": None,
        }
    if getattr(inference, "model_path", None):
        # Free VRAM already excludes the active allocation. A replacement
        # unloads it first, and identical loads can reuse it entirely.
        result["status"] = "unknown"
        result.setdefault("reasons", []).append(
            "A resident model affects free VRAM. Headroom requires an unloaded baseline."
        )
    if result["status"] == "unknown":
        result["advisory_headroom_bytes"] = None
    return _public_result(result, runtime)


def _trace_runtime(
    store: Store,
    inference: Any,
    *,
    model_path: str,
    n_ctx: Any,
    n_gpu_layers: Any,
) -> tuple[dict[str, Any], list[str]]:
    reasons: list[str] = []
    runtime: dict[str, Any] = {
        "adapter_bytes": 0,
        "context_allocation": "shared",
    }
    if n_ctx is not None:
        runtime["allocated_context"] = n_ctx
    if n_gpu_layers is not None:
        runtime["n_gpu_layers"] = n_gpu_layers

    loaded = _loaded_runtime(inference, model_path)
    if loaded.get("adapters"):
        reasons.append(
            "active adapters are present; this estimate covers a single model with no adapters"
        )
        runtime["adapter_bytes"] = None

    settings = store.get_settings(
        (
            SETTING_CACHE_TYPE_K,
            SETTING_CACHE_TYPE_V,
            SETTING_RUNTIME_OVERHEAD,
            SETTING_RESERVE,
        )
    )
    cache_k = _flag_value(loaded.get("launch_flags") or [], _CACHE_K_FLAGS)
    cache_v = _flag_value(loaded.get("launch_flags") or [], _CACHE_V_FLAGS)
    if cache_k is None:
        cache_k = settings.get(SETTING_CACHE_TYPE_K)
        if cache_k is None:
            reasons.append(
                "cache_type_k is unavailable: loaded launch flags have no "
                "--cache-type-k/-ctk and memory_estimate_cache_type_k is unset"
            )
    if cache_v is None:
        cache_v = settings.get(SETTING_CACHE_TYPE_V)
        if cache_v is None:
            reasons.append(
                "cache_type_v is unavailable: loaded launch flags have no "
                "--cache-type-v/-ctv and memory_estimate_cache_type_v is unset"
            )
    if cache_k is not None:
        runtime["cache_type_k"] = cache_k
    if cache_v is not None:
        runtime["cache_type_v"] = cache_v

    overhead = settings.get(SETTING_RUNTIME_OVERHEAD)
    if overhead is None:
        reasons.append(
            "runtime_overhead_bytes is unavailable: "
            "memory_estimate_runtime_overhead_bytes is unset"
        )
    else:
        runtime["runtime_overhead_bytes"] = overhead

    reserve = settings.get(SETTING_RESERVE)
    if reserve is None:
        reasons.append(
            "reserve_bytes is unavailable: memory_estimate_reserve_bytes is unset"
        )
    else:
        runtime["reserve_bytes"] = reserve

    parallel = _flag_value(loaded.get("launch_flags") or [], _PARALLEL_FLAGS)
    if parallel is not None:
        runtime["n_parallel"] = parallel

    vram = resources.vram_status()
    free_bytes = vram.get("free_bytes") if isinstance(vram, dict) else None
    if free_bytes is None:
        detail = ""
        if isinstance(vram, dict) and vram.get("detail"):
            detail = f" ({vram['detail']})"
        reasons.append(f"free VRAM is unavailable{detail}")
    else:
        runtime["free_vram_bytes"] = free_bytes

    runtime["traced"] = {
        "n_ctx": n_ctx,
        "n_gpu_layers": n_gpu_layers,
        "cache_type_k": cache_k,
        "cache_type_v": cache_v,
        "runtime_overhead_bytes": overhead,
        "reserve_bytes": reserve,
        "n_parallel": runtime.get("n_parallel"),
        "free_vram_bytes": free_bytes,
        "adapter_bytes": runtime.get("adapter_bytes"),
    }
    return runtime, reasons


def _loaded_runtime(inference: Any, model_path: str) -> dict[str, Any]:
    loaded_path = getattr(inference, "model_path", None)
    if not loaded_path:
        return {}
    try:
        same = Path(str(loaded_path)).expanduser().resolve() == Path(model_path).resolve()
    except OSError:
        same = str(loaded_path) == model_path
    if not same:
        return {}
    flags: list[str] = []
    signature = getattr(inference, "_load_signature", None)
    if isinstance(signature, str) and signature:
        try:
            payload = json.loads(signature)
        except json.JSONDecodeError:
            payload = {}
        raw_flags = payload.get("launch_flags") if isinstance(payload, dict) else None
        if isinstance(raw_flags, list):
            flags = [str(item) for item in raw_flags]
    adapters = getattr(inference, "adapters", None) or []
    enabled = [
        item
        for item in adapters
        if isinstance(item, dict) and item.get("enabled", True) and item.get("path")
    ]
    return {"launch_flags": flags, "adapters": enabled}


def _flag_value(flags: list[str], names: set[str]) -> str | None:
    index = 0
    while index < len(flags):
        token = flags[index]
        if token in names and index + 1 < len(flags):
            return flags[index + 1]
        for name in names:
            prefix = f"{name}="
            if token.startswith(prefix) and token[len(prefix) :]:
                return token[len(prefix) :]
        index += 1
    return None


def _find_discovered_record(
    store: Store, requested: str, confined: Path
) -> dict[str, Any] | None:
    wanted = {requested, str(Path(requested).expanduser()), str(confined)}
    try:
        wanted.add(str(Path(requested).expanduser().resolve()))
    except OSError:
        pass
    for item in store.list_models():
        record_path = str(item.get("path") or "")
        candidates = {record_path}
        try:
            candidates.add(str(Path(record_path).expanduser().resolve()))
        except OSError:
            pass
        if wanted & candidates:
            return item
    return None


def _unknown(reasons: list[str]) -> dict[str, Any]:
    result = estimate_gpu_memory({})
    result["status"] = "unknown"
    result["reasons"] = reasons
    result["free_vram_bytes"] = None
    result["advisory_headroom_bytes"] = None
    return _public_result(result, {})


def _public_result(result: dict[str, Any], runtime: dict[str, Any]) -> dict[str, Any]:
    components = dict(result.get("components") or {})
    public = {
        "status": result.get("status") or "unknown",
        "reasons": list(result.get("reasons") or []),
        "components": {
            "estimated_total_bytes": components.get("estimated_total_bytes"),
            "kv_cache_bytes": components.get("kv_cache_bytes"),
            "weight_proxy_bytes": components.get("weight_proxy_bytes"),
            "adapter_bytes": components.get("adapter_bytes"),
            "runtime_overhead_bytes": components.get("runtime_overhead_bytes"),
            "reserve_bytes": components.get("reserve_bytes"),
        },
        "free_vram_bytes": result.get("free_vram_bytes"),
        "advisory_headroom_bytes": result.get("advisory_headroom_bytes"),
        "allocated_kv_tokens": result.get("allocated_kv_tokens"),
        "assumptions": list(result.get("assumptions") or []),
        "disclaimer": result.get("disclaimer"),
    }
    traced = runtime.get("traced")
    if isinstance(traced, dict):
        public["traced"] = traced
    return public
