"""Extract dense GGUF geometry from bounded header metadata.

This module does not load tensors or scan model directories. Callers pass a
parsed metadata mapping or a filesystem path. Missing or inconsistent
dimensions are rejected rather than inferred.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from app.discovery import parse_gguf_metadata
from app.memory_estimate import classify_gpu_offload, estimate_gpu_memory

_HYBRID_ARCHITECTURES = frozenset(
    {
        "falcon-h1",
        "falcon_h1",
        "lfm2moe",
        "lfm3",
        "qwen3next",
        "arwkv7",
        "granitehybrid",
        "jamba",
        "lfm2",
        "mamba",
        "mamba2",
        "nemotron_h",
        "plamo2",
        "recurrentgemma",
        "rwkv6",
        "rwkv6qwen2",
        "rwkv7",
    }
)

_SWA_KEY_SUFFIXES = (
    ".attention.sliding_window",
    ".attention.sliding_window_pattern",
    ".attention.key_length_swa",
    ".attention.value_length_swa",
)

# llama.cpp gemma2.cpp sets n_swa = 4096 even when the GGUF key is absent.
_DEFAULT_SWA_ARCHITECTURES = frozenset({"gemma2"})

_GEOMETRY_FIELDS = (
    ("n_layers", "block_count"),
    ("embedding_length", "embedding_length"),
    ("n_heads", "attention.head_count"),
    ("n_kv_heads", "attention.head_count_kv"),
    ("key_length", "attention.key_length"),
    ("value_length", "attention.value_length"),
)


def extract_gguf_geometry(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Return dense geometry from already-parsed GGUF metadata."""
    reasons: list[str] = []
    architecture = _architecture_name(metadata)
    result = _empty_geometry(architecture)

    if architecture is None:
        reasons.append("missing architecture")
        return _unknown(result, reasons)

    if architecture in _HYBRID_ARCHITECTURES or _has_hybrid_keys(metadata, architecture):
        reasons.append("unsupported hybrid or recurrent architecture")

    if architecture in _DEFAULT_SWA_ARCHITECTURES or _has_sliding_window(metadata, architecture):
        reasons.append("unsupported sliding-window layout")

    expert_count = _optional_int(metadata, architecture, "expert_count", reasons)
    expert_used = _optional_int(metadata, architecture, "expert_used_count", reasons)
    result["expert_count"] = expert_count
    result["expert_used_count"] = expert_used
    if expert_count is not None and expert_count > 1:
        reasons.append("unsupported MoE expert_count; estimator covers dense models only")

    parsed: dict[str, int | None] = {}
    for field, suffix in _GEOMETRY_FIELDS:
        parsed[field] = _required_int(metadata, architecture, suffix, field, reasons)
        result[field] = parsed[field]

    n_heads = parsed["n_heads"]
    n_kv_heads = parsed["n_kv_heads"]
    embedding = parsed["embedding_length"]
    key_length = parsed["key_length"]
    value_length = parsed["value_length"]

    if n_heads is not None and n_kv_heads is not None and n_kv_heads > n_heads:
        reasons.append("inconsistent dimensions: n_kv_heads exceeds attention head_count")
    if (
        n_heads is not None
        and n_kv_heads is not None
        and n_kv_heads > 0
        and n_heads % n_kv_heads != 0
    ):
        reasons.append("inconsistent dimensions: head_count is not divisible by n_kv_heads")
    if (
        n_heads is not None
        and embedding is not None
        and n_heads > 0
        and embedding % n_heads != 0
    ):
        reasons.append("inconsistent dimensions: embedding_length is not divisible by head_count")
    if n_heads is not None and embedding is not None and n_heads > 0 and embedding % n_heads == 0:
        implied = embedding // n_heads
        if key_length is not None and key_length != implied:
            reasons.append(
                "inconsistent dimensions: key_length does not match embedding_length / head_count"
            )
        if value_length is not None and value_length != implied:
            reasons.append(
                "inconsistent dimensions: value_length does not match embedding_length / head_count"
            )

    if reasons:
        return _unknown(result, reasons)
    result["status"] = "ok"
    result["reasons"] = []
    return result


def read_gguf_geometry(path: Path) -> dict[str, Any]:
    """Read a GGUF header with the discovery parser and extract geometry."""
    metadata = parse_gguf_metadata(path)
    if not metadata:
        return _unknown(_empty_geometry(None), ["malformed or unreadable GGUF header"])
    geometry = extract_gguf_geometry(metadata)
    try:
        geometry["file_size_bytes"] = path.stat().st_size
    except OSError:
        geometry["file_size_bytes"] = None
        if geometry["status"] == "ok":
            return _unknown(geometry, ["unable to read GGUF file size"])
    return geometry


def estimate_from_gguf_metadata(
    metadata: Mapping[str, Any], runtime: Mapping[str, Any]
) -> dict[str, Any]:
    """Score parsed GGUF metadata with explicit runtime inputs.

    Runtime cache types, overhead, reserve, and free VRAM are never defaulted.
    """
    geometry = extract_gguf_geometry(metadata)
    if geometry["status"] != "ok":
        result = estimate_gpu_memory({})
        result["reasons"] = list(geometry["reasons"])
        result["geometry"] = geometry
        return result

    inputs: dict[str, Any] = {
        "architecture": geometry["architecture"],
        "n_layers": geometry["n_layers"],
        "n_kv_heads": geometry["n_kv_heads"],
        "key_length": geometry["key_length"],
        "value_length": geometry["value_length"],
        "expert_count": geometry["expert_count"],
    }
    file_size = metadata.get("file_size_bytes", metadata.get("size_bytes"))
    if file_size is not None:
        inputs["file_size_bytes"] = file_size

    for key in (
        "allocated_context",
        "cache_type_k",
        "cache_type_v",
        "n_gpu_layers",
        "adapter_bytes",
        "runtime_overhead_bytes",
        "reserve_bytes",
        "free_vram_bytes",
        "free_vram",
        "n_parallel",
        "context_allocation",
        "file_size_bytes",
        "file_size",
    ):
        if key in runtime:
            inputs[key] = runtime[key]

    result = estimate_gpu_memory(inputs)
    result["geometry"] = geometry
    return result


def _architecture_name(metadata: Mapping[str, Any]) -> str | None:
    raw = metadata.get("general.architecture") or metadata.get("architecture")
    if not isinstance(raw, str) or not raw.strip():
        return None
    return raw.strip().lower()


def _empty_geometry(architecture: str | None) -> dict[str, Any]:
    return {
        "status": "unknown",
        "reasons": [],
        "architecture": architecture,
        "n_layers": None,
        "n_heads": None,
        "n_kv_heads": None,
        "key_length": None,
        "value_length": None,
        "embedding_length": None,
        "expert_count": None,
        "expert_used_count": None,
        "file_size_bytes": None,
    }


def _unknown(result: dict[str, Any], reasons: list[str]) -> dict[str, Any]:
    result["status"] = "unknown"
    result["reasons"] = _unique(reasons)
    return result


def _lookup(metadata: Mapping[str, Any], architecture: str, suffix: str) -> Any:
    prefixed = f"{architecture}.{suffix}"
    if prefixed in metadata:
        return metadata.get(prefixed)
    if suffix in metadata:
        return metadata.get(suffix)
    return None


def _required_int(
    metadata: Mapping[str, Any],
    architecture: str,
    suffix: str,
    field: str,
    reasons: list[str],
) -> int | None:
    value = _lookup(metadata, architecture, suffix)
    if value is None:
        reasons.append(f"missing {field}")
        return None
    if isinstance(value, (list, tuple)):
        reasons.append(f"{field} per-layer arrays are unsupported")
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        reasons.append(f"{field} must be an integer >= 1")
        return None
    return value


def _optional_int(
    metadata: Mapping[str, Any],
    architecture: str,
    suffix: str,
    reasons: list[str],
) -> int | None:
    value = _lookup(metadata, architecture, suffix)
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        reasons.append(f"{suffix} per-layer arrays are unsupported")
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        reasons.append(f"{suffix} must be an integer >= 0")
        return None
    return value


def _has_hybrid_keys(metadata: Mapping[str, Any], architecture: str) -> bool:
    prefix = f"{architecture}.ssm."
    return any(str(key).startswith(prefix) or ".ssm." in str(key) for key in metadata)


def _has_sliding_window(metadata: Mapping[str, Any], architecture: str) -> bool:
    for key, value in metadata.items():
        name = str(key)
        if not any(
            name == f"{architecture}{suffix}" or name.endswith(suffix)
            for suffix in _SWA_KEY_SUFFIXES
        ):
            continue
        if value in (None, 0, False, [], ()):
            continue
        return True
    return False


def _unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        ordered.append(item)
    return ordered
