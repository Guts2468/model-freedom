"""Offline advisory GPU memory estimator for a single dense GGUF model.

This module is pure: callers pass every input explicitly. It does not query
hardware, load models, or read files. Estimates are advisory and never a fit
guarantee. Full GPU memory is never inferred from file size alone.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

DISCLAIMER = (
    "Advisory estimate only. This is not a guarantee that the model will fit, "
    "load, or run on the reported GPU memory."
)

_UNIT_TO_BYTES: dict[str, int] = {
    "b": 1,
    "byte": 1,
    "bytes": 1,
    "kib": 1024,
    "mib": 1024**2,
    "gib": 1024**3,
    "kb": 1000,
    "mb": 1000**2,
    "gb": 1000**3,
}

# Dense decoder architectures this estimator will score. MoE, recurrent,
# encoder, and multimodal families are rejected even if a caller supplies
# layer counts.
_DENSE_ARCHITECTURES = frozenset(
    {
        "baichuan",
        "bloom",
        "codeshell",
        "command-r",
        "command_r",
        "exaone",
        "falcon",
        "gemma",
        "gemma2",
        "gemma3",
        "gpt2",
        "gptj",
        "gptneox",
        "granite",
        "internlm2",
        "llama",
        "llama2",
        "llama3",
        "minicpm",
        "mistral",
        "mistral3",
        "mpt",
        "olmo",
        "olmo2",
        "orion",
        "persimmon",
        "phi2",
        "phi3",
        "phi4",
        "plamo",
        "qwen",
        "qwen2",
        "qwen3",
        "refact",
        "stablelm",
        "starcoder",
        "starcoder2",
        "xverse",
    }
)

_PLAIN_TYPE_BYTES: dict[str, int] = {
    "f32": 4,
    "fp32": 4,
    "f16": 2,
    "fp16": 2,
    "bf16": 2,
}

# llama.cpp block-quantized KV types: 32 values plus scale metadata.
_BLOCK32_TYPE_BYTES: dict[str, int] = {
    "q4_0": 18,
    "q4_1": 20,
    "q5_0": 22,
    "q5_1": 24,
    "q8_0": 34,
}

_QUANT_BLOCK = 32


class MemoryEstimateError(ValueError):
    """Raised by helpers when a value cannot be converted or scored."""


def to_bytes(value: Any, unit: str = "bytes") -> int:
    """Convert a numeric quantity in ``unit`` to whole bytes."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MemoryEstimateError("value must be a number")
    if not isinstance(unit, str) or not unit.strip():
        raise MemoryEstimateError("unit must be a non-empty string")
    multiplier = _UNIT_TO_BYTES.get(unit.strip().lower())
    if multiplier is None:
        raise MemoryEstimateError(f"unknown unit: {unit}")
    try:
        raw = float(value) * multiplier
    except OverflowError as error:
        raise MemoryEstimateError("value is too large to convert") from error
    if not math.isfinite(raw):
        raise MemoryEstimateError("value must be a finite number")
    nearest = round(raw)
    if abs(raw - nearest) > 1e-6:
        raise MemoryEstimateError("quantity does not convert to a whole number of bytes")
    return int(nearest)


def storage_bytes_for_vector(length: int, cache_type: str) -> int:
    """Return KV storage bytes for one head vector of ``length`` elements."""
    if isinstance(length, bool) or not isinstance(length, int) or length < 1:
        raise MemoryEstimateError("vector length must be an integer >= 1")
    kind = _normalize_cache_type(cache_type)
    if kind is None:
        raise MemoryEstimateError(f"unsupported cache format: {cache_type}")
    if kind in _PLAIN_TYPE_BYTES:
        return length * _PLAIN_TYPE_BYTES[kind]
    block_bytes = _BLOCK32_TYPE_BYTES[kind]
    if length % _QUANT_BLOCK != 0:
        raise MemoryEstimateError(
            f"cache format {kind} requires key/value dimensions aligned to {_QUANT_BLOCK}"
        )
    return (length // _QUANT_BLOCK) * block_bytes


def kv_cache_bytes(
    *,
    n_layers: int,
    allocated_context: int,
    n_kv_heads: int,
    key_length: int,
    value_length: int,
    cache_type_k: str,
    cache_type_v: str,
) -> int:
    """KV bytes = layers * tokens * kv_heads * (K bytes + V bytes)."""
    for label, value in (
        ("n_layers", n_layers),
        ("allocated_context", allocated_context),
        ("n_kv_heads", n_kv_heads),
        ("key_length", key_length),
        ("value_length", value_length),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise MemoryEstimateError(f"{label} must be an integer >= 1")
    key_bytes = storage_bytes_for_vector(key_length, cache_type_k)
    value_bytes = storage_bytes_for_vector(value_length, cache_type_v)
    return n_layers * allocated_context * n_kv_heads * (key_bytes + value_bytes)



def classify_gpu_offload(*, n_layers: int, n_gpu_layers: int) -> str:
    """Classify llama.cpp n_gpu_layers against repeating layers plus the output layer."""
    if n_gpu_layers == -1 or n_gpu_layers >= n_layers + 1:
        return "full"
    if n_gpu_layers == n_layers:
        return "repeating_layers_only"
    return "partial"


def estimate_gpu_memory(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Return an advisory memory breakdown from explicit caller inputs."""
    reasons: list[str] = []
    assumptions = _base_assumptions()
    components = _empty_components()

    weight_proxy, weight_reasons = _read_quantity(
        inputs, bytes_key="file_size_bytes", object_key="file_size", label="file_size"
    )
    reasons.extend(weight_reasons)
    if weight_proxy is not None:
        if weight_proxy < 0:
            reasons.append("file_size must be >= 0")
            weight_proxy = None
        else:
            components["weight_proxy_bytes"] = weight_proxy

    free_vram, free_reasons = _read_quantity(
        inputs, bytes_key="free_vram_bytes", object_key="free_vram", label="free_vram"
    )
    reasons.extend(free_reasons)
    if free_vram is not None and free_vram < 0:
        reasons.append("free_vram must be >= 0")
        free_vram = None

    adapter_bytes, adapter_reasons = _read_optional_bytes(inputs, "adapter_bytes", "adapter")
    reasons.extend(adapter_reasons)
    runtime_bytes, runtime_reasons = _read_optional_bytes(
        inputs, "runtime_overhead_bytes", "runtime_overhead"
    )
    reasons.extend(runtime_reasons)
    reserve_bytes, reserve_reasons = _read_optional_bytes(inputs, "reserve_bytes", "reserve")
    reasons.extend(reserve_reasons)

    if adapter_bytes is not None:
        components["adapter_bytes"] = adapter_bytes
    if runtime_bytes is not None:
        components["runtime_overhead_bytes"] = runtime_bytes
    if reserve_bytes is not None:
        components["reserve_bytes"] = reserve_bytes

    architecture = inputs.get("architecture")
    arch_name = _normalize_architecture(architecture)
    if architecture is None or architecture == "":
        reasons.append("missing architecture")
    elif arch_name is None:
        reasons.append("architecture must be a string")
    elif arch_name not in _DENSE_ARCHITECTURES:
        reasons.append(f"unsupported architecture: {architecture}")

    expert_count = inputs.get("expert_count")
    if expert_count is not None:
        parsed_experts, expert_reason = _parse_int(expert_count, "expert_count", minimum=0)
        if expert_reason:
            reasons.append(expert_reason)
        elif parsed_experts is not None and parsed_experts > 1:
            reasons.append("unsupported MoE expert_count; estimator covers dense models only")

    n_layers, layer_reason = _require_int(inputs, "n_layers", minimum=1)
    if layer_reason:
        reasons.append(layer_reason)

    allocated_context, context_reason = _require_int(inputs, "allocated_context", minimum=1)
    if context_reason:
        reasons.append(context_reason)

    n_kv_heads_raw = inputs.get("n_kv_heads")
    n_kv_heads: int | None = None
    if n_kv_heads_raw is None:
        reasons.append("missing n_kv_heads")
    elif isinstance(n_kv_heads_raw, (list, tuple)):
        reasons.append("n_kv_heads per-layer arrays are unsupported")
    else:
        n_kv_heads, kv_head_reason = _parse_int(n_kv_heads_raw, "n_kv_heads", minimum=1)
        if kv_head_reason:
            reasons.append(kv_head_reason)

    key_length, key_reason = _require_int(inputs, "key_length", minimum=1)
    if key_reason:
        reasons.append(key_reason)
    value_length, value_reason = _require_int(inputs, "value_length", minimum=1)
    if value_reason:
        reasons.append(value_reason)

    cache_type_k = inputs.get("cache_type_k")
    cache_type_v = inputs.get("cache_type_v")
    if cache_type_k is None or cache_type_k == "":
        reasons.append("missing cache_type_k")
        cache_type_k = None
    elif _normalize_cache_type(cache_type_k) is None:
        reasons.append(f"unsupported cache format: {cache_type_k}")
        cache_type_k = None
    if cache_type_v is None or cache_type_v == "":
        reasons.append("missing cache_type_v")
        cache_type_v = None
    elif _normalize_cache_type(cache_type_v) is None:
        reasons.append(f"unsupported cache format: {cache_type_v}")
        cache_type_v = None

    n_gpu_layers_raw = inputs.get("n_gpu_layers")
    n_gpu_layers: int | None = None
    if n_gpu_layers_raw is None:
        reasons.append("missing n_gpu_layers")
    else:
        n_gpu_layers, gpu_reason = _parse_int(n_gpu_layers_raw, "n_gpu_layers", minimum=-1)
        if gpu_reason:
            reasons.append(gpu_reason)

    context_allocation = inputs.get("context_allocation", "shared")
    if context_allocation is None:
        context_allocation = "shared"
    if not isinstance(context_allocation, str) or context_allocation not in {"shared", "per_slot"}:
        reasons.append("context_allocation must be 'shared' or 'per_slot'")
        context_allocation = None

    n_parallel: int | None
    if "n_parallel" not in inputs or inputs.get("n_parallel") is None:
        if context_allocation == "per_slot":
            n_parallel = None
        else:
            n_parallel = 1
    else:
        n_parallel, parallel_reason = _parse_int(inputs.get("n_parallel"), "n_parallel", minimum=1)
        if parallel_reason:
            reasons.append(parallel_reason)
            n_parallel = None

    allocated_kv_tokens: int | None = None
    if allocated_context is not None and context_allocation == "shared":
        allocated_kv_tokens = allocated_context
        assumptions.append(
            "allocated_context is the total KV token capacity shared across slots "
            "(llama.cpp -c / n_ctx); KV bytes are not multiplied by n_parallel"
        )
        if n_parallel is not None and n_parallel > 1:
            assumptions.append(
                f"n_parallel={n_parallel} shares the allocated_context pool unless "
                "context_allocation='per_slot'"
            )
    elif allocated_context is not None and context_allocation == "per_slot":
        if n_parallel is None:
            reasons.append("context_allocation='per_slot' requires n_parallel")
        else:
            allocated_kv_tokens = allocated_context * n_parallel
            assumptions.append(
                "context_allocation='per_slot' sizes KV for allocated_context * n_parallel tokens"
            )

    if n_layers is not None and n_gpu_layers is not None:
        offload = classify_gpu_offload(n_layers=n_layers, n_gpu_layers=n_gpu_layers)
        if offload == "repeating_layers_only":
            reasons.append(
                "n_gpu_layers covers repeating layers only; llama.cpp counts the "
                "output layer, so full offload needs n_gpu_layers >= n_layers + 1 or -1"
            )
        elif offload == "partial":
            reasons.append(
                "partial GPU offload is unsupported; n_gpu_layers must be -1 or >= n_layers + 1"
            )

    kv_bytes: int | None = None
    if (
        n_layers is not None
        and allocated_kv_tokens is not None
        and n_kv_heads is not None
        and key_length is not None
        and value_length is not None
        and cache_type_k is not None
        and cache_type_v is not None
    ):
        try:
            kv_bytes = kv_cache_bytes(
                n_layers=n_layers,
                allocated_context=allocated_kv_tokens,
                n_kv_heads=n_kv_heads,
                key_length=key_length,
                value_length=value_length,
                cache_type_k=str(cache_type_k),
                cache_type_v=str(cache_type_v),
            )
            components["kv_cache_bytes"] = kv_bytes
        except MemoryEstimateError as error:
            reasons.append(str(error))

    if weight_proxy is None and not weight_reasons:
        reasons.append("missing file_size; weight proxy cannot be inferred")
    if free_vram is None and not free_reasons:
        reasons.append("missing free_vram")
    if adapter_bytes is None and not adapter_reasons:
        reasons.append("missing adapter_bytes")
    if runtime_bytes is None and not runtime_reasons:
        reasons.append("missing runtime_overhead_bytes")
    if reserve_bytes is None and not reserve_reasons:
        reasons.append("missing reserve_bytes")

    blocking = _unique(reasons)
    estimated_total: int | None = None
    status = "unknown"
    headroom: int | None = None

    can_total = (
        not blocking
        and components["weight_proxy_bytes"] is not None
        and components["kv_cache_bytes"] is not None
        and components["adapter_bytes"] is not None
        and components["runtime_overhead_bytes"] is not None
        and components["reserve_bytes"] is not None
        and free_vram is not None
    )
    if can_total:
        estimated_total = (
            int(components["weight_proxy_bytes"])
            + int(components["kv_cache_bytes"])
            + int(components["adapter_bytes"])
            + int(components["runtime_overhead_bytes"])
            + int(components["reserve_bytes"])
        )
        components["estimated_total_bytes"] = estimated_total
        headroom = int(free_vram) - estimated_total
        if estimated_total > int(free_vram):
            status = "insufficient_memory"
        else:
            status = "advisory_within_reported_budget"
        assumptions.append(
            "estimated_total_bytes sums the file-size weight proxy, KV cache, "
            "adapter bytes, runtime overhead, and caller reserve; it is not a measured allocation"
        )
    else:
        if components["weight_proxy_bytes"] is not None:
            assumptions.append(
                "file size is reported only as a weight proxy and is never treated as full GPU memory"
            )
        if not blocking:
            blocking = ["estimate incomplete"]

    return {
        "status": status,
        "reasons": blocking if status == "unknown" else [],
        "assumptions": assumptions,
        "components": components,
        "free_vram_bytes": free_vram,
        "advisory_headroom_bytes": headroom,
        "allocated_kv_tokens": allocated_kv_tokens,
        "disclaimer": DISCLAIMER,
    }


def _base_assumptions() -> list[str]:
    return [
        "single standard dense GGUF model with full GPU offload",
        "GGUF file size is a weight proxy that includes headers and metadata",
        "KV cache uses layers, allocated tokens, KV heads, key/value dimensions, and storage types",
        "adapter bytes, runtime overhead, reserve, and free VRAM are caller-specified",
        "no hardware query, model load, or runtime measurement is performed",
        "sliding-window, SWA, multimodal projectors, and compute-graph workspace are not modeled",
    ]


def _empty_components() -> dict[str, int | None]:
    return {
        "weight_proxy_bytes": None,
        "kv_cache_bytes": None,
        "adapter_bytes": None,
        "runtime_overhead_bytes": None,
        "reserve_bytes": None,
        "estimated_total_bytes": None,
    }


def _normalize_architecture(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    return value.strip().lower()


def _normalize_cache_type(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    kind = value.strip().lower()
    if kind in _PLAIN_TYPE_BYTES or kind in _BLOCK32_TYPE_BYTES:
        return kind
    return None


def _parse_int(value: Any, label: str, *, minimum: int) -> tuple[int | None, str | None]:
    if isinstance(value, bool) or not isinstance(value, int):
        return None, f"{label} must be an integer"
    if value < minimum:
        return None, f"{label} must be >= {minimum}"
    return value, None


def _require_int(inputs: Mapping[str, Any], key: str, *, minimum: int) -> tuple[int | None, str | None]:
    if key not in inputs or inputs.get(key) is None:
        return None, f"missing {key}"
    return _parse_int(inputs.get(key), key, minimum=minimum)


def _read_quantity(
    inputs: Mapping[str, Any],
    *,
    bytes_key: str,
    object_key: str,
    label: str,
) -> tuple[int | None, list[str]]:
    if object_key in inputs and inputs.get(object_key) is not None:
        return _coerce_quantity(inputs.get(object_key), inputs.get(f"{object_key}_unit"), label)
    if bytes_key in inputs and inputs.get(bytes_key) is not None:
        return _coerce_quantity(inputs.get(bytes_key), "bytes", label)
    return None, []


def _read_optional_bytes(
    inputs: Mapping[str, Any], bytes_key: str, label: str
) -> tuple[int | None, list[str]]:
    if bytes_key not in inputs or inputs.get(bytes_key) is None:
        return None, []
    value, reasons = _coerce_quantity(inputs.get(bytes_key), "bytes", label)
    if value is not None and value < 0:
        return None, [f"{label} must be >= 0"]
    return value, reasons


def _coerce_quantity(value: Any, unit: Any, label: str) -> tuple[int | None, list[str]]:
    raw_value = value
    raw_unit = unit if unit is not None else "bytes"
    if isinstance(value, Mapping):
        raw_value = value.get("value")
        if "unit" in value and value.get("unit") is None:
            return None, [f"{label} has unknown unit: None"]
        raw_unit = value.get("unit", "bytes")
    if raw_unit is None:
        return None, [f"{label} has unknown unit: None"]
    try:
        converted = to_bytes(raw_value, str(raw_unit))
    except (MemoryEstimateError, OverflowError, ValueError) as error:
        message = str(error)
        if "unit" in message:
            return None, [f"{label} has unknown unit: {raw_unit}"]
        return None, [f"{label} is invalid: {message}"]
    return converted, []


def _unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        ordered.append(item)
    return ordered
