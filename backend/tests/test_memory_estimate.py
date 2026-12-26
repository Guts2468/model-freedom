"""Hand-calculated coverage for the offline GPU memory estimator."""

from __future__ import annotations

import pytest

from app.memory_estimate import estimate_gpu_memory, kv_cache_bytes, to_bytes


def _gqa_inputs(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "architecture": "llama",
        "file_size_bytes": 4 * 1024 * 1024 * 1024,
        "n_layers": 32,
        "allocated_context": 4096,
        "n_kv_heads": 8,
        "key_length": 128,
        "value_length": 128,
        "cache_type_k": "f16",
        "cache_type_v": "f16",
        "n_gpu_layers": -1,
        "adapter_bytes": 0,
        "runtime_overhead_bytes": 256 * 1024 * 1024,
        "reserve_bytes": 512 * 1024 * 1024,
        "free_vram_bytes": 16 * 1024 * 1024 * 1024,
        "n_parallel": 1,
    }
    payload.update(overrides)
    return payload


def test_to_bytes_converts_binary_and_decimal_units() -> None:
    assert to_bytes(1, "bytes") == 1
    assert to_bytes(2, "KiB") == 2048
    assert to_bytes(3, "MiB") == 3 * 1024 * 1024
    assert to_bytes(4, "GiB") == 4 * 1024 * 1024 * 1024
    assert to_bytes(5, "KB") == 5000
    assert to_bytes(6, "MB") == 6_000_000
    assert to_bytes(7, "GB") == 7_000_000_000


def test_kv_cache_bytes_matches_hand_calculated_gqa_f16() -> None:
    # 32 layers * 4096 tokens * 8 KV heads * (128+128) * 2 bytes = 512 MiB
    assert (
        kv_cache_bytes(
            n_layers=32,
            allocated_context=4096,
            n_kv_heads=8,
            key_length=128,
            value_length=128,
            cache_type_k="f16",
            cache_type_v="f16",
        )
        == 512 * 1024 * 1024
    )


def test_kv_cache_bytes_matches_tiny_gqa_f32() -> None:
    # 2 * 8 * 2 * (4*4 + 4*4) = 1024 bytes
    assert (
        kv_cache_bytes(
            n_layers=2,
            allocated_context=8,
            n_kv_heads=2,
            key_length=4,
            value_length=4,
            cache_type_k="f32",
            cache_type_v="f32",
        )
        == 1024
    )


def test_kv_cache_bytes_gqa_is_smaller_than_mha() -> None:
    gqa = kv_cache_bytes(
        n_layers=32,
        allocated_context=4096,
        n_kv_heads=8,
        key_length=128,
        value_length=128,
        cache_type_k="f16",
        cache_type_v="f16",
    )
    mha = kv_cache_bytes(
        n_layers=32,
        allocated_context=4096,
        n_kv_heads=32,
        key_length=128,
        value_length=128,
        cache_type_k="f16",
        cache_type_v="f16",
    )
    assert gqa * 4 == mha


def test_kv_cache_bytes_q8_0_uses_block_overhead() -> None:
    # One token, one layer, one KV head, 32-d K and V in q8_0: 34 + 34 = 68
    assert (
        kv_cache_bytes(
            n_layers=1,
            allocated_context=1,
            n_kv_heads=1,
            key_length=32,
            value_length=32,
            cache_type_k="q8_0",
            cache_type_v="q8_0",
        )
        == 68
    )


def test_estimate_separates_weight_proxy_kv_adapter_overhead_reserve_and_free_vram() -> None:
    result = estimate_gpu_memory(
        _gqa_inputs(
            adapter_bytes=64 * 1024 * 1024,
            file_size={"value": 4, "unit": "GiB"},
            free_vram={"value": 16, "unit": "GiB"},
        )
    )

    components = result["components"]
    assert result["status"] == "advisory_within_reported_budget"
    assert components["weight_proxy_bytes"] == 4 * 1024 * 1024 * 1024
    assert components["kv_cache_bytes"] == 512 * 1024 * 1024
    assert components["adapter_bytes"] == 64 * 1024 * 1024
    assert components["runtime_overhead_bytes"] == 256 * 1024 * 1024
    assert components["reserve_bytes"] == 512 * 1024 * 1024
    expected_total = (
        components["weight_proxy_bytes"]
        + components["kv_cache_bytes"]
        + components["adapter_bytes"]
        + components["runtime_overhead_bytes"]
        + components["reserve_bytes"]
    )
    assert components["estimated_total_bytes"] == expected_total
    assert result["free_vram_bytes"] == 16 * 1024 * 1024 * 1024
    assert result["advisory_headroom_bytes"] == result["free_vram_bytes"] - expected_total
    assert "fits" not in result["status"]
    assert result["disclaimer"]
    assert "file size" in " ".join(result["assumptions"]).lower() or any(
        "weight proxy" in item.lower() for item in result["assumptions"]
    )


def test_estimate_does_not_treat_file_size_as_total_gpu_memory() -> None:
    result = estimate_gpu_memory(
        {
            "architecture": "llama",
            "file_size_bytes": 4 * 1024 * 1024 * 1024,
            "free_vram_bytes": 16 * 1024 * 1024 * 1024,
        }
    )

    assert result["status"] == "unknown"
    assert result["components"]["weight_proxy_bytes"] == 4 * 1024 * 1024 * 1024
    assert result["components"]["estimated_total_bytes"] is None
    assert result["components"]["kv_cache_bytes"] is None
    joined = " ".join(result["reasons"]).lower()
    assert "file size" in joined or "missing" in joined
    assert result["advisory_headroom_bytes"] is None


def test_estimate_reports_insufficient_memory_without_confident_fit_claim() -> None:
    result = estimate_gpu_memory(_gqa_inputs(free_vram_bytes=1 * 1024 * 1024 * 1024))

    assert result["status"] == "insufficient_memory"
    assert result["components"]["estimated_total_bytes"] > result["free_vram_bytes"]
    assert result["advisory_headroom_bytes"] < 0
    assert result["status"] not in {"fits", "tight", "too-large"}
    assert "guarantee" in result["disclaimer"].lower() or "advisory" in result["disclaimer"].lower()


def test_estimate_unknown_when_required_inputs_are_missing() -> None:
    result = estimate_gpu_memory(_gqa_inputs(n_layers=None, cache_type_k=None))

    assert result["status"] == "unknown"
    assert result["components"]["estimated_total_bytes"] is None
    reasons = " ".join(result["reasons"]).lower()
    assert "n_layers" in reasons
    assert "cache_type_k" in reasons


def test_estimate_unknown_for_unsupported_architecture() -> None:
    result = estimate_gpu_memory(_gqa_inputs(architecture="mixtral"))

    assert result["status"] == "unknown"
    assert any("mixtral" in reason.lower() or "architecture" in reason.lower() for reason in result["reasons"])
    assert result["components"]["estimated_total_bytes"] is None


def test_estimate_unknown_for_moe_expert_count() -> None:
    result = estimate_gpu_memory(_gqa_inputs(architecture="llama", expert_count=8))

    assert result["status"] == "unknown"
    assert any("expert" in reason.lower() or "moe" in reason.lower() for reason in result["reasons"])


def test_estimate_unknown_for_unsupported_cache_format() -> None:
    result = estimate_gpu_memory(_gqa_inputs(cache_type_k="iq4_nl"))

    assert result["status"] == "unknown"
    assert any("iq4_nl" in reason.lower() or "cache" in reason.lower() for reason in result["reasons"])
    assert result["components"]["kv_cache_bytes"] is None


def test_estimate_unknown_for_partial_offload() -> None:
    result = estimate_gpu_memory(_gqa_inputs(n_gpu_layers=16))

    assert result["status"] == "unknown"
    assert any("offload" in reason.lower() or "n_gpu_layers" in reason.lower() for reason in result["reasons"])
    assert result["components"]["estimated_total_bytes"] is None


def test_estimate_unknown_for_per_layer_kv_head_array() -> None:
    result = estimate_gpu_memory(_gqa_inputs(n_kv_heads=[8, 8, 4]))

    assert result["status"] == "unknown"
    assert any("n_kv_heads" in reason.lower() or "per-layer" in reason.lower() for reason in result["reasons"])


@pytest.mark.parametrize(
    "overrides, needle",
    [
        ({"n_layers": -1}, "n_layers"),
        ({"allocated_context": 0}, "allocated_context"),
        ({"n_kv_heads": True}, "n_kv_heads"),
        ({"key_length": 1.5}, "key_length"),
        ({"file_size_bytes": -8}, "file_size"),
        ({"free_vram_bytes": "16GiB"}, "free_vram"),
        ({"runtime_overhead_bytes": -1}, "runtime_overhead"),
        ({"adapter_bytes": -1}, "adapter"),
        ({"reserve_bytes": -1}, "reserve"),
        ({"n_gpu_layers": -2}, "n_gpu_layers"),
        ({"file_size_bytes": float("nan")}, "file_size"),
        ({"free_vram_bytes": float("inf")}, "free_vram"),
        ({"runtime_overhead_bytes": float("-inf")}, "runtime_overhead"),
        ({"file_size_bytes": 10**400}, "file_size"),
    ],
)
def test_estimate_rejects_invalid_values(overrides: dict[str, object], needle: str) -> None:
    result = estimate_gpu_memory(_gqa_inputs(**overrides))

    assert result["status"] == "unknown"
    assert any(needle in reason.lower() for reason in result["reasons"])
    assert result["components"]["estimated_total_bytes"] is None


def test_estimate_rejects_unknown_units() -> None:
    result = estimate_gpu_memory(_gqa_inputs(file_size={"value": 4, "unit": "parsecs"}))

    assert result["status"] == "unknown"
    assert any("unit" in reason.lower() or "parsecs" in reason.lower() for reason in result["reasons"])


def test_to_bytes_rejects_unknown_unit() -> None:
    with pytest.raises(ValueError, match="unit"):
        to_bytes(1, "parsecs")


def test_context_across_slots_defaults_to_shared_allocated_context() -> None:
    shared = estimate_gpu_memory(_gqa_inputs(n_parallel=4, allocated_context=4096))
    single = estimate_gpu_memory(_gqa_inputs(n_parallel=1, allocated_context=4096))

    assert shared["status"] != "unknown"
    assert shared["components"]["kv_cache_bytes"] == single["components"]["kv_cache_bytes"]
    assumptions = " ".join(shared["assumptions"]).lower()
    assert "slot" in assumptions or "parallel" in assumptions


def test_per_slot_context_multiplies_allocated_tokens() -> None:
    shared = estimate_gpu_memory(_gqa_inputs(n_parallel=4, allocated_context=1024))
    per_slot = estimate_gpu_memory(
        _gqa_inputs(
            n_parallel=4,
            allocated_context=1024,
            context_allocation="per_slot",
        )
    )

    assert per_slot["components"]["kv_cache_bytes"] == shared["components"]["kv_cache_bytes"] * 4
    assert per_slot["allocated_kv_tokens"] == 4096


def test_per_slot_context_without_parallel_count_is_unknown() -> None:
    result = estimate_gpu_memory(_gqa_inputs(n_parallel=None, context_allocation="per_slot"))

    assert result["status"] == "unknown"
    assert any("n_parallel" in reason.lower() or "slot" in reason.lower() for reason in result["reasons"])


def test_per_slot_context_omitted_parallel_count_is_unknown() -> None:
    payload = _gqa_inputs(context_allocation="per_slot")
    payload.pop("n_parallel")

    result = estimate_gpu_memory(payload)

    assert result["status"] == "unknown"
    assert any("n_parallel" in reason.lower() or "slot" in reason.lower() for reason in result["reasons"])
    assert result["components"]["estimated_total_bytes"] is None


def test_present_none_byte_fields_are_unknown_with_field_reasons() -> None:
    result = estimate_gpu_memory(
        _gqa_inputs(
            file_size_bytes=None,
            adapter_bytes=None,
            runtime_overhead_bytes=None,
            reserve_bytes=None,
            free_vram_bytes=None,
        )
    )

    assert result["status"] == "unknown"
    reasons = " ".join(result["reasons"]).lower()
    assert "file_size" in reasons
    assert "adapter" in reasons
    assert "runtime_overhead" in reasons
    assert "reserve" in reasons
    assert "free_vram" in reasons
    assert result["components"]["estimated_total_bytes"] is None


def test_mapping_unit_none_is_unknown() -> None:
    result = estimate_gpu_memory(_gqa_inputs(file_size={"value": 4, "unit": None}))

    assert result["status"] == "unknown"
    assert any("unit" in reason.lower() for reason in result["reasons"])


def test_estimate_accepts_full_offload_when_n_gpu_layers_covers_all_layers() -> None:
    # llama.cpp counts the output layer, so 32 repeating layers need n_gpu_layers >= 33.
    result = estimate_gpu_memory(_gqa_inputs(n_gpu_layers=33))

    assert result["status"] == "advisory_within_reported_budget"
    assert result["components"]["kv_cache_bytes"] == 512 * 1024 * 1024


def test_estimate_unknown_when_n_gpu_layers_covers_repeating_layers_only() -> None:
    result = estimate_gpu_memory(_gqa_inputs(n_gpu_layers=32))

    assert result["status"] == "unknown"
    joined = " ".join(result["reasons"]).lower()
    assert "offload" in joined or "output" in joined or "repeating" in joined
    assert result["components"]["estimated_total_bytes"] is None


def test_quantized_kv_requires_block_aligned_dimensions() -> None:
    result = estimate_gpu_memory(
        _gqa_inputs(cache_type_k="q8_0", cache_type_v="q8_0", key_length=24, value_length=24)
    )

    assert result["status"] == "unknown"
    assert any("block" in reason.lower() or "align" in reason.lower() for reason in result["reasons"])
