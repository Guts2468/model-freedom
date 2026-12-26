"""Synthetic GGUF geometry extraction and estimator wiring."""

from __future__ import annotations

import struct
from pathlib import Path

from app.discovery import parse_gguf_metadata, scan_roots
from app.gguf_geometry import (
    classify_gpu_offload,
    estimate_from_gguf_metadata,
    extract_gguf_geometry,
    read_gguf_geometry,
)
from app.memory_estimate import estimate_gpu_memory


GGUF_MAGIC = b"GGUF"


def _encode_string(value: str) -> bytes:
    encoded = value.encode() + b"\x00"
    return struct.pack("<Q", len(encoded)) + encoded


def write_gguf_kv(path: Path, items: list[tuple[str, str, object]]) -> None:
    """Write a tiny GGUF header. Each item is (key, kind, value)."""
    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<I", 3)
    header += struct.pack("<Q", 0)
    header += struct.pack("<Q", len(items))
    for key, kind, value in items:
        header += _encode_string(key)
        if kind == "str":
            header += struct.pack("<I", 8)
            header += _encode_string(str(value))
        elif kind == "u32":
            header += struct.pack("<I", 4)
            header += struct.pack("<I", int(value))
        elif kind == "i32_arr":
            values = list(value)  # type: ignore[arg-type]
            header += struct.pack("<I", 9)
            header += struct.pack("<I", 5)
            header += struct.pack("<Q", len(values))
            for item in values:
                header += struct.pack("<i", int(item))
        else:
            raise AssertionError(f"unsupported fixture kind: {kind}")
    path.write_bytes(header)


def _dense_llama_items(**overrides: object) -> list[tuple[str, str, object]]:
    values: dict[str, tuple[str, object]] = {
        "general.architecture": ("str", "llama"),
        "llama.block_count": ("u32", 2),
        "llama.embedding_length": ("u32", 16),
        "llama.attention.head_count": ("u32", 4),
        "llama.attention.head_count_kv": ("u32", 2),
        "llama.attention.key_length": ("u32", 4),
        "llama.attention.value_length": ("u32", 4),
    }
    for key, value in overrides.items():
        if value is None:
            values.pop(key, None)
            continue
        if isinstance(value, list):
            values[key] = ("i32_arr", value)
        elif isinstance(value, str):
            values[key] = ("str", value)
        else:
            values[key] = ("u32", value)
    return [(key, kind, value) for key, (kind, value) in values.items()]


def _runtime(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "allocated_context": 8,
        "cache_type_k": "f16",
        "cache_type_v": "f16",
        "n_gpu_layers": -1,
        "adapter_bytes": 0,
        "runtime_overhead_bytes": 1024,
        "reserve_bytes": 2048,
        "free_vram_bytes": 1024 * 1024,
        "n_parallel": 1,
    }
    payload.update(overrides)
    return payload


def test_read_gguf_geometry_extracts_dense_llama_fields(tmp_path: Path) -> None:
    path = tmp_path / "tiny.gguf"
    write_gguf_kv(path, _dense_llama_items())

    geometry = read_gguf_geometry(path)

    assert geometry["status"] == "ok"
    assert geometry["architecture"] == "llama"
    assert geometry["n_layers"] == 2
    assert geometry["n_heads"] == 4
    assert geometry["n_kv_heads"] == 2
    assert geometry["key_length"] == 4
    assert geometry["value_length"] == 4
    assert geometry["embedding_length"] == 16
    assert geometry["expert_count"] in {None, 0}


def test_extract_gguf_geometry_reads_architecture_prefixed_keys() -> None:
    metadata = {
        "general.architecture": "qwen2",
        "qwen2.block_count": 4,
        "qwen2.embedding_length": 32,
        "qwen2.attention.head_count": 8,
        "qwen2.attention.head_count_kv": 2,
        "qwen2.attention.key_length": 4,
        "qwen2.attention.value_length": 4,
        "qwen2.expert_count": 0,
        "qwen2.expert_used_count": 0,
    }

    geometry = extract_gguf_geometry(metadata)

    assert geometry["status"] == "ok"
    assert geometry["n_layers"] == 4
    assert geometry["n_kv_heads"] == 2
    assert geometry["expert_count"] == 0
    assert geometry["expert_used_count"] == 0


def test_missing_key_length_is_rejected_without_guessing(tmp_path: Path) -> None:
    path = tmp_path / "missing-k.gguf"
    write_gguf_kv(path, _dense_llama_items(**{"llama.attention.key_length": None}))

    geometry = read_gguf_geometry(path)

    assert geometry["status"] == "unknown"
    assert any("key_length" in reason.lower() for reason in geometry["reasons"])
    assert geometry.get("key_length") is None


def test_inconsistent_head_and_embedding_dimensions_are_rejected() -> None:
    geometry = extract_gguf_geometry(
        {
            "general.architecture": "llama",
            "llama.block_count": 2,
            "llama.embedding_length": 16,
            "llama.attention.head_count": 4,
            "llama.attention.head_count_kv": 2,
            "llama.attention.key_length": 8,
            "llama.attention.value_length": 8,
        }
    )

    assert geometry["status"] == "unknown"
    assert any("inconsist" in reason.lower() or "dimension" in reason.lower() for reason in geometry["reasons"])


def test_moe_expert_count_is_rejected() -> None:
    geometry = extract_gguf_geometry(
        {
            "general.architecture": "llama",
            "llama.block_count": 2,
            "llama.embedding_length": 16,
            "llama.attention.head_count": 4,
            "llama.attention.head_count_kv": 2,
            "llama.attention.key_length": 4,
            "llama.attention.value_length": 4,
            "llama.expert_count": 8,
            "llama.expert_used_count": 2,
        }
    )

    assert geometry["status"] == "unknown"
    assert any("expert" in reason.lower() or "moe" in reason.lower() for reason in geometry["reasons"])


def test_hybrid_architecture_and_ssm_keys_are_rejected() -> None:
    hybrid_arch = extract_gguf_geometry(
        {
            "general.architecture": "jamba",
            "jamba.block_count": 2,
            "jamba.embedding_length": 16,
            "jamba.attention.head_count": 4,
            "jamba.attention.head_count_kv": 2,
            "jamba.attention.key_length": 4,
            "jamba.attention.value_length": 4,
        }
    )
    ssm_keys = extract_gguf_geometry(
        {
            "general.architecture": "llama",
            "llama.block_count": 2,
            "llama.embedding_length": 16,
            "llama.attention.head_count": 4,
            "llama.attention.head_count_kv": 2,
            "llama.attention.key_length": 4,
            "llama.attention.value_length": 4,
            "llama.ssm.conv_kernel": 4,
        }
    )

    assert hybrid_arch["status"] == "unknown"
    assert ssm_keys["status"] == "unknown"
    joined = " ".join(hybrid_arch["reasons"] + ssm_keys["reasons"]).lower()
    assert "hybrid" in joined or "ssm" in joined or "recurrent" in joined


def test_missing_kv_heads_are_rejected_without_defaulting_to_head_count() -> None:
    geometry = extract_gguf_geometry(
        {
            "general.architecture": "llama",
            "llama.block_count": 2,
            "llama.embedding_length": 16,
            "llama.attention.head_count": 4,
            "llama.attention.key_length": 4,
            "llama.attention.value_length": 4,
        }
    )

    assert geometry["status"] == "unknown"
    assert any("n_kv_heads" in reason.lower() for reason in geometry["reasons"])


def test_gqa_requires_head_count_divisible_by_kv_heads() -> None:
    geometry = extract_gguf_geometry(
        {
            "general.architecture": "llama",
            "llama.block_count": 2,
            "llama.embedding_length": 16,
            "llama.attention.head_count": 4,
            "llama.attention.head_count_kv": 3,
            "llama.attention.key_length": 4,
            "llama.attention.value_length": 4,
        }
    )

    assert geometry["status"] == "unknown"
    assert any("inconsist" in reason.lower() or "divisible" in reason.lower() for reason in geometry["reasons"])


def test_gemma2_default_sliding_window_is_rejected_without_swa_keys() -> None:
    geometry = extract_gguf_geometry(
        {
            "general.architecture": "gemma2",
            "gemma2.block_count": 2,
            "gemma2.embedding_length": 16,
            "gemma2.attention.head_count": 4,
            "gemma2.attention.head_count_kv": 2,
            "gemma2.attention.key_length": 4,
            "gemma2.attention.value_length": 4,
        }
    )

    assert geometry["status"] == "unknown"
    assert any("sliding" in reason.lower() or "swa" in reason.lower() for reason in geometry["reasons"])


def test_falcon_h1_architecture_name_is_rejected() -> None:
    geometry = extract_gguf_geometry(
        {
            "general.architecture": "falcon-h1",
            "falcon-h1.block_count": 2,
            "falcon-h1.embedding_length": 16,
            "falcon-h1.attention.head_count": 4,
            "falcon-h1.attention.head_count_kv": 2,
            "falcon-h1.attention.key_length": 4,
            "falcon-h1.attention.value_length": 4,
        }
    )

    assert geometry["status"] == "unknown"
    assert any("hybrid" in reason.lower() or "recurrent" in reason.lower() for reason in geometry["reasons"])


def test_unknown_gguf_value_type_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "unknown-type.gguf"
    write_gguf_kv(path, _dense_llama_items())
    blob = bytearray(path.read_bytes())
    # Last value type sits immediately before the final uint32 payload.
    blob[-8:-4] = struct.pack("<I", 99)
    path.write_bytes(blob)

    assert parse_gguf_metadata(path) == {}
    assert read_gguf_geometry(path)["status"] == "unknown"


def test_header_byte_cap_fails_closed(tmp_path: Path, monkeypatch: object) -> None:
    path = tmp_path / "tiny.gguf"
    write_gguf_kv(path, _dense_llama_items())
    monkeypatch.setattr("app.discovery.MAX_GGUF_HEADER_BYTES", 32)  # type: ignore[attr-defined]

    assert parse_gguf_metadata(path) == {}
    assert read_gguf_geometry(path)["status"] == "unknown"


def test_per_layer_array_in_gguf_header_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "array-kv.gguf"
    write_gguf_kv(
        path,
        _dense_llama_items(**{"llama.attention.head_count_kv": [2, 1]}),
    )

    geometry = read_gguf_geometry(path)

    assert geometry["status"] == "unknown"
    assert any("array" in reason.lower() or "per-layer" in reason.lower() for reason in geometry["reasons"])


def test_sliding_window_layout_is_rejected() -> None:
    geometry = extract_gguf_geometry(
        {
            "general.architecture": "llama",
            "llama.block_count": 2,
            "llama.embedding_length": 16,
            "llama.attention.head_count": 4,
            "llama.attention.head_count_kv": 2,
            "llama.attention.key_length": 4,
            "llama.attention.value_length": 4,
            "llama.attention.sliding_window": 4096,
        }
    )

    assert geometry["status"] == "unknown"
    assert any("sliding" in reason.lower() or "swa" in reason.lower() for reason in geometry["reasons"])


def test_per_layer_geometry_arrays_are_rejected() -> None:
    geometry = extract_gguf_geometry(
        {
            "general.architecture": "llama",
            "llama.block_count": 2,
            "llama.embedding_length": 16,
            "llama.attention.head_count": 4,
            "llama.attention.head_count_kv": [2, 1],
            "llama.attention.key_length": 4,
            "llama.attention.value_length": 4,
        }
    )

    assert geometry["status"] == "unknown"
    assert any("array" in reason.lower() or "per-layer" in reason.lower() for reason in geometry["reasons"])


def test_parse_gguf_metadata_rejects_unbounded_kv_count(tmp_path: Path) -> None:
    path = tmp_path / "huge-kv.gguf"
    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<I", 3)
    header += struct.pack("<Q", 0)
    header += struct.pack("<Q", 10_000)
    path.write_bytes(header)

    assert parse_gguf_metadata(path) == {}
    assert read_gguf_geometry(path)["status"] == "unknown"


def test_malformed_gguf_does_not_break_discovery(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    good = models_dir / "safe.gguf"
    bad = models_dir / "bad.gguf"
    write_gguf_kv(good, _dense_llama_items())
    bad.write_bytes(b"GGUF" + b"\x00\x01")

    class MemoryStore:
        def __init__(self) -> None:
            self.rows: dict[str, dict] = {}

        def upsert_model(self, record: dict) -> None:
            self.rows[record["path"]] = record

    store = MemoryStore()
    found = scan_roots([str(models_dir)], store)

    assert parse_gguf_metadata(bad) == {}
    assert read_gguf_geometry(bad)["status"] == "unknown"
    assert found >= 1
    names = [Path(path).name for path in store.rows]
    assert "safe.gguf" in names
    assert "bad.gguf" not in names


def test_classify_gpu_offload_counts_output_layer() -> None:
    # llama.cpp: n_gpu_layers includes the output layer, so 2 repeating layers
    # need n_gpu_layers >= 3 (or -1) for full offload.
    assert classify_gpu_offload(n_layers=2, n_gpu_layers=-1) == "full"
    assert classify_gpu_offload(n_layers=2, n_gpu_layers=3) == "full"
    assert classify_gpu_offload(n_layers=2, n_gpu_layers=2) == "repeating_layers_only"
    assert classify_gpu_offload(n_layers=2, n_gpu_layers=1) == "partial"
    assert classify_gpu_offload(n_layers=2, n_gpu_layers=0) == "partial"


def test_estimate_from_metadata_requires_explicit_runtime_inputs(tmp_path: Path) -> None:
    path = tmp_path / "tiny.gguf"
    write_gguf_kv(path, _dense_llama_items())
    metadata = parse_gguf_metadata(path)
    metadata["file_size_bytes"] = path.stat().st_size

    missing_cache = estimate_from_gguf_metadata(metadata, _runtime(cache_type_k=None))
    missing_overhead = estimate_from_gguf_metadata(
        metadata, _runtime(runtime_overhead_bytes=None)
    )
    missing_vram = estimate_from_gguf_metadata(metadata, _runtime(free_vram_bytes=None))

    for result in (missing_cache, missing_overhead, missing_vram):
        assert result["status"] == "unknown"
        assert result["components"]["estimated_total_bytes"] is None

    assert any("cache_type_k" in reason.lower() for reason in missing_cache["reasons"])
    assert any("runtime_overhead" in reason.lower() for reason in missing_overhead["reasons"])
    assert any("free_vram" in reason.lower() for reason in missing_vram["reasons"])


def test_estimate_from_metadata_scores_dense_full_offload(tmp_path: Path) -> None:
    path = tmp_path / "tiny.gguf"
    write_gguf_kv(path, _dense_llama_items())
    metadata = parse_gguf_metadata(path)
    metadata["size_bytes"] = path.stat().st_size

    result = estimate_from_gguf_metadata(metadata, _runtime())

    # 2 layers * 8 tokens * 2 KV heads * (4+4) * 2 bytes = 512
    assert result["status"] == "advisory_within_reported_budget"
    assert result["components"]["kv_cache_bytes"] == 512
    assert result["components"]["weight_proxy_bytes"] == path.stat().st_size


def test_estimate_from_metadata_rejects_repeating_layer_only_offload(tmp_path: Path) -> None:
    path = tmp_path / "tiny.gguf"
    write_gguf_kv(path, _dense_llama_items())
    metadata = parse_gguf_metadata(path)
    metadata["file_size_bytes"] = path.stat().st_size

    result = estimate_from_gguf_metadata(metadata, _runtime(n_gpu_layers=2))

    assert result["status"] == "unknown"
    joined = " ".join(result["reasons"]).lower()
    assert "offload" in joined or "output" in joined or "repeating" in joined


def test_direct_estimator_treats_n_gpu_layers_equal_to_n_layers_as_not_full_offload() -> None:
    result = estimate_gpu_memory(
        {
            "architecture": "llama",
            "file_size_bytes": 4096,
            "n_layers": 32,
            "allocated_context": 4096,
            "n_kv_heads": 8,
            "key_length": 128,
            "value_length": 128,
            "cache_type_k": "f16",
            "cache_type_v": "f16",
            "n_gpu_layers": 32,
            "adapter_bytes": 0,
            "runtime_overhead_bytes": 256 * 1024 * 1024,
            "reserve_bytes": 512 * 1024 * 1024,
            "free_vram_bytes": 16 * 1024 * 1024 * 1024,
        }
    )

    assert result["status"] == "unknown"
    joined = " ".join(result["reasons"]).lower()
    assert "offload" in joined or "output" in joined or "repeating" in joined


def test_compact_string_array(tmp_path: Path) -> None:
    path = tmp_path / "strings.gguf"
    header = struct.pack("<4sIQQ", b"GGUF", 3, 0, 1)
    key = struct.pack("<Q1sIIQ", 1, b"x", 9, 8, 8)
    path.write_bytes((header + key + struct.pack("<Q1s", 1, b"a") * 8).ljust(128, b"\0"))
    assert parse_gguf_metadata(path)["x"] == ["a"] * 8


def test_array_budget_is_shared(tmp_path: Path, monkeypatch) -> None:
    from app import discovery
    monkeypatch.setattr(discovery, "MAX_GGUF_ARRAY_ITEMS", 3, raising=False)
    path = tmp_path / "arrays.gguf"
    header = struct.pack("<4sIQQ", b"GGUF", 3, 0, 2)
    path.write_bytes(header + b"".join(
        struct.pack("<Q1sIIQBB", 1, key, 9, 0, 2, 1, 2) for key in (b"x", b"y")
    ))
    assert parse_gguf_metadata(path) == {}
