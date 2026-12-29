"""Public /api/settings contract for advisory memory-estimate assumptions."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.main import create_app


GGUF_MAGIC = b"GGUF"
FREE_VRAM = 16 * 1024 * 1024 * 1024
MAX_SAFE_INTEGER = 2**53 - 1
ADVISORY_KEYS = (
    "memory_estimate_cache_type_k",
    "memory_estimate_cache_type_v",
    "memory_estimate_runtime_overhead_bytes",
    "memory_estimate_reserve_bytes",
)
PUBLIC_SETTINGS_KEYS = (
    "hf_opt_in",
    "file_tools_enabled",
    "vllm_opt_in",
    "setup_complete",
    "skill_router_enabled",
    *ADVISORY_KEYS,
)


def _encode_string(value: str) -> bytes:
    encoded = value.encode() + b"\x00"
    return struct.pack("<Q", len(encoded)) + encoded


def write_gguf_kv(path: Path, items: list[tuple[str, str, object]]) -> None:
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
        else:
            raise AssertionError(f"unsupported fixture kind: {kind}")
    path.write_bytes(header)


def _dense_llama_items() -> list[tuple[str, str, object]]:
    return [
        ("general.architecture", "str", "llama"),
        ("llama.block_count", "u32", 2),
        ("llama.embedding_length", "u32", 16),
        ("llama.attention.head_count", "u32", 4),
        ("llama.attention.head_count_kv", "u32", 2),
        ("llama.attention.key_length", "u32", 4),
        ("llama.attention.value_length", "u32", 4),
    ]


def make_app(tmp_path: Path):
    return create_app(tmp_path / "model-freedom.db", serve_frontend=False)


def stub_vram(monkeypatch: Any, *, free_bytes: int | None = FREE_VRAM) -> None:
    payload = {
        "available": free_bytes is not None,
        "name": "Test GPU" if free_bytes is not None else None,
        "total_bytes": free_bytes,
        "free_bytes": free_bytes,
        "detail": "Test GPU" if free_bytes is not None else "nvidia-smi is not available",
    }
    monkeypatch.setattr("app.resources.vram_status", lambda: payload)
    monkeypatch.setattr("app.routers.core.vram_status", lambda: payload)


def advisory_payload(settings: dict[str, Any]) -> dict[str, Any]:
    return {key: settings[key] for key in ADVISORY_KEYS}


def test_get_settings_returns_unset_advisory_keys_as_null(tmp_path: Path) -> None:
    client = TestClient(make_app(tmp_path))

    settings = client.get("/api/settings").json()

    for key in ADVISORY_KEYS:
        assert key in settings
        assert settings[key] is None
    assert settings["hf_opt_in"] is False
    assert settings["file_tools_enabled"] is False


def test_post_settings_persists_advisory_values_including_zero(tmp_path: Path) -> None:
    client = TestClient(make_app(tmp_path))

    response = client.post(
        "/api/settings",
        json={
            "memory_estimate_cache_type_k": "f16",
            "memory_estimate_cache_type_v": "q8_0",
            "memory_estimate_runtime_overhead_bytes": 0,
            "memory_estimate_reserve_bytes": 0,
        },
    )

    assert response.status_code == 200, response.text
    settings = response.json()
    assert settings["memory_estimate_cache_type_k"] == "f16"
    assert settings["memory_estimate_cache_type_v"] == "q8_0"
    assert settings["memory_estimate_runtime_overhead_bytes"] == 0
    assert settings["memory_estimate_reserve_bytes"] == 0
    assert client.get("/api/settings").json() == settings


def test_partial_advisory_update_preserves_other_settings(tmp_path: Path) -> None:
    client = TestClient(make_app(tmp_path))
    client.post(
        "/api/settings",
        json={
            "hf_opt_in": True,
            "file_tools_enabled": True,
            "memory_estimate_cache_type_k": "f16",
            "memory_estimate_cache_type_v": "bf16",
            "memory_estimate_runtime_overhead_bytes": 1024,
            "memory_estimate_reserve_bytes": 2048,
        },
    )

    response = client.post(
        "/api/settings",
        json={"memory_estimate_cache_type_k": "f32"},
    )

    assert response.status_code == 200, response.text
    settings = client.get("/api/settings").json()
    assert settings["memory_estimate_cache_type_k"] == "f32"
    assert settings["memory_estimate_cache_type_v"] == "bf16"
    assert settings["memory_estimate_runtime_overhead_bytes"] == 1024
    assert settings["memory_estimate_reserve_bytes"] == 2048
    assert settings["hf_opt_in"] is True
    assert settings["file_tools_enabled"] is True


def test_invalid_advisory_update_is_rejected_before_any_write(tmp_path: Path) -> None:
    client = TestClient(make_app(tmp_path))
    client.post(
        "/api/settings",
        json={
            "file_tools_enabled": False,
            "memory_estimate_cache_type_k": "f16",
            "memory_estimate_cache_type_v": "f16",
            "memory_estimate_runtime_overhead_bytes": 1024,
            "memory_estimate_reserve_bytes": 2048,
        },
    )
    before = client.get("/api/settings").json()

    invalid_payloads = [
        {"file_tools_enabled": True, "memory_estimate_runtime_overhead_bytes": True},
        {"file_tools_enabled": True, "memory_estimate_reserve_bytes": False},
        {"file_tools_enabled": True, "memory_estimate_runtime_overhead_bytes": 1.5},
        {"file_tools_enabled": True, "memory_estimate_reserve_bytes": 2.0},
        {"file_tools_enabled": True, "memory_estimate_runtime_overhead_bytes": -1},
        {"file_tools_enabled": True, "memory_estimate_reserve_bytes": MAX_SAFE_INTEGER + 1},
        {"file_tools_enabled": True, "memory_estimate_cache_type_k": "iq4_nl"},
        {"file_tools_enabled": True, "memory_estimate_cache_type_v": "Q4_K"},
        {"file_tools_enabled": True, "memory_estimate_cache_type_k": 16},
        {"file_tools_enabled": True, "memory_estimate_cache_type_v": ""},
        {"file_tools_enabled": True, "memory_estimate_runtime_overhead_bytes": "1024"},
        {"file_tools_enabled": True, "memory_estimate_cache_type_k": True},
        {"file_tools_enabled": True, "memory_estimate_cache_type_v": "   "},
    ]
    for payload in invalid_payloads:
        response = client.post("/api/settings", json=payload)
        assert response.status_code == 422, payload
        assert client.get("/api/settings").json() == before


def test_advisory_settings_survive_reopen_and_can_be_cleared(tmp_path: Path) -> None:
    db_path = tmp_path / "model-freedom.db"
    client = TestClient(create_app(db_path, serve_frontend=False))
    client.post(
        "/api/settings",
        json={
            "vllm_opt_in": True,
            "memory_estimate_cache_type_k": "q4_0",
            "memory_estimate_cache_type_v": "q4_0",
            "memory_estimate_runtime_overhead_bytes": MAX_SAFE_INTEGER,
            "memory_estimate_reserve_bytes": 4096,
        },
    )

    reopened = TestClient(create_app(db_path, serve_frontend=False))
    persisted = reopened.get("/api/settings").json()
    assert persisted["memory_estimate_cache_type_k"] == "q4_0"
    assert persisted["memory_estimate_cache_type_v"] == "q4_0"
    assert persisted["memory_estimate_runtime_overhead_bytes"] == MAX_SAFE_INTEGER
    assert persisted["memory_estimate_reserve_bytes"] == 4096
    assert persisted["vllm_opt_in"] is True

    cleared = reopened.post(
        "/api/settings",
        json={
            "memory_estimate_cache_type_k": None,
            "memory_estimate_cache_type_v": None,
            "memory_estimate_runtime_overhead_bytes": None,
            "memory_estimate_reserve_bytes": None,
        },
    )
    assert cleared.status_code == 200, cleared.text
    settings = reopened.get("/api/settings").json()
    assert advisory_payload(settings) == {key: None for key in ADVISORY_KEYS}
    assert settings["vllm_opt_in"] is True

    reopened.post(
        "/api/settings",
        json={
            "memory_estimate_cache_type_k": "f16",
            "memory_estimate_cache_type_v": "f16",
            "memory_estimate_runtime_overhead_bytes": 0,
            "memory_estimate_reserve_bytes": 2048,
        },
    )
    empty = reopened.post("/api/settings", json={})
    assert empty.status_code == 200, empty.text
    preserved = reopened.get("/api/settings").json()
    assert preserved["memory_estimate_cache_type_k"] == "f16"
    assert preserved["memory_estimate_runtime_overhead_bytes"] == 0
    assert preserved["memory_estimate_reserve_bytes"] == 2048

    partial_clear = reopened.post(
        "/api/settings",
        json={"memory_estimate_reserve_bytes": None},
    )
    assert partial_clear.status_code == 200, partial_clear.text
    after_clear = reopened.get("/api/settings").json()
    assert after_clear["memory_estimate_reserve_bytes"] is None
    assert after_clear["memory_estimate_cache_type_k"] == "f16"
    assert after_clear["memory_estimate_cache_type_v"] == "f16"
    assert after_clear["memory_estimate_runtime_overhead_bytes"] == 0
    assert after_clear["vllm_opt_in"] is True


def test_existing_settings_clients_remain_compatible(tmp_path: Path) -> None:
    client = TestClient(make_app(tmp_path))
    client.post(
        "/api/settings",
        json={
            "memory_estimate_cache_type_k": "f16",
            "memory_estimate_cache_type_v": "f16",
            "memory_estimate_runtime_overhead_bytes": 1024,
            "memory_estimate_reserve_bytes": 2048,
        },
    )

    payloads = [
        {"file_tools_enabled": True},
        {"hf_opt_in": True},
        {"skill_router_enabled": False},
        {
            "hf_opt_in": True,
            "file_tools_enabled": True,
            "vllm_opt_in": True,
        },
    ]
    for payload in payloads:
        response = client.post("/api/settings", json=payload)
        assert response.status_code == 200, response.text
        body = response.json()
        for key, value in payload.items():
            assert body[key] is value
        assert body["memory_estimate_cache_type_k"] == "f16"
        assert body["memory_estimate_cache_type_v"] == "f16"
        assert body["memory_estimate_runtime_overhead_bytes"] == 1024
        assert body["memory_estimate_reserve_bytes"] == 2048


def test_public_settings_feed_memory_estimate_for_discovered_gguf(
    tmp_path: Path, monkeypatch
) -> None:
    app = make_app(tmp_path)
    client = TestClient(app)
    model = tmp_path / "tiny.gguf"
    write_gguf_kv(model, _dense_llama_items())
    registered = client.post("/api/models/register", json={"path": str(model)})
    assert registered.status_code == 200, registered.text
    path = str(model.resolve())
    stub_vram(monkeypatch)

    unset = client.post(
        "/api/models/memory-estimate",
        json={"model_path": path, "n_ctx": 8, "n_gpu_layers": -1},
    )
    assert unset.status_code == 200, unset.text
    assert unset.json()["status"] == "unknown"

    before_inference = client.get("/api/inference/status").json()
    saved = client.post(
        "/api/settings",
        json={
            "memory_estimate_cache_type_k": "f16",
            "memory_estimate_cache_type_v": "f16",
            "memory_estimate_runtime_overhead_bytes": 1024,
            "memory_estimate_reserve_bytes": 2048,
        },
    )
    assert saved.status_code == 200, saved.text
    assert client.get("/api/inference/status").json() == before_inference
    assert app.state.inference.model_path in {None, ""}

    estimated = client.post(
        "/api/models/memory-estimate",
        json={"model_path": path, "n_ctx": 8, "n_gpu_layers": -1},
    )
    assert estimated.status_code == 200, estimated.text
    payload = estimated.json()
    assert payload["status"] == "advisory_within_reported_budget"
    assert payload["reasons"] == []
    assert payload["components"]["kv_cache_bytes"] == 2 * 8 * 2 * (4 + 4) * 2
    assert payload["free_vram_bytes"] == FREE_VRAM
    assert payload["advisory_headroom_bytes"] == FREE_VRAM - payload["components"]["estimated_total_bytes"]
    assert payload["traced"]["cache_type_k"] == "f16"
    assert payload["traced"]["runtime_overhead_bytes"] == 1024
    assert payload["traced"]["reserve_bytes"] == 2048

    app.state.inference.model_path = path
    resident = client.post(
        "/api/models/memory-estimate",
        json={"model_path": path, "n_ctx": 8, "n_gpu_layers": -1},
    )
    assert resident.status_code == 200, resident.text
    resident_payload = resident.json()
    assert resident_payload["status"] == "unknown"
    assert resident_payload["advisory_headroom_bytes"] is None
    assert any("resident" in reason.lower() for reason in resident_payload["reasons"])
    encoded = json.dumps(resident_payload)
    assert "tokenizer" not in encoded


def test_post_settings_update_and_clear_returns_committed_snapshot(tmp_path: Path) -> None:
    client = TestClient(make_app(tmp_path))
    initial = client.post(
        "/api/settings",
        json={
            "hf_opt_in": True,
            "memory_estimate_cache_type_k": "f16",
            "memory_estimate_cache_type_v": "q8_0",
            "memory_estimate_runtime_overhead_bytes": 1024,
            "memory_estimate_reserve_bytes": 2048,
        },
    )
    assert initial.status_code == 200, initial.text

    response = client.post(
        "/api/settings",
        json={
            "memory_estimate_cache_type_k": "f32",
            "memory_estimate_cache_type_v": None,
            "memory_estimate_runtime_overhead_bytes": 4096,
            "memory_estimate_reserve_bytes": None,
        },
    )

    assert response.status_code == 200, response.text
    settings = response.json()
    assert settings["memory_estimate_cache_type_k"] == "f32"
    assert settings["memory_estimate_cache_type_v"] is None
    assert settings["memory_estimate_runtime_overhead_bytes"] == 4096
    assert settings["memory_estimate_reserve_bytes"] is None
    assert settings["hf_opt_in"] is True
    assert client.get("/api/settings").json() == settings


def test_get_settings_reads_one_coherent_snapshot(
    tmp_path: Path, monkeypatch: Any
) -> None:
    app = make_app(tmp_path)
    client = TestClient(app)
    store = app.state.store
    client.post(
        "/api/settings",
        json={
            "hf_opt_in": True,
            "skill_router_enabled": False,
            "memory_estimate_cache_type_k": "f16",
            "memory_estimate_runtime_overhead_bytes": 1024,
            "memory_estimate_reserve_bytes": 2048,
        },
    )
    original_snapshot = store.get_settings
    snapshots: list[list[str]] = []

    def spy_snapshot(keys: Any) -> dict[str, Any]:
        snapshots.append(list(keys))
        return original_snapshot(keys)

    def reject_single_key_read(key: str, default: Any = None) -> Any:
        raise AssertionError(f"GET /settings must not read key individually: {key}")

    monkeypatch.setattr(store, "get_settings", spy_snapshot)
    monkeypatch.setattr(store, "get_setting", reject_single_key_read)

    settings = client.get("/api/settings").json()

    assert len(snapshots) == 1
    assert sorted(snapshots[0]) == sorted(PUBLIC_SETTINGS_KEYS)
    assert settings["hf_opt_in"] is True
    assert settings["memory_estimate_cache_type_k"] == "f16"
    assert settings["memory_estimate_runtime_overhead_bytes"] == 1024
    assert settings["memory_estimate_reserve_bytes"] == 2048
    assert settings["skill_router_enabled"] is False


def test_memory_estimate_reads_one_advisory_settings_snapshot(
    tmp_path: Path, monkeypatch: Any
) -> None:
    app = make_app(tmp_path)
    client = TestClient(app)
    store = app.state.store
    model = tmp_path / "tiny.gguf"
    write_gguf_kv(model, _dense_llama_items())
    registered = client.post("/api/models/register", json={"path": str(model)})
    assert registered.status_code == 200, registered.text
    for key, value in {
        "memory_estimate_cache_type_k": "f16",
        "memory_estimate_cache_type_v": "f16",
        "memory_estimate_runtime_overhead_bytes": 1024,
        "memory_estimate_reserve_bytes": 2048,
    }.items():
        store.set_setting(key, value)
    stub_vram(monkeypatch)

    original_snapshot = store.get_settings
    original_get = store.get_setting
    snapshots: list[list[str]] = []
    single_reads: list[str] = []

    def spy_snapshot(keys: Any) -> dict[str, Any]:
        snapshots.append(list(keys))
        return original_snapshot(keys)

    def spy_get(key: str, default: Any = None) -> Any:
        single_reads.append(key)
        return original_get(key, default)

    monkeypatch.setattr(store, "get_settings", spy_snapshot)
    monkeypatch.setattr(store, "get_setting", spy_get)

    response = client.post(
        "/api/models/memory-estimate",
        json={"model_path": str(model.resolve()), "n_ctx": 8, "n_gpu_layers": -1},
    )

    assert response.status_code == 200, response.text
    assert response.json()["status"] == "advisory_within_reported_budget"
    advisory_snapshots = [
        keys for keys in snapshots if set(keys) == set(ADVISORY_KEYS)
    ]
    assert len(advisory_snapshots) == 1
    assert not any(key in ADVISORY_KEYS for key in single_reads)
