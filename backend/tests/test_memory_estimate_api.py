"""Read-only POST /api/models/memory-estimate contract tests."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.main import create_app


GGUF_MAGIC = b"GGUF"
CONTRACT_STATUSES = {"unknown", "insufficient_memory", "advisory_within_reported_budget"}
FREE_VRAM = 16 * 1024 * 1024 * 1024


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
        elif kind == "str_arr":
            values = list(value)  # type: ignore[arg-type]
            header += struct.pack("<I", 9)
            header += struct.pack("<I", 8)
            header += struct.pack("<Q", len(values))
            for item in values:
                header += _encode_string(str(item))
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
        gguf_key = key.replace("__", ".")
        if value is None:
            values.pop(gguf_key, None)
            continue
        if isinstance(value, list):
            values[gguf_key] = ("str_arr", value)
        elif isinstance(value, str):
            values[gguf_key] = ("str", value)
        else:
            values[gguf_key] = ("u32", value)
    return [(key, kind, value) for key, (kind, value) in values.items()]


def make_app(tmp_path: Path):
    return create_app(tmp_path / "model-freedom.db", serve_frontend=False)


def register_model(client: TestClient, path: Path) -> str:
    response = client.post("/api/models/register", json={"path": str(path)})
    assert response.status_code == 200, response.text
    return str(path.resolve())


def enable_estimate_settings(app: Any) -> None:
    store = app.state.store
    store.set_setting("memory_estimate_cache_type_k", "f16")
    store.set_setting("memory_estimate_cache_type_v", "f16")
    store.set_setting("memory_estimate_runtime_overhead_bytes", 1024)
    store.set_setting("memory_estimate_reserve_bytes", 2048)


def stub_vram(monkeypatch: Any, *, free_bytes: int | None = FREE_VRAM, available: bool = True) -> None:
    payload = {
        "available": available,
        "name": "Test GPU" if available else None,
        "total_bytes": free_bytes,
        "free_bytes": free_bytes,
        "detail": "Test GPU" if available else "nvidia-smi is not available",
    }
    monkeypatch.setattr("app.resources.vram_status", lambda: payload)
    monkeypatch.setattr("app.routers.core.vram_status", lambda: payload)


def snapshot_state(client: TestClient, app: Any) -> dict[str, Any]:
    return {
        "settings": client.get("/api/settings").json(),
        "models": client.get("/api/models").json(),
        "roots": client.get("/api/scan-roots").json(),
        "inference": client.get("/api/inference/status").json(),
        "store_models": app.state.store.list_models(),
    }


def assert_contract(payload: dict[str, Any]) -> None:
    assert payload["status"] in CONTRACT_STATUSES
    assert isinstance(payload["reasons"], list)
    assert all(isinstance(item, str) for item in payload["reasons"])
    components = payload["components"]
    assert isinstance(components, dict)
    for key in ("estimated_total_bytes", "kv_cache_bytes"):
        value = components[key]
        assert value is None or isinstance(value, int)
    for key in ("free_vram_bytes", "advisory_headroom_bytes"):
        value = payload[key]
        assert value is None or isinstance(value, int)
    encoded = json.dumps(payload)
    assert "tokenizer" not in encoded
    assert "gguf_version" not in payload
    assert "metadata" not in payload
    assert "geometry" not in payload


def test_supported_dense_gguf_returns_advisory_contract(tmp_path: Path, monkeypatch) -> None:
    app = make_app(tmp_path)
    client = TestClient(app)
    model = tmp_path / "tiny.gguf"
    write_gguf_kv(model, _dense_llama_items())
    path = register_model(client, model)
    enable_estimate_settings(app)
    stub_vram(monkeypatch)
    before = snapshot_state(client, app)

    response = client.post(
        "/api/models/memory-estimate",
        json={"model_path": path, "n_ctx": 8, "n_gpu_layers": -1},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert_contract(payload)
    assert payload["status"] == "advisory_within_reported_budget"
    assert payload["reasons"] == []
    assert payload["components"]["kv_cache_bytes"] == 2 * 8 * 2 * (4 + 4) * 2
    assert payload["components"]["estimated_total_bytes"] is not None
    assert payload["free_vram_bytes"] == FREE_VRAM
    assert payload["advisory_headroom_bytes"] == FREE_VRAM - payload["components"]["estimated_total_bytes"]
    assert snapshot_state(client, app) == before


def test_unsupported_moe_returns_unknown_with_reasons(tmp_path: Path, monkeypatch) -> None:
    app = make_app(tmp_path)
    client = TestClient(app)
    model = tmp_path / "moe.gguf"
    write_gguf_kv(model, _dense_llama_items(**{"llama.expert_count": 8}))
    path = register_model(client, model)
    enable_estimate_settings(app)
    stub_vram(monkeypatch)

    response = client.post(
        "/api/models/memory-estimate",
        json={"model_path": path, "n_ctx": 8, "n_gpu_layers": -1},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert_contract(payload)
    assert payload["status"] == "unknown"
    assert payload["components"]["estimated_total_bytes"] is None
    assert any("moe" in reason.lower() or "expert" in reason.lower() for reason in payload["reasons"])


def test_missing_runtime_settings_stay_unknown(tmp_path: Path, monkeypatch) -> None:
    app = make_app(tmp_path)
    client = TestClient(app)
    model = tmp_path / "tiny.gguf"
    write_gguf_kv(model, _dense_llama_items())
    path = register_model(client, model)
    stub_vram(monkeypatch)

    response = client.post(
        "/api/models/memory-estimate",
        json={"model_path": path, "n_ctx": 8, "n_gpu_layers": -1},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert_contract(payload)
    assert payload["status"] == "unknown"
    assert payload["components"]["estimated_total_bytes"] is None
    joined = " ".join(payload["reasons"]).lower()
    assert "cache_type_k" in joined
    assert "runtime_overhead" in joined
    assert "reserve" in joined
    assert any("unset" in reason.lower() or "unavailable" in reason.lower() for reason in payload["reasons"])


def test_missing_hardware_returns_unknown(tmp_path: Path, monkeypatch) -> None:
    app = make_app(tmp_path)
    client = TestClient(app)
    model = tmp_path / "tiny.gguf"
    write_gguf_kv(model, _dense_llama_items())
    path = register_model(client, model)
    enable_estimate_settings(app)
    stub_vram(monkeypatch, free_bytes=None, available=False)

    response = client.post(
        "/api/models/memory-estimate",
        json={"model_path": path, "n_ctx": 8, "n_gpu_layers": -1},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert_contract(payload)
    assert payload["status"] == "unknown"
    assert payload["free_vram_bytes"] is None
    assert any("vram" in reason.lower() or "nvidia-smi" in reason.lower() for reason in payload["reasons"])


def test_stale_record_does_not_mutate_scan_results(tmp_path: Path, monkeypatch) -> None:
    app = make_app(tmp_path)
    client = TestClient(app)
    model = tmp_path / "tiny.gguf"
    write_gguf_kv(model, _dense_llama_items())
    path = register_model(client, model)
    enable_estimate_settings(app)
    stub_vram(monkeypatch)
    model.unlink()
    before_models = app.state.store.list_models()

    response = client.post(
        "/api/models/memory-estimate",
        json={"model_path": path, "n_ctx": 8, "n_gpu_layers": -1},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert_contract(payload)
    assert payload["status"] == "unknown"
    assert any("stale" in reason.lower() or "missing" in reason.lower() for reason in payload["reasons"])
    assert app.state.store.list_models() == before_models


def test_path_outside_authorized_roots_is_rejected(tmp_path: Path, monkeypatch) -> None:
    app = make_app(tmp_path)
    client = TestClient(app)
    allowed = tmp_path / "models"
    allowed.mkdir(exist_ok=True)
    write_gguf_kv(allowed / "tiny.gguf", _dense_llama_items())
    register_model(client, allowed / "tiny.gguf")
    outsider = tmp_path / "secret.gguf"
    write_gguf_kv(outsider, _dense_llama_items())
    enable_estimate_settings(app)
    stub_vram(monkeypatch)

    response = client.post(
        "/api/models/memory-estimate",
        json={"model_path": str(outsider.resolve()), "n_ctx": 8, "n_gpu_layers": -1},
    )

    assert response.status_code == 400
    assert "root" in response.json()["detail"].lower() or "outside" in response.json()["detail"].lower()


def test_undiscovered_authorized_path_is_rejected(tmp_path: Path, monkeypatch) -> None:
    app = make_app(tmp_path)
    client = TestClient(app)
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    discovered = models / "tiny.gguf"
    hidden = models / "hidden.gguf"
    write_gguf_kv(discovered, _dense_llama_items())
    write_gguf_kv(hidden, _dense_llama_items())
    register_model(client, discovered)
    enable_estimate_settings(app)
    stub_vram(monkeypatch)

    response = client.post(
        "/api/models/memory-estimate",
        json={"model_path": str(hidden.resolve()), "n_ctx": 8, "n_gpu_layers": -1},
    )

    assert response.status_code in {400, 404}
    detail = str(response.json().get("detail", "")).lower()
    assert "discover" in detail or "not found" in detail or "record" in detail


def test_missing_request_fields_remain_unknown(tmp_path: Path, monkeypatch) -> None:
    app = make_app(tmp_path)
    client = TestClient(app)
    model = tmp_path / "tiny.gguf"
    write_gguf_kv(model, _dense_llama_items())
    path = register_model(client, model)
    enable_estimate_settings(app)
    stub_vram(monkeypatch)

    response = client.post("/api/models/memory-estimate", json={"model_path": path})

    assert response.status_code == 200, response.text
    payload = response.json()
    assert_contract(payload)
    assert payload["status"] == "unknown"
    joined = " ".join(payload["reasons"]).lower()
    assert "n_ctx" in joined
    assert "n_gpu_layers" in joined


def test_response_omits_large_raw_metadata(tmp_path: Path, monkeypatch) -> None:
    app = make_app(tmp_path)
    client = TestClient(app)
    model = tmp_path / "tiny.gguf"
    marker = "RAW_TOKENIZER_MARKER_SHOULD_NOT_LEAK"
    write_gguf_kv(
        model,
        _dense_llama_items(**{"tokenizer.ggml.tokens": [marker, "b", "c"]}),
    )
    path = register_model(client, model)
    enable_estimate_settings(app)
    stub_vram(monkeypatch)

    response = client.post(
        "/api/models/memory-estimate",
        json={"model_path": path, "n_ctx": 8, "n_gpu_layers": -1},
    )

    assert response.status_code == 200, response.text
    assert marker not in response.text
    assert_contract(response.json())


def test_loaded_launch_flags_supply_cache_types_without_inventing_defaults(
    tmp_path: Path, monkeypatch
) -> None:
    app = make_app(tmp_path)
    client = TestClient(app)
    model = tmp_path / "tiny.gguf"
    write_gguf_kv(model, _dense_llama_items())
    path = register_model(client, model)
    app.state.store.set_setting("memory_estimate_runtime_overhead_bytes", 1024)
    app.state.store.set_setting("memory_estimate_reserve_bytes", 2048)
    stub_vram(monkeypatch)
    app.state.inference.model_path = path
    app.state.inference._load_signature = json.dumps(
        {
            "backend": "llama_server",
            "model": path,
            "parameters": {"n_ctx": 8, "n_gpu_layers": -1},
            "adapters": [],
            "port": 18081,
            "launch_flags": ["--cache-type-k", "q8_0", "-ctv", "q8_0"],
        },
        sort_keys=True,
    )

    response = client.post(
        "/api/models/memory-estimate",
        json={"model_path": path, "n_ctx": 32, "n_gpu_layers": -1},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert_contract(payload)
    # q8_0 needs length multiple of 32; key/value length 4 is not aligned.
    assert payload["status"] == "unknown"
    assert any("q8_0" in reason or "block" in reason.lower() or "align" in reason.lower() for reason in payload["reasons"])


def test_resident_model_prevents_double_counting_vram(tmp_path: Path, monkeypatch) -> None:
    app = make_app(tmp_path)
    client = TestClient(app)
    model = tmp_path / "tiny.gguf"
    write_gguf_kv(model, _dense_llama_items())
    path = register_model(client, model)
    enable_estimate_settings(app)
    stub_vram(monkeypatch, free_bytes=1)
    for resident in (path, str(tmp_path / "other.gguf")):
        app.state.inference.model_path = resident
        result = client.post("/api/models/memory-estimate", json={
            "model_path": path, "n_ctx": 8, "n_gpu_layers": -1,
        }).json()
        assert result["status"] == "unknown"
        assert result["advisory_headroom_bytes"] is None
        assert result["components"]["estimated_total_bytes"] > 1
        assert any("resident" in reason for reason in result["reasons"])


def test_first_shard_is_not_the_entire_model(tmp_path: Path, monkeypatch) -> None:
    app = make_app(tmp_path)
    client = TestClient(app)
    model = tmp_path / "tiny-00001-of-00002.gguf"
    write_gguf_kv(model, _dense_llama_items())
    path = register_model(client, model)
    enable_estimate_settings(app)
    stub_vram(monkeypatch)
    result = client.post("/api/models/memory-estimate", json={
        "model_path": path, "n_ctx": 8, "n_gpu_layers": -1,
    }).json()
    assert result["status"] == "unknown"
    assert "shard" in result["reasons"][0]

def test_singleton_shard_suffix_returns_advisory(tmp_path: Path, monkeypatch) -> None:
    """A lone -00001-of-00001.gguf file is not a multi-shard split."""
    app = make_app(tmp_path)
    client = TestClient(app)
    model = tmp_path / "tiny-00001-of-00001.gguf"
    write_gguf_kv(model, _dense_llama_items())
    path = register_model(client, model)
    enable_estimate_settings(app)
    stub_vram(monkeypatch)

    response = client.post(
        "/api/models/memory-estimate",
        json={"model_path": path, "n_ctx": 8, "n_gpu_layers": -1},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert_contract(payload)
    assert payload["status"] == "advisory_within_reported_budget"
    assert not any("shard" in reason.lower() for reason in payload["reasons"])
    assert payload["advisory_headroom_bytes"] is not None
