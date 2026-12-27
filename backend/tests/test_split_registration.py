"""Split GGUF family validation, fit classification, and advisory safety."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


def _client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(tmp_path / "model-freedom.db", serve_frontend=False))


def _write(path: Path, content: bytes = b"gguf") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _shard(
    folder: Path,
    basename: str,
    index: int,
    total: int,
    content: bytes = b"gguf",
    suffix: str = ".gguf",
) -> Path:
    return _write(folder / f"{basename}-{index:05d}-of-{total:05d}{suffix}", content)


def _assert_no_partial_registration(client: TestClient) -> None:
    assert client.get("/api/models").json() == []
    assert client.get("/api/scan-roots").json()["roots"] == []


def test_complete_split_family_registers_first_shard(tmp_path: Path) -> None:
    folder = tmp_path / "split"
    _shard(folder, "big-Q4_K_M", 1, 2, b"a" * 10)
    _shard(folder, "big-Q4_K_M", 2, 2, b"b" * 20)
    client = _client(tmp_path)

    response = client.post("/api/models/register", json={"path": str(folder)})

    assert response.status_code == 200, response.text
    assert response.json()["model"]["name"] == "big-Q4_K_M-00001-of-00002.gguf"
    assert len(client.get("/api/models").json()) == 1


def test_incomplete_split_family_is_rejected_without_registration(tmp_path: Path) -> None:
    folder = tmp_path / "split"
    _shard(folder, "big", 1, 3)
    _shard(folder, "big", 2, 3)
    client = _client(tmp_path)

    response = client.post("/api/models/register", json={"path": str(folder)})

    assert response.status_code == 422, response.text
    _assert_no_partial_registration(client)


def test_duplicate_shard_is_rejected_without_registration(tmp_path: Path) -> None:
    folder = tmp_path / "split"
    _shard(folder, "big", 1, 2)
    _write(folder / "big-00001-of-00002.GGUF", b"dup")
    client = _client(tmp_path)

    response = client.post("/api/models/register", json={"path": str(folder)})

    assert response.status_code == 422, response.text
    _assert_no_partial_registration(client)


@pytest.mark.parametrize(
    "filenames",
    [
        ["big-00001-of-00002.gguf", "big-00002-of-00003.gguf"],
        ["big-00000-of-00002.gguf", "big-00002-of-00002.gguf"],
        ["big-00001-of-00002.gguf", "big-00003-of-00002.gguf"],
        ["big-00001-of-00002.gguf", "other-00002-of-00002.gguf"],
        ["big-00001-of-00000.gguf"],
        ["big-00001-of-99999.gguf"],
    ],
)
def test_inconsistent_zero_or_out_of_range_parts_are_rejected(
    tmp_path: Path, filenames: list[str]
) -> None:
    folder = tmp_path / "split"
    for name in filenames:
        _write(folder / name)
    client = _client(tmp_path)

    response = client.post("/api/models/register", json={"path": str(folder)})

    assert response.status_code == 422, response.text
    _assert_no_partial_registration(client)


def test_split_family_across_folders_is_rejected(tmp_path: Path) -> None:
    folder = tmp_path / "split"
    nested = folder / "nested"
    _shard(folder, "big", 1, 2)
    _shard(nested, "big", 2, 2)
    client = _client(tmp_path)

    response = client.post("/api/models/register", json={"path": str(folder)})

    assert response.status_code == 422, response.text
    _assert_no_partial_registration(client)


def test_uppercase_suffixes_and_case_insensitive_split_marker(tmp_path: Path) -> None:
    folder = tmp_path / "split"
    _write(folder / "BIG-00001-OF-00002.GGUF", b"a")
    _write(folder / "BIG-00002-OF-00002.GGUF", b"b")
    client = _client(tmp_path)

    response = client.post("/api/models/register", json={"path": str(folder)})

    assert response.status_code == 200, response.text
    assert response.json()["model"]["name"] == "BIG-00001-OF-00002.GGUF"


def test_helpers_excluded_and_ambiguous_folder_still_rejected(tmp_path: Path) -> None:
    folder = tmp_path / "split"
    _shard(folder, "big", 1, 2)
    _shard(folder, "big", 2, 2)
    _write(folder / "mmproj-model-f16.gguf")
    _write(folder / "adapter-lora.gguf")
    client = _client(tmp_path)

    assert client.post("/api/models/register", json={"path": str(folder)}).status_code == 200

    _write(folder / "another.gguf")
    ambiguous = client.post("/api/models/register", json={"path": str(folder)})
    assert ambiguous.status_code == 422
    assert "GGUF models" in ambiguous.json()["detail"]


def test_split_fit_never_uses_first_shard_size_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "split"
    first = _shard(folder, "big", 1, 2, b"a" * 1024)
    _shard(folder, "big", 2, 2, b"b" * (100 * 1024 * 1024))
    client = _client(tmp_path)
    assert client.post("/api/models/register", json={"path": str(folder)}).status_code == 200

    monkeypatch.setattr(
        "app.routers.core.device_status",
        lambda: {"ram": {"total_bytes": 1 << 40, "available_bytes": 1 << 40}, "vram": {}},
    )
    models = client.get("/api/models").json()

    assert len(models) == 1
    assert models[0]["path"] == str(first.resolve())
    assert models[0]["fit"] == "unknown"


def _encode_string(value: str) -> bytes:
    encoded = value.encode() + b"\x00"
    return struct.pack("<Q", len(encoded)) + encoded


def _write_dense_gguf(path: Path) -> None:
    items: list[tuple[str, int, Any]] = [
        ("general.architecture", 8, "llama"),
        ("llama.block_count", 4, 2),
        ("llama.embedding_length", 4, 16),
        ("llama.attention.head_count", 4, 4),
        ("llama.attention.head_count_kv", 4, 2),
        ("llama.attention.key_length", 4, 4),
        ("llama.attention.value_length", 4, 4),
    ]
    header = bytearray(b"GGUF")
    header += struct.pack("<IQQ", 3, 0, len(items))
    for key, kind, value in items:
        header += _encode_string(key)
        header += struct.pack("<I", kind)
        if kind == 8:
            header += _encode_string(str(value))
        else:
            header += struct.pack("<I", int(value))
    path.write_bytes(header)


def test_complete_split_family_still_has_unknown_advisory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "split"
    first = _shard(folder, "dense", 1, 2)
    _shard(folder, "dense", 2, 2)
    _write_dense_gguf(first)
    app = create_app(tmp_path / "model-freedom.db", serve_frontend=False)
    client = TestClient(app)
    assert client.post("/api/models/register", json={"path": str(folder)}).status_code == 200
    store = app.state.store
    store.set_setting("memory_estimate_cache_type_k", "f16")
    store.set_setting("memory_estimate_cache_type_v", "f16")
    store.set_setting("memory_estimate_runtime_overhead_bytes", 1024)
    store.set_setting("memory_estimate_reserve_bytes", 2048)
    monkeypatch.setattr(
        "app.resources.vram_status",
        lambda: {
            "available": True,
            "name": "Test GPU",
            "total_bytes": 16 * 1024**3,
            "free_bytes": 16 * 1024**3,
            "detail": "Test GPU",
        },
    )

    result = client.post(
        "/api/models/memory-estimate",
        json={"model_path": str(first.resolve()), "n_ctx": 8, "n_gpu_layers": -1},
    ).json()

    assert result["status"] == "unknown"
    assert result["advisory_headroom_bytes"] is None
    assert any("shard" in reason.lower() for reason in result["reasons"])


def test_bounded_traversal_does_not_follow_symlink_loops(tmp_path: Path) -> None:
    folder = tmp_path / "split"
    _shard(folder, "big", 1, 2)
    _shard(folder, "big", 2, 2)
    (folder / "loop").symlink_to(folder, target_is_directory=True)
    client = _client(tmp_path)

    response = client.post("/api/models/register", json={"path": str(folder)})

    assert response.status_code == 200, response.text
    assert response.json()["model"]["name"] == "big-00001-of-00002.gguf"


def test_scan_limit_counts_empty_directories(tmp_path: Path, monkeypatch) -> None:
    from app.routers import core

    monkeypatch.setattr(core, "_MAX_FOLDER_SCAN_ENTRIES", 2)
    folder = tmp_path / "models"
    _write(folder / "single.gguf")
    for name in ("a", "b"):
        (folder / name).mkdir()
    with pytest.raises(ValueError, match="scan limit"):
        core.resolve_model_folder(folder)


def test_link_cannot_supply_missing_shard(tmp_path: Path) -> None:
    folder = tmp_path / "split"
    _shard(folder, "big", 1, 2)
    try:
        (folder / "big-00002-of-00002.gguf").symlink_to(_write(tmp_path / "outside.gguf"))
    except OSError:
        pytest.skip("Symlink creation unavailable")
    client = _client(tmp_path)
    response = client.post("/api/models/register", json={"path": str(folder)})
    assert response.status_code == 422
    _assert_no_partial_registration(client)

def test_singleton_shard_suffix_is_not_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.routers.core import is_split_gguf_name

    assert not is_split_gguf_name("dense-00001-of-00001.gguf")
    model = tmp_path / "dense-00001-of-00001.gguf"
    _write_dense_gguf(model)
    client = _client(tmp_path)
    assert client.post("/api/models/register", json={"path": str(model)}).status_code == 200

    models = client.get("/api/models").json()
    assert len(models) == 1
    assert models[0]["fit"] != "unknown"

    monkeypatch.setattr(
        "app.routers.core.device_status",
        lambda: {"ram": {"total_bytes": 1 << 40, "available_bytes": 1 << 40}, "vram": {}},
    )
    models = client.get("/api/models").json()
    assert models[0]["fit"] != "unknown"



def test_invalid_singleton_shard_part_is_rejected(tmp_path: Path) -> None:
    folder = tmp_path / "models"
    _write(folder / "dense-00002-of-00001.gguf")
    client = _client(tmp_path)

    response = client.post("/api/models/register", json={"path": str(folder)})

    assert response.status_code == 422, response.text
    _assert_no_partial_registration(client)
