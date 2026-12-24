import os
import struct
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


def write_gguf(path: Path) -> None:
    key = "general.architecture"
    value = "llama"
    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<I", 3)
    header += struct.pack("<Q", 1)
    header += struct.pack("<Q", 1)
    header += struct.pack("<Q", len(key) + 1) + key.encode() + b"\x00"
    header += struct.pack("<I", 8)
    header += struct.pack("<Q", len(value) + 1) + value.encode() + b"\x00"
    path.write_bytes(header)


def test_hf_cache_snapshot_symlink_keeps_real_filename(tmp_path: Path) -> None:
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    blobs = hub / "models--org--demo" / "blobs"
    snapshot = hub / "models--org--demo" / "snapshots" / "abc123"
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)

    blob = blobs / "deadbeefsha"
    write_gguf(blob)
    link = snapshot / "demo-Q4_K_M.gguf"
    os.symlink(blob, link)

    client = TestClient(create_app(tmp_path / "model-freedom.db", serve_frontend=False))
    models = client.get("/api/models").json()

    match = [item for item in models if item["name"] == "demo-Q4_K_M.gguf"]
    assert len(match) == 1, models
    assert match[0]["path"] == str(link)
    assert match[0]["metadata"]["quantization"] == "Q4_K_M"

    # The snapshot path must still be loadable (resolves under the auto dir).
    loaded = client.post(
        "/api/inference/load",
        json={
            "model_path": match[0]["path"],
            "parameters": {},
            "loras": [],
            "backend": "llama_cpp_inprocess",
        },
    )
    # llama-cpp-python may be absent; the path-confinement check must pass 403/400 is not expected.
    assert loaded.status_code not in (400, 403), loaded.text
