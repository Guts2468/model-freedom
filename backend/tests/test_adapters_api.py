import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


def make_client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(tmp_path / "model-freedom.db", serve_frontend=False))


def write_peft_dir(path: Path) -> None:
    path.mkdir()
    (path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "local-base", "r": 16, "peft_type": "LORA"}),
        encoding="utf-8",
    )
    (path / "adapter_model.safetensors").write_bytes(b"peft")


def test_import_peft_adapter_records_inventory(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    roots = tmp_path / "roots"
    roots.mkdir()
    peft = roots / "writer-peft"
    write_peft_dir(peft)
    client.post("/api/scan-roots", json={"path": str(roots)})

    response = client.post(
        "/api/adapters",
        json={
            "name": "writer-v1",
            "path": str(peft),
            "role": "writer",
            "base_model": "local-base",
            "format": "peft_safetensors",
        },
    )

    assert response.status_code == 201
    body = response.json()
    assert body["name"] == "writer-v1"
    assert body["role"] == "writer"
    assert body["format"] == "peft_safetensors"
    assert body["rank"] == 16
    assert body["hash"]
    listed = client.get("/api/adapters").json()
    assert len(listed) == 1
    deleted = client.delete(f"/api/adapters/{body['id']}")
    assert deleted.status_code == 204
    assert client.get("/api/adapters").json() == []


def test_adapter_import_rejects_path_outside_roots(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    roots = tmp_path / "roots"
    roots.mkdir()
    outside = tmp_path / "outside.gguf"
    outside.write_bytes(b"lora")
    client.post("/api/scan-roots", json={"path": str(roots)})

    response = client.post(
        "/api/adapters",
        json={"name": "escape", "path": str(outside), "role": "general", "format": "gguf"},
    )

    assert response.status_code == 400
    assert "outside" in response.json()["detail"].lower()


def test_convert_peft_requires_local_base_config(tmp_path: Path, monkeypatch) -> None:
    client = make_client(tmp_path)
    roots = tmp_path / "roots"
    roots.mkdir()
    peft = roots / "writer-peft"
    write_peft_dir(peft)
    client.post("/api/scan-roots", json={"path": str(roots)})
    created = client.post(
        "/api/adapters",
        json={
            "name": "writer-v1",
            "path": str(peft),
            "role": "writer",
            "base_model": "local-base",
            "format": "peft_safetensors",
        },
    ).json()

    missing = client.post(f"/api/adapters/{created['id']}/convert", json={})
    assert missing.status_code == 400

    captured: dict[str, list[str]] = {}

    def fake_convert(command: list[str]) -> None:
        captured["command"] = command
        Path(command[command.index("--outfile") + 1]).write_bytes(b"gguf-lora")

    # Do not depend on convert_lora_to_gguf.py being installed on the host.
    stub_script = roots / "convert_lora_to_gguf.py"
    stub_script.write_text("# stub\n", encoding="utf-8")
    monkeypatch.setattr("app.adapters.find_convert_script", lambda: stub_script)
    monkeypatch.setattr("app.adapters.run_convert", fake_convert)
    base_config = roots / "base-config"
    base_config.mkdir()
    (base_config / "config.json").write_text("{}", encoding="utf-8")
    converted = client.post(
        f"/api/adapters/{created['id']}/convert",
        json={"base_config_dir": str(base_config), "outfile": str(roots / "writer.gguf")},
    )
    assert converted.status_code == 200
    command = captured["command"]
    assert "--base" in command
    assert str(base_config) in command
    assert "--outfile" in command
    assert "huggingface" not in " ".join(command).lower()
    assert converted.json()["format"] == "gguf"


def test_adapter_format_must_match_backend(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    roots = tmp_path / "roots"
    roots.mkdir()
    peft = roots / "writer-peft"
    write_peft_dir(peft)
    client.post("/api/scan-roots", json={"path": str(roots)})
    created = client.post(
        "/api/adapters",
        json={
            "name": "writer-v1",
            "path": str(peft),
            "role": "critic",
            "format": "peft_safetensors",
        },
    ).json()

    response = client.post(
        "/api/adapters/validate",
        json={"adapter_id": created["id"], "backend": "llama_server", "base_model": "local-base"},
    )
    assert response.status_code == 400
