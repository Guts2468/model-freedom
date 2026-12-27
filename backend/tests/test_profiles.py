from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


def make_client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(tmp_path / "model-freedom.db", serve_frontend=False))


def profile_payload() -> dict:
    return {
        "name": "Reasoning",
        "model_path": "/models/tiny.gguf",
        "system_prompt": "Use the provided files before answering.",
        "prompt_template": "### System:\n{system}\n### User:\n{user}\n### Assistant:\n",
        "parameters": {
            "n_ctx": 4096,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 40,
            "repeat_penalty": 1.1,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "mirostat": 0,
            "mirostat_tau": 5.0,
            "mirostat_eta": 0.1,
            "rope_scaling": 1.0,
            "rope_freq_base": 10000,
            "n_gpu_layers": 16,
            "n_batch": 256,
            "threads": 4,
        },
        "loras": [{"path": "/loras/style.gguf", "alpha": 0.8, "enabled": True}],
    }


def test_profile_api_create_list_get_delete(tmp_path: Path) -> None:
    client = make_client(tmp_path)

    created = client.post("/api/profiles", json=profile_payload())
    assert created.status_code == 201
    profile_id = created.json()["id"]

    listed = client.get("/api/profiles").json()
    assert len(listed) == 1
    assert listed[0]["name"] == "Reasoning"

    fetched = client.get(f"/api/profiles/{profile_id}").json()
    assert fetched["system_prompt"] == "Use the provided files before answering."
    assert fetched["loras"][0]["alpha"] == 0.8

    deleted = client.delete(f"/api/profiles/{profile_id}")
    assert deleted.status_code == 204
    assert client.get("/api/profiles").json() == []


def test_profile_api_rejects_invalid_sampling_values(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    payload = profile_payload()
    payload["parameters"]["temperature"] = 5.0

    response = client.post("/api/profiles", json=payload)

    assert response.status_code == 422


def test_profile_api_update_description_icon_skills_temperature(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    created = client.post("/api/profiles", json=profile_payload()).json()
    profile_id = created["id"]

    payload = profile_payload()
    payload.update(
        {
            "name": "Research Assistant",
            "description": "Long-form research with citations",
            "icon": "🔬",
            "skills": ["code-review", "debugging"],
            "temperature": 0.35,
        }
    )
    updated = client.patch(f"/api/profiles/{profile_id}", json=payload)
    assert updated.status_code == 200
    body = updated.json()
    assert body["name"] == "Research Assistant"
    assert body["description"] == "Long-form research with citations"
    assert body["icon"] == "🔬"
    assert body["skills"] == ["code-review", "debugging"]
    assert body["parameters"]["temperature"] == 0.35
    assert client.patch("/api/profiles/99999", json=payload).status_code == 404


def test_temperature_patch_preserves_profile(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    payload = profile_payload()
    payload["parameters"]["n_ctx"] = 8192
    payload["skills"] = ["review"]
    created = client.post("/api/profiles", json=payload).json()
    url = f"/api/profiles/{created['id']}"
    patch = {key: created[key] for key in ("name", "model_path")}
    assert client.patch(url, json={**patch, "temperature": 5}).status_code == 422
    updated = client.patch(url, json={**patch, "temperature": 0}).json()
    assert updated["parameters"] == {**created["parameters"], "temperature": 0}
    assert updated["skills"] == ["review"]
    assert updated["loras"] == created["loras"]
