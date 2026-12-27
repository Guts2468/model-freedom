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
    assert client.patch(url, json={"temperature": 5}).status_code == 422
    updated = client.patch(url, json={"temperature": 0}).json()
    assert updated["parameters"] == {**created["parameters"], "temperature": 0}
    assert updated["skills"] == ["review"]
    assert updated["loras"] == created["loras"]
    assert updated["system_prompt"] == created["system_prompt"]
    assert updated["prompt_template"] == created["prompt_template"]


def test_patch_single_field_preserves_everything_and_persists(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    created = client.post("/api/profiles", json=profile_payload()).json()
    url = f"/api/profiles/{created['id']}"

    updated = client.patch(url, json={"description": "Only this field changed"})
    assert updated.status_code == 200
    body = updated.json()
    assert body["description"] == "Only this field changed"
    for key in ("name", "model_path", "system_prompt", "prompt_template", "icon", "skills", "parameters", "loras"):
        assert body[key] == created[key]

    # A fresh client against the same DB file proves the merge was persisted.
    reloaded = make_client(tmp_path).get(url).json()
    assert reloaded == body


def test_patch_partial_nested_parameters_and_explicit_clearing(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    created = client.post("/api/profiles", json=profile_payload()).json()
    url = f"/api/profiles/{created['id']}"

    updated = client.patch(url, json={"parameters": {"top_p": 0.4, "n_ctx": 16384}}).json()
    assert updated["parameters"] == {**created["parameters"], "top_p": 0.4, "n_ctx": 16384}
    assert updated["parameters"]["temperature"] == created["parameters"]["temperature"]

    assert client.patch(url, json={"parameters": {"top_p": 1.5}}).status_code == 422
    assert client.patch(url, json={"name": ""}).status_code == 422
    assert client.patch(url, json={"name": None}).status_code == 422

    cleared = client.patch(
        url,
        json={"description": "", "system_prompt": "", "prompt_template": "", "skills": [], "loras": []},
    ).json()
    assert cleared["description"] == ""
    assert cleared["system_prompt"] == ""
    assert cleared["prompt_template"] == ""
    assert cleared["skills"] == []
    assert cleared["loras"] == []
    assert cleared["parameters"] == updated["parameters"]


def test_post_and_patch_temperature_precedence_zero_and_clearing(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    payload = profile_payload()
    payload["temperature"] = 0.0
    created = client.post("/api/profiles", json=payload)
    assert created.status_code == 201
    assert created.json()["parameters"]["temperature"] == 0.0
    assert "temperature" not in created.json()

    url = f"/api/profiles/{created.json()['id']}"
    assert client.patch(url, json={"temperature": -0.1}).status_code == 422
    assert client.patch(url, json={"parameters": {"temperature": 3}}).status_code == 422

    # Top-level temperature wins over nested temperature on PATCH.
    patched = client.patch(url, json={"temperature": 1.25, "parameters": {"temperature": 0.6}}).json()
    assert patched["parameters"]["temperature"] == 1.25
    assert patched["parameters"]["n_ctx"] == created.json()["parameters"]["n_ctx"]

    # Explicit top-level null clears only the override; the nested value wins.
    cleared = client.patch(url, json={"temperature": None, "parameters": {"temperature": 0.6}}).json()
    assert cleared["parameters"]["temperature"] == 0.6
    assert client.patch(url, json={"temperature": None}).json()["parameters"]["temperature"] == 0.6

    # POST honors the same precedence with an invalid nested value rejected.
    bad = dict(profile_payload(), temperature=0.0)
    bad["parameters"]["temperature"] = 5.0
    assert client.post("/api/profiles", json=bad).status_code == 422

    explicit_nested = dict(profile_payload(), temperature=None)
    explicit_nested["parameters"]["temperature"] = 0.0
    assert client.post("/api/profiles", json=explicit_nested).json()["parameters"]["temperature"] == 0.0

    assert client.patch("/api/profiles/99999", json={"description": "missing"}).status_code == 404

def test_concurrent_disjoint_profile_patches_preserve_both_fields(tmp_path: Path) -> None:
    import json
    import sqlite3
    import threading
    from concurrent.futures import ThreadPoolExecutor, wait

    from app.store import Store

    db_path = tmp_path / "concurrent-profiles.db"
    store = Store(db_path)
    profile_id = store.save_profile(profile_payload())

    barrier = threading.Barrier(2)

    def patch_description() -> None:
        barrier.wait()
        store.update_profile(profile_id, {"description": "concurrent-desc"})

    def patch_icon() -> None:
        barrier.wait()
        store.update_profile(profile_id, {"icon": "🔬"})

    for _ in range(40):
        barrier = threading.Barrier(2)
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(patch_description), executor.submit(patch_icon)]
            done, not_done = wait(futures)
            assert not not_done
            for future in done:
                future.result()
        loaded = store.get_profile(profile_id)
        assert loaded is not None
        assert loaded["description"] == "concurrent-desc"
        assert loaded["icon"] == "🔬"

    with sqlite3.connect(db_path) as connection:
        row = connection.execute(
            "SELECT config_json FROM profiles WHERE id = ?", (profile_id,)
        ).fetchone()
    assert row is not None
    stored = json.loads(row[0])
    assert stored["description"] == "concurrent-desc"
    assert stored["icon"] == "🔬"
    assert "temperature" not in stored


def test_legacy_top_level_temperature_does_not_override_nested_on_duplicate(tmp_path: Path) -> None:
    import json
    import sqlite3

    from app.store import Store

    db_path = tmp_path / "model-freedom.db"
    store = Store(db_path)
    legacy = profile_payload()
    legacy["parameters"]["temperature"] = 0.2
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "INSERT INTO profiles (name, config_json) VALUES (?, ?)",
            (legacy["name"], json.dumps({**legacy, "temperature": 1.5})),
        )
        connection.commit()

    profile_id = store.list_profiles()[0]["id"]
    assert store.get_profile(profile_id)["parameters"]["temperature"] == 0.2

    client = make_client(tmp_path)
    source = store.get_profile(profile_id)
    dup = client.post(
        "/api/profiles",
        json={
            **source,
            "name": "Reasoning copy",
            "parameters": {**source["parameters"], "temperature": 0.15},
        },
    )
    assert dup.status_code == 201
    assert dup.json()["parameters"]["temperature"] == 0.15


def test_patch_null_icon_and_description_roundtrip_like_creation(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    created = client.post(
        "/api/profiles",
        json={**profile_payload(), "description": "filled", "icon": "🧪"},
    ).json()
    url = f"/api/profiles/{created['id']}"

    cleared = client.patch(url, json={"description": None, "icon": None}).json()
    assert cleared["description"] == ""
    assert cleared["icon"] == ""

    recreated = client.post(
        "/api/profiles",
        json={**profile_payload(), "description": "", "icon": ""},
    ).json()
    assert recreated["description"] == ""
    assert recreated["icon"] == ""
