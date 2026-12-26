from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


def make_client(tmp_path: Path) -> TestClient:
    client = TestClient(create_app(tmp_path / "model-freedom.db", serve_frontend=False))
    client.post("/api/scan-roots", json={"path": str(tmp_path)})
    return client


def test_file_tools_reject_paths_outside_configured_roots(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    client.post("/api/settings", json={"file_tools_enabled": True})

    response = client.get("/api/files", params={"path": "/etc/passwd"})

    assert response.status_code == 400
    assert "root" in response.json()["detail"].lower()


def test_file_write_requires_explicit_enablement(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    target = tmp_path / "note.txt"

    blocked = client.post(
        "/api/files/write",
        json={"path": str(target), "content": "hello"},
    )
    assert blocked.status_code == 403

    client.post("/api/settings", json={"file_tools_enabled": True})
    written = client.post(
        "/api/files/write",
        json={"path": str(target), "content": "hello"},
    )
    assert written.status_code == 200
    assert target.read_text() == "hello"


def test_file_list_and_read_return_local_content(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    client.post("/api/settings", json={"file_tools_enabled": True})
    target = tmp_path / "answer.txt"
    target.write_text("42")

    listing = client.get("/api/files", params={"path": str(tmp_path)})
    assert listing.status_code == 200
    names = [entry["name"] for entry in listing.json()["entries"]]
    assert "answer.txt" in names

    content = client.get("/api/files/read", params={"path": str(target)})
    assert content.status_code == 200
    assert content.json()["content"] == "42"


def test_chat_export_import_and_delete_round_trip(tmp_path: Path) -> None:
    client = make_client(tmp_path)

    created = client.post("/api/chats", json={"title": "Session A"})
    assert created.status_code == 201
    chat_id = created.json()["id"]
    client.post(f"/api/chats/{chat_id}/messages", json={"role": "user", "content": "Hi"})

    exported = client.get(f"/api/chats/{chat_id}/export")
    assert exported.status_code == 200
    payload = exported.json()
    assert payload["messages"][0]["content"] == "Hi"

    imported = client.post("/api/chats/import", json=payload)
    assert imported.status_code == 201
    assert len(client.get("/api/chats").json()) == 2

    deleted = client.delete(f"/api/chats/{chat_id}")
    assert deleted.status_code == 204
    assert len(client.get("/api/chats").json()) == 1


def test_truncate_messages_from_message_id(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    chat_id = client.post("/api/chats", json={"title": "Rerun"}).json()["id"]
    for role, content in [("user", "first"), ("assistant", "answer one"), ("user", "second"), ("assistant", "answer two")]:
        client.post(f"/api/chats/{chat_id}/messages", json={"role": role, "content": content})
    messages = client.get(f"/api/chats/{chat_id}").json()["messages"]
    assert [m["content"] for m in messages] == ["first", "answer one", "second", "answer two"]

    # Truncate from the last assistant message: only the latest reply goes.
    response = client.delete(f"/api/chats/{chat_id}/messages/{messages[-1]['id']}")
    assert response.status_code == 204
    remaining = client.get(f"/api/chats/{chat_id}").json()["messages"]
    assert [m["content"] for m in remaining] == ["first", "answer one", "second"]

    # Deleting from the first assistant drops it and everything after it.
    response = client.delete(f"/api/chats/{chat_id}/messages/{remaining[1]['id']}")
    assert response.status_code == 204
    assert [m["content"] for m in client.get(f"/api/chats/{chat_id}").json()["messages"]] == ["first"]
    assert client.delete(f"/api/chats/{chat_id}/messages/99999").status_code == 404


def test_append_message_persists_reasoning(tmp_path: Path) -> None:
    from app.store import Store

    client = make_client(tmp_path)
    chat_id = client.post("/api/chats", json={"title": "Thinking"}).json()["id"]
    response = client.post(
        f"/api/chats/{chat_id}/messages",
        json={"role": "assistant", "content": "Answer", "reasoning": "Because 2 + 2 = 4"},
    )
    assert response.status_code == 201
    message = response.json()["messages"][-1]
    assert message["content"] == "Answer"
    assert message["reasoning"] == "Because 2 + 2 = 4"

    store = Store(tmp_path / "model-freedom.db")
    store.append_message(chat_id, "assistant", "No reasoning here")
    assert store.get_chat(chat_id)["messages"][-1]["reasoning"] == ""
