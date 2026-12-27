import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agent_tools import execute_tool
from app.attachments import build_context_block
from app.hooks import run_event
from app.main import create_app


@pytest.fixture()
def client(tmp_path: Path):
    app = create_app(db_path=tmp_path / "mf.db", serve_frontend=False)
    with TestClient(app) as test_client:
        yield test_client, app, tmp_path


def test_project_crud_and_chat_assignment(client):
    test_client, _app, _tmp = client
    created = test_client.post("/api/projects", json={"name": "Research"}).json()
    assert created["name"] == "Research"
    chat = test_client.post("/api/chats", json={"title": "Notes", "project_id": created["id"]}).json()
    assert chat["project_id"] == created["id"]
    updated = test_client.patch(f"/api/chats/{chat['id']}", json={"title": "Renamed"}).json()
    assert updated["title"] == "Renamed"
    assert test_client.get("/api/chats").json()[0]["project_id"] == created["id"]
    assert test_client.delete(f"/api/projects/{created['id']}").status_code == 204
    orphan = test_client.get(f"/api/chats/{chat['id']}").json()
    assert orphan["project_id"] is None


def test_chat_attachments_and_context_block(client):
    test_client, _app, tmp_path = client
    note = tmp_path / "note.txt"
    note.write_text("the secret token is banana", encoding="utf-8")
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.md").write_text("alpha content", encoding="utf-8")
    (folder / "image.bin").write_bytes(b"\x00\x01\x02binary")

    chat = test_client.post("/api/chats", json={"title": "With files"}).json()
    added = test_client.post(f"/api/chats/{chat['id']}/attachments", json={"path": str(note)}).json()
    assert added["kind"] == "file"
    folder_added = test_client.post(f"/api/chats/{chat['id']}/attachments", json={"path": str(folder)}).json()
    assert folder_added["kind"] == "folder"
    assert test_client.post(f"/api/chats/{chat['id']}/attachments", json={"path": "relative.txt"}).status_code == 400
    fetched = test_client.get(f"/api/chats/{chat['id']}").json()
    assert len(fetched["attachments"]) == 2
    block = build_context_block(fetched["attachments"])
    assert "the secret token is banana" in block
    assert "alpha content" in block
    assert "binary" not in block
    assert test_client.delete(f"/api/chats/{chat['id']}/attachments/{added['id']}").status_code == 204


def test_skills_listing_and_crud(client):
    test_client, _app, _tmp = client
    seeded = test_client.get("/api/skills").json()
    assert {skill["id"] for skill in seeded} >= {"code-review", "debugging", "concise-answers"}
    created = test_client.post(
        "/api/skills",
        json={"name": "My Skill", "description": "demo", "content": "Do the thing."},
    ).json()
    assert created["id"] == "my-skill"
    assert test_client.delete("/api/skills/my-skill").status_code == 204


def test_hooks_crud_and_runner(client):
    test_client, _app, _tmp = client
    hook = test_client.post(
        "/api/hooks",
        json={"name": "echo", "event": "pre_prompt", "command": "cat"},
    ).json()
    assert hook["enabled"] is True
    listed = test_client.get("/api/hooks").json()
    assert any(item["id"] == hook["id"] for item in listed)
    results = run_event([hook], "pre_prompt", {"message": "hi"})
    assert results and '"message": "hi"' in results[0]["stdout"]
    toggled = test_client.patch(f"/api/hooks/{hook['id']}", json={"enabled": False}).json()
    assert toggled["enabled"] is False
    assert test_client.delete(f"/api/hooks/{hook['id']}").status_code == 204

    blocking = test_client.post(
        "/api/hooks",
        json={"name": "deny", "event": "tool_before", "command": "echo nope >&2; exit 1"},
    ).json()
    blocked = run_event([blocking], "tool_before", {"tool": "write_file"})
    assert blocked[0]["exit_code"] != 0


def test_execute_tool_confined_to_roots(tmp_path: Path):
    allowed = tmp_path / "work"
    allowed.mkdir()
    (allowed / "file.txt").write_text("hello world", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("nope", encoding="utf-8")
    roots = [str(allowed)]
    assert "hello world" in execute_tool("read_file", {"path": str(allowed / "file.txt")}, roots)
    assert "Error" in execute_tool("read_file", {"path": str(outside)}, roots)
    listed = execute_tool("list_directory", {"path": str(allowed)}, roots)
    assert "file.txt" in listed
    found = execute_tool("search_files", {"path": str(allowed), "pattern": "hello"}, roots)
    assert "file.txt:1" in found


class _FakeInference:
    """Tool-loop stub: first call asks for read_file, second answers."""

    def __init__(self, roots: list[str]):
        self.calls = 0
        self.messages_seen: list[list[dict]] = []

    def status(self):
        return {"loaded": True, "backend": "llama_server"}

    def supports_tools(self):
        return True

    def unload(self):
        return {"loaded": False}

    def complete(self, messages, parameters=None, adapters=None, tools=None, tool_choice="auto"):
        self.calls += 1
        self.messages_seen.append(list(messages))
        if self.calls == 1:
            message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"path": "PLACEHOLDER"}),
                        },
                    }
                ],
            }
        else:
            message = {"role": "assistant", "content": "The file says hello."}
        return {"message": message, "timings": None}


def test_chat_stream_tool_loop_with_skills_and_attachments(client, monkeypatch):
    test_client, app, tmp_path = client
    work = tmp_path / "work"
    work.mkdir()
    target = work / "data.txt"
    target.write_text("hello from file", encoding="utf-8")
    note = tmp_path / "attached.txt"
    note.write_text("attached context value", encoding="utf-8")

    app.state.store.add_scan_root(str(work))
    app.state.store.set_setting("file_tools_enabled", True)

    fake = _FakeInference([str(work)])
    monkeypatch.setattr(app.state, "inference", fake)

    # Point the tool's arguments at the real temp file.
    original_complete = fake.complete

    def patched_complete(messages, parameters=None, adapters=None, tools=None, tool_choice="auto"):
        if fake.calls == 0:
            fake.calls += 1
            fake.messages_seen.append(list(messages))
            return {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": json.dumps({"path": str(target)})},
                        }
                    ],
                },
                "timings": None,
            }
        return original_complete(messages, parameters, adapters, tools, tool_choice)

    monkeypatch.setattr(fake, "complete", patched_complete)

    chat = test_client.post("/api/chats", json={"title": "Tools"}).json()
    test_client.post(f"/api/chats/{chat['id']}/attachments", json={"path": str(note)})

    response = test_client.post(
        "/api/chat/stream",
        json={
            "message": "What is in the file?",
            "chat_id": chat["id"],
            "skills": ["code-review"],
            "history": [],
        },
    )
    assert response.status_code == 200
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    activities = [event["activity"] for event in events if "activity" in event]
    tokens = "".join(event["token"] for event in events if "token" in event)
    assert activities and "read_file" in activities[0]
    assert "hello" in tokens.lower()
    # System message carries the attached file and the selected skill.
    system = fake.messages_seen[-1][0]
    assert system["role"] == "system"
    assert "attached context value" in system["content"]
    assert "Skill: Code Review" in system["content"]
    # The tool result was fed back to the model.
    assert any(msg.get("role") == "tool" and "hello from file" in msg["content"] for msg in fake.messages_seen[-1])


def test_project_bound_to_folder_and_path_validation(client):
    test_client, _app, tmp_path = client
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "README.md").write_text("# repo", encoding="utf-8")
    other = tmp_path / "other"
    other.mkdir()
    test_client.post("/api/scan-roots", json={"path": str(tmp_path)})

    created = test_client.post("/api/projects", json={"name": "Repo", "path": str(repo)}).json()
    assert created["path"] == str(repo.resolve())
    assert test_client.get("/api/projects").json()[0]["path"] == str(repo.resolve())
    assert str(repo.resolve()) not in test_client.get("/api/scan-roots").json()["roots"]

    # A folder-backed project seeds its chats with the folder.
    chat = test_client.post("/api/chats", json={"title": "Repo chat", "project_id": created["id"]}).json()
    attachment = test_client.post(f"/api/chats/{chat['id']}/attachments", json={"path": created["path"]}).json()
    assert attachment["kind"] == "folder"

    relative = test_client.post("/api/projects", json={"name": "Bad", "path": "relative/dir"})
    assert relative.status_code == 400
    missing = test_client.post("/api/projects", json={"name": "Bad", "path": str(tmp_path / "nope")})
    assert missing.status_code == 400

    repointed = test_client.patch(f"/api/projects/{created['id']}", json={"path": str(other)}).json()
    assert repointed["path"] == str(other.resolve())
    cleared = test_client.patch(f"/api/projects/{created['id']}", json={"path": ""}).json()
    assert cleared["path"] == ""


def test_build_tools_prompt_names_allowed_roots():
    from app.agent_tools import build_tools_prompt

    prompt = build_tools_prompt(["/mnt/models", "/home/user/repo"], platform_name="Linux")
    assert "Linux" in prompt
    assert "/mnt/models" in prompt
    assert "/home/user/repo" in prompt
    assert "never invent" in prompt.lower()
