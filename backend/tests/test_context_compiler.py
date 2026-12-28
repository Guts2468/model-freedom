import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


EMPTY_STATE = {
    "goal": "",
    "constraints": [],
    "definition_of_done": [],
    "decisions": [],
    "completed": [],
    "open_questions": [],
    "next_action": "",
    "artifacts": [],
}


def make_client(tmp_path: Path):
    app = create_app(db_path=tmp_path / "mf.db", serve_frontend=False)
    return TestClient(app), app


def test_state_get_returns_empty_defaults(tmp_path: Path):
    client, app = make_client(tmp_path)
    with client:
        chat = client.post("/api/chats", json={"title": "State"}).json()

        response = client.get(f"/api/chats/{chat['id']}/state")

        assert response.status_code == 200
        assert response.json() == EMPTY_STATE
        assert app.state.store.get_chat(chat["id"])["messages"] == []


def test_state_patch_persists_partial_user_edits(tmp_path: Path):
    client, _app = make_client(tmp_path)
    with client:
        chat = client.post("/api/chats", json={"title": "State"}).json()
        created = client.patch(
            f"/api/chats/{chat['id']}/state",
            json={"goal": "  Ship context  ", "constraints": [" one ", "two"]},
        )
        assert created.status_code == 200
        assert created.json()["goal"] == "Ship context"
        assert created.json()["constraints"] == ["one", "two"]

        updated = client.patch(
            f"/api/chats/{chat['id']}/state", json={"next_action": " Run tests "}
        )

        assert updated.status_code == 200
        assert updated.json()["goal"] == "Ship context"
        assert updated.json()["constraints"] == ["one", "two"]
        assert updated.json()["next_action"] == "Run tests"
        assert client.get(f"/api/chats/{chat['id']}/state").json() == updated.json()


def test_state_patch_rejects_unknown_fields(tmp_path: Path):
    client, _app = make_client(tmp_path)
    with client:
        chat = client.post("/api/chats", json={"title": "State"}).json()

        response = client.patch(
            f"/api/chats/{chat['id']}/state", json={"unknown": "value"}
        )

        assert response.status_code == 422


class FakeInference:
    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.calls = []
        self.stream_calls = []

    def status(self):
        return {
            "loaded": True,
            "backend": "vllm_http",
            "parameters": {"n_ctx": 1024},
        }

    def supports_tools(self):
        return False

    def unload(self):
        return {"loaded": False}

    def complete(self, messages, parameters=None, adapters=None, tools=None, tool_choice="auto"):
        self.calls.append({"messages": list(messages), "tool_choice": tool_choice})
        content = self.responses.pop(0) if self.responses else "not json"
        return {"message": {"role": "assistant", "content": content}, "timings": None}

    def stream(self, messages, parameters=None, adapters=None):
        self.stream_calls.append(list(messages))
        yield "answer"


def test_skill_catalog_cap_preserves_more_marker(tmp_path: Path):
    from app.context_compiler import _skill_catalog
    from app.token_count import count_tokens

    skills = tmp_path / "skills"
    skills.mkdir()
    for index in range(40):
        (skills / f"skill-{index}.md").write_text(
            f"---\nname: Skill {index}\ndescription: {'detailed description ' * 10}\n---\nBody\n",
            encoding="utf-8",
        )

    block = _skill_catalog(skills, None)

    assert count_tokens(block) <= 600
    assert " more" in block


def test_task_state_render_keeps_next_action_before_artifacts():
    from app.context_compiler import render_task_state

    block = render_task_state({
        "goal": "goal",
        "constraints": ["constraint"],
        "definition_of_done": ["done"],
        "decisions": ["decision"],
        "completed": ["completed"],
        "open_questions": ["question"],
        "next_action": "next",
        "artifacts": ["artifact"],
    })

    assert block.index("Next action:") < block.index("Artifacts:")


def test_token_count_uses_llama_tokenize_and_caches(monkeypatch):
    from app import token_count

    calls = []

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"tokens": [1, 2, 3]}

    def post(url, json, timeout):
        calls.append((url, json, timeout))
        return Response()

    monkeypatch.setattr(token_count.httpx, "post", post)
    token_count._TOKEN_CACHE.clear()

    class LiveProvider:
        def health(self):
            return {"ok": True, "backend": "llama_server", "port": 18181}

    provider = LiveProvider()

    assert token_count.count_tokens("abcdef", provider) == 3
    assert token_count.count_tokens("abcdef", provider) == 3
    assert calls == [
        ("http://127.0.0.1:18181/tokenize", {"content": "abcdef"}, 5.0)
    ]


def test_token_count_uses_injected_provider_http_and_status_port(monkeypatch):
    from app import token_count
    from app.inference import InferenceManager
    from app.providers.base import ServingBackend

    calls = []

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"tokens": [1, 2]}

    class HTTP:
        def post(self, url, json, timeout):
            calls.append((url, json, timeout))
            return Response()

    class Provider:
        port = 18183
        http = HTTP()

        def health(self):
            return {"ok": True, "backend": "llama_server", "port": self.port}

    def unexpected_post(*_args, **_kwargs):
        raise AssertionError("global HTTP should not replace the provider transport")

    monkeypatch.setattr(token_count.httpx, "post", unexpected_post)
    token_count._TOKEN_CACHE.clear()
    manager = InferenceManager()
    manager.provider = Provider()
    manager.backend = ServingBackend.llama_server

    assert manager.status()["port"] == 18183
    assert token_count.count_tokens("provider http text", manager) == 2
    assert calls == [
        ("http://127.0.0.1:18183/tokenize", {"content": "provider http text"}, 5.0)
    ]


def test_token_count_falls_back_when_tokenize_fails(monkeypatch):
    from app import token_count

    def post(*_args, **_kwargs):
        raise OSError("offline")

    monkeypatch.setattr(token_count.httpx, "post", post)
    token_count._TOKEN_CACHE.clear()
    provider = {"loaded": True, "backend": "llama_server", "port": 18182}

    assert token_count.count_tokens("abcdefghij", provider) == 3
    assert token_count.count_tokens("", provider) == 1


def test_token_count_non_llama_provider_uses_conservative_estimate(monkeypatch):
    from app import token_count

    def post(*_args, **_kwargs):
        raise AssertionError("HTTP must not be used")

    monkeypatch.setattr(token_count.httpx, "post", post)

    assert token_count.count_tokens("abcdefghij", {"loaded": True, "backend": "vllm_http"}) == 3
    assert token_count.count_messages_tokens(
        [{"role": "user", "content": "abcdefghij"}, {"role": "assistant", "content": "abc"}],
        {"loaded": True, "backend": "vllm_http"},
    ) == 4


def test_compaction_preserves_pinned_state_and_merges_lists(tmp_path: Path):
    update = {
        "summary": "compact summary",
        "task_state": {
            "decisions": ["shared"] + [f"d{index}" for index in range(25)],
            "completed": ["done", "done"],
            "open_questions": [],
            "next_action": "continue",
            "artifacts": ["result.txt"],
        },
        "goal": "",
        "constraints": [],
        "definition_of_done": [],
    }
    client, app = make_client(tmp_path)
    fake = FakeInference([json.dumps(update)])
    app.state.inference = fake
    with client:
        chat = client.post("/api/chats", json={"title": "Compact"}).json()
        chat_id = chat["id"]
        client.patch(
            f"/api/chats/{chat_id}/state",
            json={
                "goal": "original goal",
                "constraints": ["keep constraint"],
                "definition_of_done": ["finish line"],
                "open_questions": ["keep question"],
                "decisions": ["shared"],
            },
        )
        for index in range(10):
            app.state.store.append_message(
                chat_id, "user" if index % 2 == 0 else "assistant", f"message {index}"
            )
        before = app.state.store.get_chat(chat_id)["messages"]

        response = client.post(f"/api/chats/{chat_id}/compact")

        assert response.status_code == 200
        result = response.json()
        assert result["summary_updated"] is True
        assert result["summary"]["content"] == "compact summary"
        assert result["summary"]["first_message_id"] == before[0]["id"]
        assert result["summary"]["last_message_id"] == before[1]["id"]
        assert result["tokens"] > 0
        assert result["rejections"]
        state = result["state"]
        assert state["goal"] == "original goal"
        assert state["constraints"] == ["keep constraint"]
        assert state["definition_of_done"] == ["finish line"]
        assert state["open_questions"] == ["keep question"]
        assert state["decisions"] == ["shared"] + [f"d{index}" for index in range(19)]
        assert state["completed"] == ["done"]
        assert state["next_action"] == "continue"
        assert app.state.store.get_chat(chat_id)["messages"] == before
        assert fake.calls[0]["tool_choice"] == "none"

        skipped = client.post(f"/api/chats/{chat_id}/compact").json()
        assert skipped["summary_updated"] is False
        assert skipped["reason"] == "nothing_to_compact"
        assert len(fake.calls) == 1


def test_compaction_invalid_json_uses_deterministic_fallback(tmp_path: Path):
    client, app = make_client(tmp_path)
    fake = FakeInference(["not json", "```still not json```"])
    app.state.inference = fake
    with client:
        chat = client.post("/api/chats", json={"title": "Fallback"}).json()
        chat_id = chat["id"]
        client.patch(f"/api/chats/{chat_id}/state", json={"goal": "keep me"})
        for index in range(10):
            app.state.store.append_message(chat_id, "user", f"unique line {index}")

        response = client.post(f"/api/chats/{chat_id}/compact")

        assert response.status_code == 200
        result = response.json()
        assert result["summary_updated"] is True
        assert result["fallback"] is True
        assert result["reason"] == "invalid_model_json"
        assert result["summary"]["content"]
        assert result["state"]["goal"] == "keep me"
        assert len(fake.calls) == 2


def test_context_preview_reports_budget_without_compacting(tmp_path: Path):
    client, app = make_client(tmp_path)
    fake = FakeInference([json.dumps({"summary": "should not run"})])
    app.state.inference = fake
    with client:
        chat = client.post("/api/chats", json={"title": "Preview"}).json()
        chat_id = chat["id"]
        client.patch(
            f"/api/chats/{chat_id}/state",
            json={"goal": "preview goal", "constraints": ["preview constraint"]},
        )
        for index in range(10):
            app.state.store.append_message(chat_id, "user", f"stored message {index}")

        response = client.get(f"/api/chats/{chat_id}/context", params={"message": "next"})

        assert response.status_code == 200
        result = response.json()
        assert result["budget_tokens"] == 768
        assert result["total_tokens"] <= result["budget_tokens"]
        assert "pinned_state" in {section["name"] for section in result["sections"]}
        assert result["compacted"] is False
        assert result["truncated"] is False
        assert app.state.store.list_summary_ranges(chat_id) == []
        assert fake.calls == []
        assert client.get("/api/chats/999999/context").status_code == 404


def test_chat_stream_uses_stored_dialogue_and_reports_context_metrics(tmp_path: Path):
    client, app = make_client(tmp_path)
    fake = FakeInference()
    app.state.inference = fake
    with client:
        chat = client.post("/api/chats", json={"title": "Authoritative"}).json()
        chat_id = chat["id"]
        app.state.store.append_message(chat_id, "user", "database zebracorn history")
        app.state.store.append_message(chat_id, "assistant", "stored answer")

        response = client.post(
            "/api/chat/stream",
            json={
                "message": "current question",
                "chat_id": chat_id,
                "history": [{"role": "user", "content": "payload history must be ignored"}],
                "system_prompt": "BASE PROMPT",
                "skills": ["code-review"],
            },
        )

        assert response.status_code == 200
        events = [
            json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
        ]
        messages = fake.stream_calls[0]
        assert [message["role"] for message in messages] == [
            "system", "user", "assistant", "user"
        ]
        assert messages[1]["content"] == "database zebracorn history"
        assert messages[2]["content"] == "stored answer"
        assert messages[-1]["content"] == "current question"
        assert all("payload history must be ignored" not in message["content"] for message in messages)
        system = messages[0]["content"]
        assert system.index("BASE PROMPT") < system.index("# Skills") < system.index("# Available skills")
        run_status = next(event for event in events if event.get("run_status") == "completed")
        assert run_status["context_budget"] == 768
        assert run_status["prompt_tokens"] <= 768
        assert run_status["compacted"] is False
        assert set(run_status["retrieved"]) == {"messages", "chunks", "tool_results"}
        assert events[0]["run_id"]
        assert events[-1] == {"done": True}


def test_large_attachment_uses_relevant_chunks_and_manifest(tmp_path: Path):
    client, app = make_client(tmp_path)
    fake = FakeInference()
    app.state.inference = fake
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.txt").write_text("a small zebracorn excerpt", encoding="utf-8")
    (folder / "b.txt").write_text("FILLER_UNIQUE\n" * 1000, encoding="utf-8")
    with client:
        chat = client.post("/api/chats", json={"title": "Large files"}).json()
        chat_id = chat["id"]
        client.post(f"/api/chats/{chat_id}/attachments", json={"path": str(folder)})

        relevant = client.post(
            "/api/chat/stream",
            json={"message": "find zebracorn", "chat_id": chat_id, "history": []},
        )
        irrelevant = client.post(
            "/api/chat/stream",
            json={"message": "nothingmatching", "chat_id": chat_id, "history": []},
        )

        assert relevant.status_code == 200
        assert irrelevant.status_code == 200
        relevant_system = fake.stream_calls[0][0]["content"]
        assert "zebracorn" in relevant_system
        assert "a.txt" in relevant_system
        assert "b.txt" in relevant_system
        assert "FILLER_UNIQUE" not in relevant_system
        assert "Full file content not included" in relevant_system
        irrelevant_system = fake.stream_calls[1][0]["content"]
        assert "zebracorn" not in irrelevant_system
        assert "FILLER_UNIQUE" not in irrelevant_system
        assert "a.txt" in irrelevant_system
        assert "b.txt" in irrelevant_system


def test_old_message_and_tool_result_are_retrieved(tmp_path: Path):
    client, app = make_client(tmp_path)
    fake = FakeInference()
    app.state.inference = fake
    with client:
        chat = client.post("/api/chats", json={"title": "Retrieval"}).json()
        chat_id = chat["id"]
        app.state.store.append_message(chat_id, "user", "old quokkabird message")
        for index in range(8):
            app.state.store.append_message(
                chat_id,
                "assistant" if index % 2 else "user",
                f"recent message {index}",
            )
        run_id = app.state.store.create_run(chat_id, {})
        app.state.store.add_run_event(
            run_id,
            "tool_result",
            {"name": "search_files", "content_preview": "old quokkabird tool output"},
        )

        response = client.post(
            "/api/chat/stream",
            json={"message": "find quokkabird", "chat_id": chat_id, "history": []},
        )

        assert response.status_code == 200
        system = fake.stream_calls[0][0]["content"]
        assert "## Earlier messages" in system
        assert "old quokkabird message" in system
        assert "## Earlier tool results" in system
        assert "old quokkabird tool output" in system
        events = [
            json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
        ]
        status = next(event for event in events if event.get("run_status") == "completed")
        assert status["retrieved"]["messages"] == 1
        assert status["retrieved"]["tool_results"] == 1


def test_small_attachment_is_still_fully_injected(tmp_path: Path):
    client, app = make_client(tmp_path)
    fake = FakeInference()
    app.state.inference = fake
    note = tmp_path / "note.txt"
    note.write_text("small attached banana context", encoding="utf-8")
    with client:
        chat = client.post("/api/chats", json={"title": "Small file"}).json()
        client.post(f"/api/chats/{chat['id']}/attachments", json={"path": str(note)})

        response = client.post(
            "/api/chat/stream",
            json={"message": "summarize", "chat_id": chat["id"], "history": []},
        )

        assert response.status_code == 200
        assert "small attached banana context" in fake.stream_calls[0][0]["content"]


def test_50_turn_compaction_preserves_state_and_budget(tmp_path: Path):
    def update(number: int):
        return json.dumps({
            "summary": f"rolling summary {number}",
            "task_state": {
                "decisions": [f"model decision {number}"],
                "completed": [],
                "open_questions": [],
                "next_action": "keep going",
                "artifacts": [],
            },
            "goal": "replacement goal",
            "constraints": [],
            "definition_of_done": [],
        })

    client, app = make_client(tmp_path)
    fake = FakeInference([update(1), update(2)])
    app.state.inference = fake
    with client:
        chat = client.post("/api/chats", json={"title": "Long chat"}).json()
        chat_id = chat["id"]
        client.patch(
            f"/api/chats/{chat_id}/state",
            json={
                "goal": "original surviving goal",
                "constraints": ["first constraint", "second constraint"],
                "definition_of_done": ["surviving done"],
                "open_questions": ["surviving question"],
            },
        )
        for index in range(50):
            app.state.store.append_message(
                chat_id,
                "user" if index % 2 == 0 else "assistant",
                f"raw message {index} uniquepayload{index}",
            )
        original_messages = app.state.store.get_chat(chat_id)["messages"]

        first = client.post(f"/api/chats/{chat_id}/compact").json()
        assert first["summary_updated"] is True
        assert first["state"]["goal"] == "original surviving goal"
        preview = client.get(f"/api/chats/{chat_id}/context", params={"message": "final question"})
        assert preview.status_code == 200
        assert preview.json()["total_tokens"] <= 768
        assert len(app.state.store.list_summary_ranges(chat_id)) == 1
        assert len(fake.calls) == 1

        for index in range(50, 52):
            app.state.store.append_message(
                chat_id,
                "user" if index % 2 == 0 else "assistant",
                f"raw message {index} uniquepayload{index}",
            )
        second = client.post(f"/api/chats/{chat_id}/compact").json()
        assert second["summary_updated"] is True
        assert second["rejections"]
        assert second["state"]["goal"] == "original surviving goal"
        assert second["state"]["constraints"] == ["first constraint", "second constraint"]
        assert second["state"]["definition_of_done"] == ["surviving done"]
        assert second["state"]["open_questions"] == ["surviving question"]
        assert len(app.state.store.list_summary_ranges(chat_id)) == 1
        assert client.get(f"/api/chats/{chat_id}/context").json()["total_tokens"] <= 768
        assert len(fake.calls) == 2

        response = client.post(
            "/api/chat/stream",
            json={"message": "final question", "chat_id": chat_id, "history": []},
        )
        assert response.status_code == 200
        prompt = "\n".join(message["content"] for message in fake.stream_calls[0])
        system = fake.stream_calls[0][0]["content"]
        assert "original surviving goal" in system
        assert "first constraint" in system
        assert "second constraint" in system
        assert "surviving done" in system
        assert "surviving question" in system
        assert "raw message 0" not in prompt
        assert sum(f"raw message {index}" in prompt for index in range(50)) <= 8
        events = [
            json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
        ]
        status = next(event for event in events if event.get("run_status") == "completed")
        assert status["prompt_tokens"] <= status["context_budget"] == 768
        current_messages = app.state.store.get_chat(chat_id)["messages"]
        assert current_messages[:50] == original_messages
        assert len(current_messages) == 52


def test_compiler_truncates_severe_over_budget_input(tmp_path: Path):
    from types import SimpleNamespace

    from app.context_compiler import compile_context

    client, app = make_client(tmp_path)
    fake = FakeInference()
    app.state.inference = fake
    with client:
        chat = client.post("/api/chats", json={"title": "Budget"}).json()
        chat_id = chat["id"]
        client.patch(f"/api/chats/{chat_id}/state", json={"goal": "always keep this goal"})
        for index in range(3):
            app.state.store.append_message(chat_id, "user", f"stored {index} " + "x" * 2000)
        payload = SimpleNamespace(
            system_prompt="BASE " * 5000,
            skills=["code-review"],
            parameters=None,
            use_tools=False,
        )

        compiled = compile_context(
            app.state.store,
            fake.status(),
            1024,
            payload,
            tmp_path / "skills",
            [],
            "current " * 2000,
            [],
            chat_id,
            inference=fake,
            allow_compaction=False,
            tools_enabled=False,
        )

        assert compiled["truncated"] is True
        assert compiled["total_tokens"] <= compiled["budget_tokens"] == 768
        assert compiled["messages"][-1]["role"] == "user"
        assert "always keep this goal" in compiled["messages"][0]["content"]
        assert len([message for message in compiled["messages"] if message["role"] == "user"]) >= 3



def test_current_user_message_not_retrieved_as_earlier_message(tmp_path: Path):
    client, app = make_client(tmp_path)
    fake = FakeInference()
    app.state.inference = fake
    with client:
        chat = client.post("/api/chats", json={"title": "No self retrieval"}).json()
        chat_id = chat["id"]
        for index in range(6):
            app.state.store.append_message(chat_id, "user", f"older zebracorn note {index}")
            app.state.store.append_message(chat_id, "assistant", f"older answer {index}")
        # The frontend persists the user message before calling chat/stream.
        app.state.store.append_message(chat_id, "user", "current zebracorn question")

        response = client.post(
            "/api/chat/stream",
            json={"message": "current zebracorn question", "chat_id": chat_id, "history": []},
        )

        assert response.status_code == 200
        system = fake.stream_calls[0][0]["content"]
        assert "current zebracorn question" not in system
        assert "older zebracorn note" in system


def test_auto_compaction_waits_for_new_message_threshold(tmp_path: Path):
    def update() -> str:
        return json.dumps({
            "summary": "rolling",
            "task_state": {
                "decisions": [],
                "completed": [],
                "open_questions": [],
                "next_action": "",
                "artifacts": [],
            },
            "goal": "",
            "constraints": [],
            "definition_of_done": [],
        })

    client, app = make_client(tmp_path)
    fake = FakeInference([update(), update(), update(), update()])
    app.state.inference = fake
    with client:
        chat = client.post("/api/chats", json={"title": "Hysteresis"}).json()
        chat_id = chat["id"]
        for index in range(14):
            app.state.store.append_message(
                chat_id, "user" if index % 2 == 0 else "assistant", f"seed {index}"
            )

        first = client.post(
            "/api/chat/stream", json={"message": "one", "chat_id": chat_id, "history": []}
        )
        assert first.status_code == 200
        assert len(fake.calls) == 1

        app.state.store.append_message(chat_id, "assistant", "reply one")
        app.state.store.append_message(chat_id, "user", "two")
        second = client.post(
            "/api/chat/stream", json={"message": "two", "chat_id": chat_id, "history": []}
        )
        assert second.status_code == 200
        # Only one new eligible message: below the hysteresis threshold.
        assert len(fake.calls) == 1

        for index in range(4):
            app.state.store.append_message(
                chat_id, "assistant" if index % 2 == 0 else "user", f"filler {index}"
            )
        app.state.store.append_message(chat_id, "user", "three")
        third = client.post(
            "/api/chat/stream", json={"message": "three", "chat_id": chat_id, "history": []}
        )
        assert third.status_code == 200
        assert len(fake.calls) == 2
