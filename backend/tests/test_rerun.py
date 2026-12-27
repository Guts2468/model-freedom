"""Non-destructive rerun tests: isolated prefix generation and atomic replacement."""

from __future__ import annotations

import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest
from fastapi.testclient import TestClient

from app.agent_runtime import AgentBudget
from app.inference import InferenceManager
from app.main import create_app
from app.providers.llama_server import LlamaServerProvider
from app.store import Store, TranscriptConflictError

TIMEOUT = 5.0


class FakeStreamProvider(LlamaServerProvider):
    def __init__(
        self,
        events: list[str],
        *,
        deltas: Callable[[list[dict[str, Any]]], Iterator[tuple[str, str]]] | None = None,
        complete: Callable[[list[dict[str, Any]], Any, str], dict[str, Any]] | None = None,
    ) -> None:
        self.events = events
        self.deltas = deltas
        self.complete_fn = complete
        self.prompts: list[list[dict[str, Any]]] = []

    def start(self, profile: dict[str, Any]) -> None:
        self.events.append("start")

    def stop(self) -> None:
        self.events.append("stop")

    def health(self) -> dict[str, Any]:
        return {"ok": True, "reason": "Backend available", "port": 18081}

    def stream_deltas(
        self,
        messages: list[dict[str, Any]],
        adapters: list[dict[str, Any]],
        scales: list[float],
        params: dict[str, Any],
    ) -> Iterator[tuple[str, str]]:
        self.prompts.append(messages)
        if self.deltas is not None:
            yield from self.deltas(messages)
        else:
            yield ("reasoning", "NEW-REASONING")
            yield ("content", "NEW-ANSWER")

    def complete(
        self,
        messages: list[dict[str, Any]],
        adapters: list[dict[str, Any]],
        scales: list[float],
        params: dict[str, Any],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> dict[str, Any]:
        self.prompts.append(messages)
        if self.complete_fn is not None:
            return self.complete_fn(messages, tools, tool_choice)
        return {"message": {"role": "assistant", "content": "ORIGINAL"}, "timings": None}


def _harness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: FakeStreamProvider,
) -> tuple[TestClient, Store, Path]:
    app = create_app(tmp_path / "mf.db", serve_frontend=False)
    manager = InferenceManager(log_dir=tmp_path)
    manager._make_provider = lambda backend: provider
    model = tmp_path / "fake.gguf"
    model.write_bytes(b"gguf")
    manager.load(str(model), None, None, "llama_server", 18081)
    app.state.inference = manager
    client = TestClient(app)
    store: Store = app.state.store
    store.add_scan_root(str(tmp_path))
    store.set_setting("file_tools_enabled", True)
    return client, store, model


def _sse(text: str) -> list[dict[str, Any]]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


def _append(client: TestClient, chat_id: int, role: str, content: str, reasoning: str = "") -> int:
    response = client.post(
        f"/api/chats/{chat_id}/messages",
        json={"role": role, "content": content, "reasoning": reasoning},
    )
    assert response.status_code == 201
    return int(response.json()["messages"][-1]["id"])


def _tool_call(name: str, arguments: dict[str, Any], call_id: str = "call_1") -> dict[str, Any]:
    return {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ],
        },
        "timings": None,
    }


def _seed_transcript(
    client: TestClient,
    store: Store,
    tmp_path: Path,
    provider: FakeStreamProvider,
) -> dict[str, Any]:
    """Build a three-turn chat with prefix tool results and a discarded future suffix."""
    authorized = tmp_path / "authorized.txt"
    authorized.write_text("AUTHORIZED-CONTEXT-MARKER")
    discarded = tmp_path / "discarded.txt"
    discarded.write_text("DISCARDED-TOOL-MARKER")
    chat_id = client.post("/api/chats", json={"title": "Rerun chat", "skills": ["concise-answers"]}).json()["id"]
    client.post(f"/api/chats/{chat_id}/attachments", json={"path": str(authorized)})

    # Turn 1: prefix tool result (must remain available to the replacement prompt).
    u1 = _append(client, chat_id, "user", "read the authorized file")
    provider.complete_fn = lambda messages, tools, tool_choice: (
        _tool_call("read_file", {"path": str(authorized)})
        if tool_choice == "auto"
        else {"message": {"role": "assistant", "content": "PREFIX-ANSWER"}, "timings": None}
    )
    first = client.post(
        "/api/chat/stream",
        json={"message": "read the authorized file", "history": [], "chat_id": chat_id, "use_tools": True},
    )
    assert first.status_code == 200
    a1 = _append(client, chat_id, "assistant", "PREFIX-ANSWER", "PREFIX-REASONING")

    # Turn 2: the assistant response being rerun.
    u2 = _append(client, chat_id, "user", "second user question")
    provider.complete_fn = lambda messages, tools, tool_choice: {
        "message": {"role": "assistant", "content": "ORIGINAL-ANSWER", "reasoning_content": "ORIGINAL-REASONING"},
        "timings": None,
    }
    second = client.post(
        "/api/chat/stream",
        json={
            "message": "second user question",
            "history": [{"role": "user", "content": "read the authorized file"}, {"role": "assistant", "content": "PREFIX-ANSWER"}],
            "chat_id": chat_id,
            "use_tools": True,
        },
    )
    assert second.status_code == 200
    m2 = _append(client, chat_id, "assistant", "ORIGINAL-ANSWER", "ORIGINAL-REASONING")

    # Turn 3: future messages, summary and tool results that must not leak.
    u3 = _append(client, chat_id, "user", "future user question")
    provider.complete_fn = lambda messages, tools, tool_choice: (
        _tool_call("read_file", {"path": str(discarded)}, "call_future")
        if tool_choice == "auto"
        else {"message": {"role": "assistant", "content": "FUTURE-ANSWER"}, "timings": None}
    )
    future = client.post(
        "/api/chat/stream",
        json={"message": "future user question", "history": [], "chat_id": chat_id, "use_tools": True},
    )
    assert future.status_code == 200
    m3 = _append(client, chat_id, "assistant", "FUTURE-ANSWER", "FUTURE-REASONING")
    store.save_summary(chat_id, u1, m3, "DISCARDED-SUMMARY-MARKER", 10, "hash")
    store.upsert_chat_state(chat_id, {"goal": "KEEP-STATE"})
    store.sync_message_fts(chat_id)
    store.sync_tool_result_fts(chat_id)
    return {
        "chat_id": chat_id,
        "u1": u1,
        "a1": a1,
        "u2": u2,
        "m2": m2,
        "u3": u3,
        "m3": m3,
        "authorized": str(authorized),
        "discarded": str(discarded),
        "version": store.get_chat_version(chat_id),
        "history": [{"role": "user", "content": "read the authorized file"}, {"role": "assistant", "content": "PREFIX-ANSWER"}],
    }


def _rerun_payload(seed: dict[str, Any], *, version: int | None = None) -> dict[str, Any]:
    return {
        "message": "second user question",
        "history": seed["history"],
        "chat_id": seed["chat_id"],
        "skills": ["concise-answers"],
        "use_tools": True,
        "rerun_from_message_id": seed["m2"],
        "expected_transcript_version": seed["version"] if version is None else version,
    }


def _content(events: list[dict[str, Any]]) -> str:
    return "".join(str(event["token"]) for event in events if "token" in event)


def _prompt_text(prompt: list[dict[str, Any]]) -> str:
    return "\n".join(str(message.get("content", "")) for message in prompt)


def test_successful_rerun_replaces_only_discarded_suffix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = FakeStreamProvider([])
    client, store, _ = _harness(tmp_path, monkeypatch, provider)
    seed = _seed_transcript(client, store, tmp_path, provider)
    provider.prompts.clear()
    provider.complete_fn = lambda messages, tools, tool_choice: {
        "message": {"role": "assistant", "content": "NEW-ANSWER", "reasoning_content": "NEW-REASONING"},
        "timings": None,
    }

    response = client.post("/api/chat/stream", json=_rerun_payload(seed))
    assert response.status_code == 200
    events = _sse(response.text)
    assert _content(events) == "NEW-ANSWER"
    rerun_status = next(event for event in events if "rerun_committed" in event)
    assert rerun_status["rerun_committed"] is True
    assert rerun_status["transcript_version"] == seed["version"] + 1
    assert next(event for event in events if "run_status" in event)["run_status"] == "completed"

    # The replacement prompt sees only the kept prefix, authorized context,
    # skills, task state and prefix tool results.
    assert len(provider.prompts) == 1
    prompt = _prompt_text(provider.prompts[0])
    for marker in (
        "read the authorized file",
        "PREFIX-ANSWER",
        "second user question",
        "AUTHORIZED-CONTEXT-MARKER",
        "KEEP-STATE",
        "with a direct answer and mention the paths you used",
    ):
        assert marker in prompt
    for marker in (
        "ORIGINAL-ANSWER",
        "future user question",
        "FUTURE-ANSWER",
        "DISCARDED-SUMMARY-MARKER",
        "DISCARDED-TOOL-MARKER",
    ):
        assert marker not in prompt

    chat = store.get_chat(seed["chat_id"])
    assert chat["transcript_version"] == seed["version"] + 1
    assert chat["skills"] == ["concise-answers"]
    assert len(chat["attachments"]) == 1
    assert [(m["role"], m["content"], m["reasoning"]) for m in chat["messages"]] == [
        ("user", "read the authorized file", ""),
        ("assistant", "PREFIX-ANSWER", "PREFIX-REASONING"),
        ("user", "second user question", ""),
        ("assistant", "NEW-ANSWER", "NEW-REASONING"),
    ]
    assert store.get_active_summary(seed["chat_id"]) is None
    assert store.get_chat_state(seed["chat_id"])["goal"] == "KEEP-STATE"
    with store._connect() as connection:
        fts = connection.execute("SELECT content FROM tool_results_fts WHERE chat_id = ?", (seed["chat_id"],)).fetchall()
    fts_text = "\n".join(row["content"] for row in fts)
    assert "AUTHORIZED-CONTEXT-MARKER" in fts_text
    assert "DISCARDED-TOOL-MARKER" not in fts_text
    store.sync_tool_result_fts(seed["chat_id"])
    with store._connect() as connection:
        refreshed = connection.execute("SELECT content FROM tool_results_fts WHERE chat_id = ?", (seed["chat_id"],)).fetchall()
    assert "DISCARDED-TOOL-MARKER" not in str([row[0] for row in refreshed])


def test_rejected_rerun_preserves_original_transcript(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = FakeStreamProvider([])
    client, store, _ = _harness(tmp_path, monkeypatch, provider)
    seed = _seed_transcript(client, store, tmp_path, provider)
    before = store.get_chat(seed["chat_id"])
    summary_before = store.get_active_summary(seed["chat_id"])
    state_before = store.get_chat_state(seed["chat_id"])
    with store._connect() as connection:
        fts_before = connection.execute("SELECT event_id, content FROM tool_results_fts WHERE chat_id = ?", (seed["chat_id"],)).fetchall()

    # 409 when no model is loaded.
    assert client.post("/api/inference/unload").status_code == 200
    missing_model = client.post("/api/chat/stream", json=_rerun_payload(seed))
    assert missing_model.status_code == 409
    # 409 on a stale transcript version.
    assert client.post("/api/inference/load", json={"model_path": str(tmp_path / "fake.gguf")}).status_code == 200
    stale = client.post("/api/chat/stream", json=_rerun_payload(seed, version=seed["version"] - 1))
    assert stale.status_code == 409
    # 400 on mismatched rerun fields.
    bad = client.post(
        "/api/chat/stream",
        json={"message": "second user question", "chat_id": seed["chat_id"], "rerun_from_message_id": seed["m2"]},
    )
    assert bad.status_code == 400

    assert store.get_chat(seed["chat_id"]) == before
    assert store.get_active_summary(seed["chat_id"]) == summary_before
    assert store.get_chat_state(seed["chat_id"]) == state_before
    with store._connect() as connection:
        assert connection.execute("SELECT event_id, content FROM tool_results_fts WHERE chat_id = ?", (seed["chat_id"],)).fetchall() == fts_before


def test_failed_stream_and_disconnect_preserve_original_transcript(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = FakeStreamProvider([])
    client, store, _ = _harness(tmp_path, monkeypatch, provider)
    seed = _seed_transcript(client, store, tmp_path, provider)
    before = store.get_chat(seed["chat_id"])
    summary_before = store.get_active_summary(seed["chat_id"])

    def failing_complete(messages: list[dict[str, Any]], tools: Any, tool_choice: str) -> dict[str, Any]:
        raise RuntimeError("provider exploded")

    provider.complete_fn = failing_complete
    failed = client.post("/api/chat/stream", json=_rerun_payload(seed))
    assert failed.status_code == 200
    failed_events = _sse(failed.text)
    assert next(event for event in failed_events if "rerun_committed" in event)["rerun_committed"] is False
    assert any(event.get("run_status") == "failed" for event in failed_events)
    assert store.get_chat(seed["chat_id"]) == before
    assert store.get_active_summary(seed["chat_id"]) == summary_before

    entered = threading.Event()
    release = threading.Event()

    def gated_complete(messages: list[dict[str, Any]], tools: Any, tool_choice: str) -> dict[str, Any]:
        entered.set()
        assert release.wait(timeout=TIMEOUT)
        return {"message": {"role": "assistant", "content": "CANCELLED-OUTPUT"}, "timings": None}

    provider.complete_fn = gated_complete
    with client.stream("POST", "/api/chat/stream", json=_rerun_payload(seed)) as stream:
        assert stream.status_code == 200
        with ThreadPoolExecutor(max_workers=1) as pool:
            consumer = pool.submit(lambda: "".join(stream.iter_text()))
            assert entered.wait(timeout=TIMEOUT)
            # Stop the run while the provider is blocked; no replacement may commit.
            runs = store.list_chat_runs(seed["chat_id"])
            stop = client.post(f"/api/agent/runs/{runs[0]['id']}/stop")
            assert stop.status_code == 200
            assert stop.json()["stopped"] is True
            release.set()
            stream_text = consumer.result(timeout=TIMEOUT)
    cancel_events = _sse(stream_text)
    assert next(event for event in cancel_events if "rerun_committed" in event)["rerun_committed"] is False
    assert store.get_chat(seed["chat_id"]) == before
    assert store.get_active_summary(seed["chat_id"]) == summary_before


def test_partial_rerun_status_and_persistence_failure_preserve_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = FakeStreamProvider([])
    client, store, _ = _harness(tmp_path, monkeypatch, provider)
    seed = _seed_transcript(client, store, tmp_path, provider)
    before = store.get_chat(seed["chat_id"])

    # A tool-loop budget that cannot complete still emits final_text; rerun must
    # not replace the original with a partial / blocked answer.
    monkeypatch.setattr("app.routers.inference.AgentBudget", lambda: AgentBudget(max_steps=1, max_tool_calls=0))
    provider.complete_fn = lambda messages, tools, tool_choice: _tool_call(
        "read_file", {"path": seed["authorized"]}
    )
    partial = client.post("/api/chat/stream", json=_rerun_payload(seed))
    assert partial.status_code == 200
    partial_events = _sse(partial.text)
    assert next(event for event in partial_events if "rerun_committed" in event)["rerun_committed"] is False
    assert store.get_chat(seed["chat_id"]) == before

    # A persistence failure inside the commit transaction must roll back cleanly.
    monkeypatch.undo()
    provider.complete_fn = lambda messages, tools, tool_choice: {
        "message": {"role": "assistant", "content": "UNCOMMITTED-ANSWER"}, "timings": None
    }
    original_commit = store.commit_rerun

    def broken_commit(*args: Any, **kwargs: Any) -> Any:
        raise sqlite3.OperationalError("simulated disk failure")

    monkeypatch.setattr(store, "commit_rerun", broken_commit)
    failed_commit = client.post("/api/chat/stream", json=_rerun_payload(seed))
    assert failed_commit.status_code == 200
    failed_events = _sse(failed_commit.text)
    assert next(event for event in failed_events if "rerun_committed" in event)["rerun_committed"] is False
    assert any("original response preserved" in event.get("detail", "") for event in failed_events)
    assert store.get_chat(seed["chat_id"]) == before
    monkeypatch.setattr(store, "commit_rerun", original_commit)


def test_stale_concurrent_edit_during_generation_blocks_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = FakeStreamProvider([])
    client, store, _ = _harness(tmp_path, monkeypatch, provider)
    seed = _seed_transcript(client, store, tmp_path, provider)
    before = store.get_chat(seed["chat_id"])

    def concurrent_edit(messages: list[dict[str, Any]], tools: Any, tool_choice: str) -> dict[str, Any]:
        _append(client, seed["chat_id"], "user", "concurrent edit from another tab")
        return {"message": {"role": "assistant", "content": "STALE-ANSWER"}, "timings": None}

    provider.complete_fn = concurrent_edit
    response = client.post("/api/chat/stream", json=_rerun_payload(seed))
    assert response.status_code == 200
    events = _sse(response.text)
    assert next(event for event in events if "rerun_committed" in event)["rerun_committed"] is False
    assert any("original response preserved" in event.get("detail", "") for event in events)
    after = store.get_chat(seed["chat_id"])
    assert [(m["role"], m["content"]) for m in after["messages"]] == [
        (m["role"], m["content"]) for m in before["messages"]
    ] + [("user", "concurrent edit from another tab")]


def test_rerun_replays_tool_results_without_duplicate_side_effects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool_calls: list[tuple[str, Any]] = []
    note = tmp_path / "note.txt"
    note.write_text("RECORDED-TOOL-RESULT")
    provider = FakeStreamProvider([])
    client, store, _ = _harness(tmp_path, monkeypatch, provider)
    chat_id = client.post("/api/chats", json={"title": "Tool rerun"}).json()["id"]
    u1 = _append(client, chat_id, "user", "use a tool")

    provider.complete_fn = lambda messages, tools, tool_choice: (
        _tool_call("read_file", {"path": str(note)})
        if tool_choice == "auto"
        else {"message": {"role": "assistant", "content": "TOOL-ANSWER"}, "timings": None}
    )
    original = client.post(
        "/api/chat/stream",
        json={"message": "use a tool", "history": [], "chat_id": chat_id, "use_tools": True},
    )
    assert original.status_code == 200
    assert "RECORDED-TOOL-RESULT" in original.text
    m1 = _append(client, chat_id, "assistant", "TOOL-ANSWER", "TOOL-REASONING")
    store.sync_tool_result_fts(chat_id)
    version = store.get_chat_version(chat_id)

    def counting_execute(name: str, arguments: Any, roots: Any) -> str:
        tool_calls.append((name, arguments))
        raise AssertionError("rerun must not execute tools again")

    monkeypatch.setattr("app.agent_runtime.execute_tool", counting_execute)
    provider.prompts.clear()
    rounds = {"count": 0}

    def replay_rounds(messages: list[dict[str, Any]], tools: Any, tool_choice: str) -> dict[str, Any]:
        rounds["count"] += 1
        if tool_choice == "auto" and rounds["count"] == 1:
            return _tool_call("read_file", {"path": str(note)})
        return {"message": {"role": "assistant", "content": "REPLAYED-ANSWER"}, "timings": None}

    provider.complete_fn = replay_rounds
    response = client.post(
        "/api/chat/stream",
        json={
            "message": "use a tool",
            "history": [],
            "chat_id": chat_id,
            "use_tools": True,
            "rerun_from_message_id": m1,
            "expected_transcript_version": version,
        },
    )
    assert response.status_code == 200
    events = _sse(response.text)
    assert next(event for event in events if "rerun_committed" in event)["rerun_committed"] is True, events
    assert "RECORDED-TOOL-RESULT" in response.text
    assert tool_calls == []
    chat = store.get_chat(chat_id)
    assert [m["content"] for m in chat["messages"]] == ["use a tool", "REPLAYED-ANSWER"]
    assert chat["messages"][-1]["reasoning"] == ""


def _snapshot(store: Store, chat_id: int) -> dict[str, Any]:
    chat = store.get_chat(chat_id)
    with store._connect() as connection:
        fts_messages = connection.execute(
            "SELECT message_id, content FROM messages_fts WHERE chat_id = ? ORDER BY message_id",
            (chat_id,),
        ).fetchall()
        fts_tools = connection.execute(
            "SELECT event_id, content FROM tool_results_fts WHERE chat_id = ? ORDER BY event_id",
            (chat_id,),
        ).fetchall()
        runs = connection.execute(
            """
            SELECT id, trigger_message_id, assistant_message_id, retrievable
            FROM agent_runs WHERE chat_id = ? ORDER BY id
            """,
            (chat_id,),
        ).fetchall()
    return {
        "chat": chat,
        "version": store.get_chat_version(chat_id),
        "summary": store.get_active_summary(chat_id),
        "state": store.get_chat_state(chat_id),
        "fts_messages": [tuple(row) for row in fts_messages],
        "fts_tools": [tuple(row) for row in fts_tools],
        "runs": [tuple(row) for row in runs],
        "run_count": len(runs),
    }


def _assert_unchanged(store: Store, chat_id: int, before: dict[str, Any]) -> None:
    assert _snapshot(store, chat_id) == before


def test_rerun_rejects_non_assistant_and_foreign_targets_before_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = FakeStreamProvider([])
    client, store, _ = _harness(tmp_path, monkeypatch, provider)
    seed = _seed_transcript(client, store, tmp_path, provider)
    system_id = _append(client, seed["chat_id"], "system", "trailing system note")
    other_chat = client.post("/api/chats", json={"title": "Other"}).json()["id"]
    foreign_id = _append(client, other_chat, "assistant", "FOREIGN-ANSWER")
    before = _snapshot(store, seed["chat_id"])
    provider.prompts.clear()
    version = store.get_chat_version(seed["chat_id"])

    cases = [
        # Second user message whose preceding prompt is the first user turn.
        {
            "message": "read the authorized file",
            "rerun_from_message_id": seed["u2"],
            "expected_transcript_version": version,
        },
        {
            "message": "second user question",
            "rerun_from_message_id": system_id,
            "expected_transcript_version": version,
        },
        {
            "message": "second user question",
            "rerun_from_message_id": foreign_id,
            "expected_transcript_version": version,
        },
        {
            "message": "second user question",
            "rerun_from_message_id": seed["m2"],
            "expected_transcript_version": version - 1,
        },
    ]
    for payload in cases:
        response = client.post(
            "/api/chat/stream",
            json={
                "history": seed["history"],
                "chat_id": seed["chat_id"],
                "use_tools": True,
                **payload,
            },
        )
        assert response.status_code in {400, 409}, payload
        _assert_unchanged(store, seed["chat_id"], before)
        assert provider.prompts == []


def test_commit_rerun_rejects_non_assistant_targets_inside_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = FakeStreamProvider([])
    client, store, _ = _harness(tmp_path, monkeypatch, provider)
    seed = _seed_transcript(client, store, tmp_path, provider)
    system_id = _append(client, seed["chat_id"], "system", "trailing system note")
    other_chat = client.post("/api/chats", json={"title": "Other"}).json()["id"]
    foreign_id = _append(client, other_chat, "assistant", "FOREIGN-ANSWER")
    before = _snapshot(store, seed["chat_id"])
    version = store.get_chat_version(seed["chat_id"])

    for target in (seed["u2"], system_id, foreign_id):
        with pytest.raises(TranscriptConflictError):
            store.commit_rerun(
                seed["chat_id"],
                version,
                target,
                "HIJACKED-ANSWER",
                "HIJACKED-REASONING",
                trigger_message_id=seed["u1"],
            )
        _assert_unchanged(store, seed["chat_id"], before)

    with pytest.raises(TranscriptConflictError):
        store.commit_rerun(
            seed["chat_id"],
            version - 1,
            seed["m2"],
            "STALE-ANSWER",
            "",
            trigger_message_id=seed["u2"],
        )
    _assert_unchanged(store, seed["chat_id"], before)


def _two_tool_call(path: str, call_id: str) -> dict[str, Any]:
    return _tool_call("read_file", {"path": path}, call_id)


def test_rerun_replays_reused_tool_ids_in_occurrence_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("FIRST-RESULT")
    second.write_text("SECOND-RESULT")
    provider = FakeStreamProvider([])
    client, store, _ = _harness(tmp_path, monkeypatch, provider)
    chat_id = client.post("/api/chats", json={"title": "Reuse ids"}).json()["id"]
    _append(client, chat_id, "user", "read both files")
    rounds = {"count": 0}

    def original_rounds(messages: list[dict[str, Any]], tools: Any, tool_choice: str) -> dict[str, Any]:
        rounds["count"] += 1
        if tool_choice == "auto" and rounds["count"] == 1:
            return _two_tool_call(str(first), "call_0")
        if tool_choice == "auto" and rounds["count"] == 2:
            return _two_tool_call(str(second), "call_0")
        return {"message": {"role": "assistant", "content": "BOTH-READ"}, "timings": None}

    provider.complete_fn = original_rounds
    original = client.post(
        "/api/chat/stream",
        json={"message": "read both files", "history": [], "chat_id": chat_id, "use_tools": True},
    )
    assert original.status_code == 200
    assert "FIRST-RESULT" in original.text
    assert "SECOND-RESULT" in original.text
    assistant_id = _append(client, chat_id, "assistant", "BOTH-READ")
    version = store.get_chat_version(chat_id)

    executed: list[tuple[str, Any]] = []

    def counting_execute(name: str, arguments: Any, roots: Any) -> str:
        executed.append((name, arguments))
        raise AssertionError("rerun must not execute tools again")

    monkeypatch.setattr("app.agent_runtime.execute_tool", counting_execute)
    hook_marker = tmp_path / "hook-ran"
    store.set_setting(
        "hooks",
        [
            {
                "id": "replay-hook",
                "name": "replay-hook",
                "event": "tool_before",
                "command": f"echo ran > {hook_marker}",
                "enabled": True,
                "timeout_s": 5,
            }
        ],
    )
    replay_rounds = {"count": 0}

    def replay_complete(messages: list[dict[str, Any]], tools: Any, tool_choice: str) -> dict[str, Any]:
        replay_rounds["count"] += 1
        if tool_choice == "auto" and replay_rounds["count"] == 1:
            return _two_tool_call(str(first), "call_0")
        if tool_choice == "auto" and replay_rounds["count"] == 2:
            return _two_tool_call(str(second), "call_0")
        tool_contents = [str(message.get("content", "")) for message in messages if message.get("role") == "tool"]
        assert tool_contents == ["FIRST-RESULT", "SECOND-RESULT"]
        return {"message": {"role": "assistant", "content": "REPLAYED-BOTH"}, "timings": None}

    provider.complete_fn = replay_complete
    response = client.post(
        "/api/chat/stream",
        json={
            "message": "read both files",
            "history": [],
            "chat_id": chat_id,
            "use_tools": True,
            "rerun_from_message_id": assistant_id,
            "expected_transcript_version": version,
        },
    )
    assert response.status_code == 200
    events = _sse(response.text)
    assert next(event for event in events if "rerun_committed" in event)["rerun_committed"] is True, events
    assert "FIRST-RESULT" in response.text
    assert "SECOND-RESULT" in response.text
    assert executed == []
    assert not hook_marker.exists()


def test_rerun_replays_repeated_signatures_and_missing_recordings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    note = tmp_path / "note.txt"
    note.write_text("SAME-FILE")
    provider = FakeStreamProvider([])
    client, store, _ = _harness(tmp_path, monkeypatch, provider)
    chat_id = client.post("/api/chats", json={"title": "Repeat signature"}).json()["id"]
    _append(client, chat_id, "user", "read twice")
    rounds = {"count": 0}
    recorded = {"n": 0}

    def original_rounds(messages: list[dict[str, Any]], tools: Any, tool_choice: str) -> dict[str, Any]:
        rounds["count"] += 1
        if tool_choice == "auto" and rounds["count"] <= 2:
            recorded["n"] += 1
            note.write_text(f"RESULT-{recorded['n']}")
            return _two_tool_call(str(note), "call_0")
        return {"message": {"role": "assistant", "content": "TWICE"}, "timings": None}

    provider.complete_fn = original_rounds
    original = client.post(
        "/api/chat/stream",
        json={"message": "read twice", "history": [], "chat_id": chat_id, "use_tools": True},
    )
    assert original.status_code == 200
    assert "RESULT-1" in original.text
    assert "RESULT-2" in original.text
    assistant_id = _append(client, chat_id, "assistant", "TWICE")
    version = store.get_chat_version(chat_id)

    monkeypatch.setattr(
        "app.agent_runtime.execute_tool",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("no live tools")),
    )
    replay_rounds = {"count": 0}

    def replay_complete(messages: list[dict[str, Any]], tools: Any, tool_choice: str) -> dict[str, Any]:
        replay_rounds["count"] += 1
        if tool_choice == "auto" and replay_rounds["count"] <= 2:
            return _two_tool_call(str(note), "call_0")
        if tool_choice == "auto" and replay_rounds["count"] == 3:
            return _two_tool_call(str(tmp_path / "missing.txt"), "call_missing")
        tool_contents = [str(message.get("content", "")) for message in messages if message.get("role") == "tool"]
        assert tool_contents[:2] == ["RESULT-1", "RESULT-2"]
        assert "tool execution disabled during rerun" in tool_contents[2]
        return {"message": {"role": "assistant", "content": "REPLAYED-TWICE"}, "timings": None}

    provider.complete_fn = replay_complete
    response = client.post(
        "/api/chat/stream",
        json={
            "message": "read twice",
            "history": [],
            "chat_id": chat_id,
            "use_tools": True,
            "rerun_from_message_id": assistant_id,
            "expected_transcript_version": version,
        },
    )
    assert response.status_code == 200
    events = _sse(response.text)
    assert next(event for event in events if "rerun_committed" in event)["rerun_committed"] is True, events
    assert "RESULT-1" in response.text
    assert "RESULT-2" in response.text


def _tool_fts(store: Store, chat_id: int) -> str:
    with store._connect() as connection:
        rows = connection.execute(
            "SELECT content FROM tool_results_fts WHERE chat_id = ? ORDER BY event_id",
            (chat_id,),
        ).fetchall()
    return "\n".join(row["content"] for row in rows)


def _seed_two_tool_turns(
    client: TestClient, store: Store, tmp_path: Path, provider: FakeStreamProvider
) -> dict[str, Any]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    prefix = tmp_path / "prefix.txt"
    suffix = tmp_path / "suffix.txt"
    prefix.write_text("PREFIX-TOOL-RESULT")
    suffix.write_text("SUFFIX-TOOL-RESULT")
    chat_id = client.post("/api/chats", json={"title": "Truncate"}).json()["id"]
    u1 = _append(client, chat_id, "user", "read prefix")
    provider.complete_fn = lambda messages, tools, tool_choice: (
        _tool_call("read_file", {"path": str(prefix)})
        if tool_choice == "auto"
        else {"message": {"role": "assistant", "content": "PREFIX-ANSWER"}, "timings": None}
    )
    assert client.post(
        "/api/chat/stream",
        json={"message": "read prefix", "history": [], "chat_id": chat_id, "use_tools": True},
    ).status_code == 200
    a1 = _append(client, chat_id, "assistant", "PREFIX-ANSWER")
    u2 = _append(client, chat_id, "user", "read suffix")
    provider.complete_fn = lambda messages, tools, tool_choice: (
        _tool_call("read_file", {"path": str(suffix)}, "call_suffix")
        if tool_choice == "auto"
        else {"message": {"role": "assistant", "content": "SUFFIX-ANSWER"}, "timings": None}
    )
    assert client.post(
        "/api/chat/stream",
        json={"message": "read suffix", "history": [], "chat_id": chat_id, "use_tools": True},
    ).status_code == 200
    a2 = _append(client, chat_id, "assistant", "SUFFIX-ANSWER")
    system_id = _append(client, chat_id, "system", "trailing system")
    store.sync_tool_result_fts(chat_id)
    return {"chat_id": chat_id, "u1": u1, "a1": a1, "u2": u2, "a2": a2, "system_id": system_id}


def test_explicit_truncation_retires_only_discarded_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = FakeStreamProvider([])
    client, store, _ = _harness(tmp_path, monkeypatch, provider)

    user_cut = _seed_two_tool_turns(client, store, tmp_path, provider)
    assert store.delete_messages_from(user_cut["chat_id"], user_cut["u2"]) is True
    remaining = store.get_chat(user_cut["chat_id"])
    assert [m["content"] for m in remaining["messages"]] == ["read prefix", "PREFIX-ANSWER"]
    store.sync_tool_result_fts(user_cut["chat_id"])
    fts = _tool_fts(store, user_cut["chat_id"])
    assert "PREFIX-TOOL-RESULT" in fts
    assert "SUFFIX-TOOL-RESULT" not in fts

    assistant_cut = _seed_two_tool_turns(client, store, tmp_path / "assistant", provider)
    assert store.delete_messages_from(assistant_cut["chat_id"], assistant_cut["a2"]) is True
    remaining = store.get_chat(assistant_cut["chat_id"])
    assert [m["content"] for m in remaining["messages"]] == [
        "read prefix",
        "PREFIX-ANSWER",
        "read suffix",
    ]
    store.sync_tool_result_fts(assistant_cut["chat_id"])
    fts = _tool_fts(store, assistant_cut["chat_id"])
    assert "PREFIX-TOOL-RESULT" in fts
    assert "SUFFIX-TOOL-RESULT" not in fts

    system_cut = _seed_two_tool_turns(client, store, tmp_path / "system", provider)
    assert store.delete_messages_from(system_cut["chat_id"], system_cut["system_id"]) is True
    remaining = store.get_chat(system_cut["chat_id"])
    assert [m["content"] for m in remaining["messages"]] == [
        "read prefix",
        "PREFIX-ANSWER",
        "read suffix",
        "SUFFIX-ANSWER",
    ]
    store.sync_tool_result_fts(system_cut["chat_id"])
    fts = _tool_fts(store, system_cut["chat_id"])
    assert "PREFIX-TOOL-RESULT" in fts
    assert "SUFFIX-TOOL-RESULT" in fts


@pytest.mark.parametrize("gap_role", ["system", "assistant"])
def test_rerun_prefix_does_not_duplicate_user_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gap_role: str
) -> None:
    provider = FakeStreamProvider([])
    client, store, _ = _harness(tmp_path, monkeypatch, provider)
    chat_id = client.post("/api/chats", json={"title": "System gap"}).json()["id"]
    _append(client, chat_id, "user", "first")
    _append(client, chat_id, "assistant", "one")
    _append(client, chat_id, "user", "prompt with system gap")
    _append(client, chat_id, gap_role, "intervening reply")
    assistant_id = _append(client, chat_id, "assistant", "ORIGINAL")
    version = store.get_chat_version(chat_id)
    provider.prompts.clear()
    provider.complete_fn = lambda messages, tools, tool_choice: {
        "message": {"role": "assistant", "content": "REPLACED"},
        "timings": None,
    }
    response = client.post(
        "/api/chat/stream",
        json={
            "message": "prompt with system gap",
            "history": [],
            "chat_id": chat_id,
            "use_tools": True,
            "rerun_from_message_id": assistant_id,
            "expected_transcript_version": version,
        },
    )
    assert response.status_code == 200
    events = _sse(response.text)
    assert next(event for event in events if "rerun_committed" in event)["rerun_committed"] is True, events
    assert len(provider.prompts) == 1
    user_turns = [
        message["content"]
        for message in provider.prompts[0]
        if message.get("role") == "user" and message.get("content") == "prompt with system gap"
    ]
    assert user_turns == ["prompt with system gap"]

def _seed_shared_trigger_sibling_assistants(
    client: TestClient,
    store: Store,
    tmp_path: Path,
) -> dict[str, Any]:
    """Two assistant messages and runs on the same user trigger, each with tool results."""
    kept_path = tmp_path / "kept-sibling.txt"
    discard_path = tmp_path / "discard-sibling.txt"
    kept_path.write_text("KEPT-SIBLING-TOOL")
    discard_path.write_text("DISCARD-SIBLING-TOOL")
    chat_id = client.post("/api/chats", json={"title": "Shared trigger"}).json()["id"]
    u1 = _append(client, chat_id, "user", "warmup")
    _append(client, chat_id, "assistant", "warmup-answer")
    u2 = _append(client, chat_id, "user", "shared trigger question")

    kept_run = store.create_run(chat_id, {}, trigger_message_id=u2)
    store.add_run_event(kept_run, "tool_result", {"content": "KEPT-SIBLING-TOOL"})
    a_keep = _append(client, chat_id, "assistant", "KEPT-ASSISTANT-ANSWER", "kept-reasoning")

    discard_run = store.create_run(chat_id, {}, trigger_message_id=u2)
    store.add_run_event(discard_run, "tool_result", {"content": "DISCARD-SIBLING-TOOL"})
    a_discard = _append(client, chat_id, "assistant", "DISCARD-ASSISTANT-ANSWER", "discard-reasoning")

    store.sync_tool_result_fts(chat_id)
    return {
        "chat_id": chat_id,
        "u2": u2,
        "a_keep": a_keep,
        "a_discard": a_discard,
        "kept_run": kept_run,
        "discard_run": discard_run,
        "version": store.get_chat_version(chat_id),
    }


def _run_retrievable_flags(store: Store, chat_id: int, run_ids: list[int]) -> dict[int, int]:
    with store._connect() as connection:
        rows = connection.execute(
            "SELECT id, retrievable FROM agent_runs WHERE chat_id = ? AND id IN ({})".format(
                ",".join("?" for _ in run_ids)
            ),
            [chat_id, *run_ids],
        ).fetchall()
    return {int(row["id"]): int(row["retrievable"]) for row in rows}


@pytest.mark.parametrize("legacy_trigger", [True, False])
def test_truncation_retires_only_deleted_assistant_on_shared_trigger(
    legacy_trigger: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = FakeStreamProvider([])
    client, store, _ = _harness(tmp_path, monkeypatch, provider)
    seed = _seed_shared_trigger_sibling_assistants(client, store, tmp_path)

    if legacy_trigger:
        with store._connect() as connection:
            connection.execute(
                "UPDATE agent_runs SET trigger_message_id = NULL WHERE id = ?", (seed["kept_run"],)
            )
    assert store.delete_messages_from(seed["chat_id"], seed["a_discard"]) is True
    chat = store.get_chat(seed["chat_id"])
    assert [m["content"] for m in chat["messages"]] == [
        "warmup",
        "warmup-answer",
        "shared trigger question",
        "KEPT-ASSISTANT-ANSWER",
    ]
    flags = _run_retrievable_flags(store, seed["chat_id"], [seed["kept_run"], seed["discard_run"]])
    assert flags[seed["kept_run"]] == 1
    assert flags[seed["discard_run"]] == 0

    fts = _tool_fts(store, seed["chat_id"])
    assert "KEPT-SIBLING-TOOL" in fts
    assert "DISCARD-SIBLING-TOOL" not in fts

    store.sync_tool_result_fts(seed["chat_id"])
    refreshed = _tool_fts(store, seed["chat_id"])
    assert "KEPT-SIBLING-TOOL" in refreshed
    assert "DISCARD-SIBLING-TOOL" not in refreshed


def test_rerun_retires_only_replaced_assistant_on_shared_trigger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = FakeStreamProvider([])
    client, store, _ = _harness(tmp_path, monkeypatch, provider)
    seed = _seed_shared_trigger_sibling_assistants(client, store, tmp_path)

    provider.complete_fn = lambda messages, tools, tool_choice: {
        "message": {
            "role": "assistant",
            "content": "REPLACED-ASSISTANT-ANSWER",
            "reasoning_content": "replaced-reasoning",
        },
        "timings": None,
    }
    response = client.post(
        "/api/chat/stream",
        json={
            "message": "shared trigger question",
            "history": [
                {"role": "user", "content": "warmup"},
                {"role": "assistant", "content": "warmup-answer"},
            ],
            "chat_id": seed["chat_id"],
            "use_tools": True,
            "rerun_from_message_id": seed["a_discard"],
            "expected_transcript_version": seed["version"],
        },
    )
    assert response.status_code == 200
    events = _sse(response.text)
    assert next(event for event in events if "rerun_committed" in event)["rerun_committed"] is True

    chat = store.get_chat(seed["chat_id"])
    assert [m["content"] for m in chat["messages"]] == [
        "warmup",
        "warmup-answer",
        "shared trigger question",
        "KEPT-ASSISTANT-ANSWER",
        "REPLACED-ASSISTANT-ANSWER",
    ]
    flags = _run_retrievable_flags(store, seed["chat_id"], [seed["kept_run"], seed["discard_run"]])
    assert flags[seed["kept_run"]] == 1
    assert flags[seed["discard_run"]] == 0

    fts = _tool_fts(store, seed["chat_id"])
    assert "KEPT-SIBLING-TOOL" in fts
    assert "DISCARD-SIBLING-TOOL" not in fts

    store.sync_tool_result_fts(seed["chat_id"])
    refreshed = _tool_fts(store, seed["chat_id"])
    assert "KEPT-SIBLING-TOOL" in refreshed
    assert "DISCARD-SIBLING-TOOL" not in refreshed
