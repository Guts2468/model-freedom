"""Barrier/event regressions for compaction provider pinning and stale-summary rejection."""
from __future__ import annotations

import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app import token_count
from app.inference import InferenceBusyError, InferenceManager
from app.main import create_app
from app.providers.base import ServingBackend

TIMEOUT = 5.0


class SyntheticProvider:
    def __init__(
        self,
        name: str,
        *,
        port: int = 18191,
        response: str | None = None,
        barrier: threading.Barrier | None = None,
        fail: bool = False,
        required_calls: int = 1,
        block_tokenize: bool = False,
    ) -> None:
        self.name = name
        self.port = port
        self.response = response
        self.block_tokenize = block_tokenize
        self.tokenize_entered = threading.Event()
        self.tokenize_release = threading.Event()
        self.barrier = barrier
        self.fail = fail
        self.required_calls = required_calls
        self.entered = threading.Event()
        self.release = threading.Event()
        self.all_started = threading.Event()
        self.calls: list[dict[str, Any]] = []
        self.tokenize_calls: list[dict[str, Any]] = []
        self.http = self
        self._lock = threading.Lock()
        self._count = 0

    def health(self) -> dict[str, Any]:
        return {"ok": True, "backend": "llama_server", "port": self.port}

    def stop(self) -> None:
        return None

    def post(self, url: str, json: dict[str, Any], timeout: float) -> Any:
        self.tokenize_calls.append({"url": url, "json": json, "timeout": timeout})
        content = str(json.get("content") or "")
        if self.block_tokenize and "/tokenize" in url:
            self.tokenize_entered.set()
            assert self.tokenize_release.wait(timeout=TIMEOUT), "tokenization was never released"

        class Response:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict[str, Any]:
                return {"tokens": list(range(max(1, len(content) // 4)))}

        return Response()

    def complete(
        self,
        messages: list[dict[str, Any]],
        adapters: list[dict[str, Any]],
        scales: list[float],
        params: dict[str, Any],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> dict[str, Any]:
        with self._lock:
            self._count += 1
            call_number = self._count
            self.calls.append(
                {
                    "messages": list(messages),
                    "params": dict(params),
                    "call": call_number,
                }
            )
            if self._count >= self.required_calls:
                self.all_started.set()
        self.entered.set()
        if self.barrier is not None:
            self.barrier.wait(timeout=TIMEOUT)
        assert self.release.wait(timeout=TIMEOUT), "compaction generation was never released"
        if self.fail:
            raise RuntimeError("synthetic provider failure")
        if self.response is not None:
            return {"message": {"role": "assistant", "content": self.response}, "timings": None}
        update = {
            "summary": f"summary-{call_number} from {self.name}",
            "task_state": {"next_action": f"next-{call_number}"},
        }
        return {
            "message": {"role": "assistant", "content": json.dumps(update)},
            "timings": None,
        }


def _make_app(tmp_path: Path, provider: SyntheticProvider | None):
    app = create_app(db_path=tmp_path / "mf.db", serve_frontend=False)
    manager = InferenceManager(shutdown_drain_s=0)
    if provider is not None:
        manager.provider = provider
        manager.backend = ServingBackend.llama_server
        manager.parameters = {"n_ctx": 1024}
    app.state.inference = manager
    return TestClient(app), app, manager


def _seed(client: TestClient, chat_id: int, count: int = 12) -> list[dict[str, Any]]:
    store = client.app.state.store
    for index in range(count):
        store.append_message(
            chat_id,
            "user" if index % 2 == 0 else "assistant",
            f"message {index} unique-{index}",
        )
    return store.get_chat(chat_id)["messages"]


def _new_chat(client: TestClient, title: str = "Compaction") -> int:
    return int(client.post("/api/chats", json={"title": title}).json()["id"])


def _compact_async(client: TestClient, chat_id: int):
    return client.post(f"/api/chats/{chat_id}/compact")


def test_manual_compact_uses_atomic_pin_provider_for_generation_and_tokens(tmp_path: Path):
    token_count._TOKEN_CACHE.clear()
    old = SyntheticProvider("previous", port=18192)
    old.http = Mock()
    old.http.post.return_value.json.return_value = {"tokens": [0] * 90}
    assert token_count.count_tokens("summary-1 from captured", old) == 90
    provider = SyntheticProvider("captured", port=18192)
    provider.release.set()
    app = create_app(db_path=tmp_path / "mf.db", serve_frontend=False)
    state: dict[str, Any] = {"leased": 0, "released": 0, "status_calls": 0}

    class Lease:
        def __init__(self) -> None:
            self.provider = provider
            self.active = True
            self.released = False

        def release(self) -> None:
            self.active = False
            self.released = True
            state["released"] += 1

    lease = Lease()

    class StrictPinManager:
        def __init__(self) -> None:
            self.completed: list[Any] = []

        def pin(self):
            state["leased"] += 1
            return lease, {
                "loaded": True,
                "backend": "llama_server",
                "parameters": {"n_ctx": 1024},
                "port": provider.port,
            }

        def status(self):
            state["status_calls"] += 1
            raise AssertionError("manual compact must use the atomic pin status snapshot")

        def shutdown(self, timeout=None):
            return {"loaded": False}

        def unload(self):
            return {"loaded": False}

        def complete(
            self,
            messages: list[dict[str, Any]],
            parameters: dict[str, Any] | None = None,
            adapters: Any = None,
            tools: Any = None,
            tool_choice: str = "auto",
            pin: Any = None,
        ) -> dict[str, Any]:
            assert pin is lease and pin.active
            self.completed.append(pin)
            provider.release.set()
            return provider.complete(

                messages,
                [],
                [],
                parameters or {},
                tools=tools,
                tool_choice=tool_choice,
            )

    manager = StrictPinManager()
    app.state.inference = manager
    client = TestClient(app)
    with client:
        chat = client.post("/api/chats", json={"title": "Pinned"}).json()
        chat_id = int(chat["id"])
        _seed(client, chat_id, 10)
        response = client.post(f"/api/chats/{chat_id}/compact")
    assert response.status_code == 200
    result = response.json()
    assert result["summary_updated"] is True
    assert result["summary"]["content"].startswith("summary-1 from captured")
    assert state == {"leased": 1, "released": 1, "status_calls": 0}
    assert not lease.active
    assert manager.completed == [lease]
    assert response.json()["summary"]["tokens"] == len("summary-1 from captured") // 4
    assert provider.calls and provider.tokenize_calls
    assert all(call["url"].endswith(":18192/tokenize") for call in provider.tokenize_calls)


def test_manual_compact_without_model_returns_model_not_loaded_and_releases_pin(tmp_path: Path):
    client, app, manager = _make_app(tmp_path, None)
    store = app.state.store
    with client:
        chat_id = _new_chat(client)
        _seed(client, chat_id, 10)
        response = client.post(f"/api/chats/{chat_id}/compact")
    assert response.status_code == 200
    result = response.json()
    assert result["summary_updated"] is False
    assert result["reason"] == "model_not_loaded"
    assert result["summary"] is None
    assert store.list_summary_ranges(chat_id) == []
    assert manager._active_calls == 0
    assert not manager._pins
    assert manager._idle.is_set()


def test_manual_compact_model_error_falls_back_and_releases_pin(tmp_path: Path):
    provider = SyntheticProvider("failing", fail=True)
    provider.release.set()
    client, app, manager = _make_app(tmp_path, provider)
    store = app.state.store
    with client:
        chat_id = _new_chat(client)
        _seed(client, chat_id, 10)
        response = client.post(f"/api/chats/{chat_id}/compact")
        assert response.status_code == 200
        result = response.json()
        assert result["summary_updated"] is True
        assert result["fallback"] is True
        assert result["reason"] == "invalid_model_json"
        assert result["summary"]["content"]
        assert len(provider.calls) == 2
        assert manager._active_calls == 0
        assert not manager._pins
        assert manager._idle.is_set()
        assert len(store.list_summary_ranges(chat_id)) == 1


def test_manual_compact_holds_pin_during_generation_and_releases_after(tmp_path: Path):
    provider = SyntheticProvider("held")
    client, app, manager = _make_app(tmp_path, provider)
    with client:
        chat_id = _new_chat(client)
        _seed(client, chat_id, 10)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_compact_async, client, chat_id)
            assert provider.entered.wait(timeout=TIMEOUT)
            with pytest.raises(InferenceBusyError, match="busy"):
                manager.unload()
            provider.release.set()
            response = future.result(timeout=TIMEOUT)
        assert response.status_code == 200
        assert response.json()["summary_updated"] is True
        assert manager._active_calls == 0
        assert not manager._pins
        assert manager._idle.is_set()


def test_manual_compact_releases_pin_on_unexpected_save_failure(tmp_path: Path, monkeypatch):
    provider = SyntheticProvider("save-fail")
    provider.release.set()
    app = create_app(db_path=tmp_path / "mf.db", serve_frontend=False)
    manager = InferenceManager(shutdown_drain_s=0)
    manager.provider = provider
    manager.backend = ServingBackend.llama_server
    manager.parameters = {"n_ctx": 1024}
    app.state.inference = manager
    client = TestClient(app, raise_server_exceptions=False)
    with client:
        chat_id = int(client.post("/api/chats", json={"title": "Failure"}).json()["id"])
        _seed(client, chat_id, 10)

        def broken_save(*args: Any, **kwargs: Any):
            raise sqlite3.OperationalError("simulated disk failure")

        monkeypatch.setattr(app.state.store, "save_summary", broken_save)
        response = client.post(f"/api/chats/{chat_id}/compact")
    assert response.status_code == 500
    assert manager._active_calls == 0
    assert not manager._pins
    assert manager._idle.is_set()


def test_manual_compact_rejects_append_race_and_preserves_summary_state_fts_budget(tmp_path: Path):
    provider = SyntheticProvider("append-race")
    client, app, _manager = _make_app(tmp_path, provider)
    store = app.state.store
    with client:
        chat_id = _new_chat(client)
        messages = _seed(client, chat_id, 12)
        old = store.save_summary(
            chat_id,
            messages[0]["id"],
            messages[1]["id"],
            "valid old summary",
            5,
            "old-hash",
        )
        store.sync_message_fts(chat_id)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_compact_async, client, chat_id)
            assert provider.entered.wait(timeout=TIMEOUT)
            store.append_message(chat_id, "user", "concurrent append")
            store.sync_message_fts(chat_id)
            with store._connect() as connection:
                fts_before = connection.execute(
                    "SELECT message_id, content FROM messages_fts WHERE chat_id = ? ORDER BY message_id",
                    (chat_id,),
                ).fetchall()
            provider.release.set()
            response = future.result(timeout=TIMEOUT)
        assert response.status_code == 200
        result = response.json()
        assert result["summary_updated"] is False
        assert result["reason"] == "stale_summary"
        assert result["summary"]["content"] == "valid old summary"
        assert result["summary"]["id"] == old["id"]
        assert result["state"]["next_action"] == ""
        assert store.get_active_summary(chat_id)["content"] == "valid old summary"
        ranges = store.list_summary_ranges(chat_id)
        assert len(ranges) == 1
        assert ranges[0]["id"] == old["id"]
        assert ranges[0]["source_hash"] == "old-hash"
        with store._connect() as connection:
            fts_after = connection.execute(
                "SELECT message_id, content FROM messages_fts WHERE chat_id = ? ORDER BY message_id",
                (chat_id,),
            ).fetchall()
        assert [tuple(row) for row in fts_after] == [tuple(row) for row in fts_before]
        assert store.get_chat(chat_id)["messages"][-1]["content"] == "concurrent append"
        preview = client.get(f"/api/chats/{chat_id}/context", params={"message": "next"})
        assert preview.status_code == 200
        preview_data = preview.json()
        assert preview_data["total_tokens"] > 0
        assert any(section["name"] == "rolling_summary" for section in preview_data["sections"])
        assert preview_data["total_tokens"] <= preview_data["budget_tokens"]


def test_manual_compact_rejects_truncation_race(tmp_path: Path):
    provider = SyntheticProvider("truncate-race")
    client, app, _manager = _make_app(tmp_path, provider)
    store = app.state.store
    with client:
        chat_id = _new_chat(client)
        messages = _seed(client, chat_id, 12)
        old = store.save_summary(
            chat_id,
            messages[0]["id"],
            messages[1]["id"],
            "valid old summary",
            5,
            "old-hash",
        )
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_compact_async, client, chat_id)
            assert provider.entered.wait(timeout=TIMEOUT)
            assert store.delete_messages_from(chat_id, messages[5]["id"]) is True
            provider.release.set()
            response = future.result(timeout=TIMEOUT)
        assert response.status_code == 200
        result = response.json()
        assert result["summary_updated"] is False
        assert result["reason"] == "stale_summary"
        assert result["summary"]["id"] == old["id"]
        assert store.get_active_summary(chat_id)["content"] == "valid old summary"
        assert len(store.get_chat(chat_id)["messages"]) == 5


def test_manual_compact_rejects_rerun_race(tmp_path: Path):
    provider = SyntheticProvider("rerun-race")
    client, app, _manager = _make_app(tmp_path, provider)
    store = app.state.store
    with client:
        chat_id = _new_chat(client)
        messages = _seed(client, chat_id, 12)
        old = store.save_summary(
            chat_id,
            messages[0]["id"],
            messages[1]["id"],
            "valid old summary",
            5,
            "old-hash",
        )
        version = store.get_chat_version(chat_id)
        last_assistant = messages[-1]
        last_user = messages[-2]
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_compact_async, client, chat_id)
            assert provider.entered.wait(timeout=TIMEOUT)
            store.commit_rerun(
                chat_id,
                int(version),
                int(last_assistant["id"]),
                "rerun replacement",
                "",
                trigger_message_id=int(last_user["id"]),
            )
            provider.release.set()
            response = future.result(timeout=TIMEOUT)
        assert response.status_code == 200
        result = response.json()
        assert result["summary_updated"] is False
        assert result["reason"] == "stale_summary"
        assert result["summary"]["id"] == old["id"]
        assert store.get_active_summary(chat_id)["content"] == "valid old summary"
        assert store.get_chat(chat_id)["messages"][-1]["content"] == "rerun replacement"


def test_manual_compact_rejects_chat_deletion_race(tmp_path: Path):
    provider = SyntheticProvider("delete-race")
    client, app, _manager = _make_app(tmp_path, provider)
    store = app.state.store
    with client:
        chat_id = _new_chat(client)
        _seed(client, chat_id, 12)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_compact_async, client, chat_id)
            assert provider.entered.wait(timeout=TIMEOUT)
            assert store.delete_chat(chat_id) is True
            provider.release.set()
            response = future.result(timeout=TIMEOUT)
        assert response.status_code == 200
        result = response.json()
        assert result["summary_updated"] is False
        assert result["reason"] == "stale_summary"
        assert result["summary"] is None
        assert store.get_chat(chat_id) is None


def test_overlapping_compactions_only_one_writer_commits(tmp_path: Path):
    provider = SyntheticProvider(
        "overlap",
        barrier=threading.Barrier(2, timeout=TIMEOUT),
        required_calls=2,
    )
    client, app, _manager = _make_app(tmp_path, provider)
    store = app.state.store
    with client:
        chat_id = _new_chat(client)
        _seed(client, chat_id, 12)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(_compact_async, client, chat_id) for _ in range(2)]
            assert provider.all_started.wait(timeout=TIMEOUT)
            provider.release.set()
            responses = [future.result(timeout=TIMEOUT) for future in futures]
        results = [response.json() for response in responses]
        assert all(response.status_code == 200 for response in responses)
        winners = [item for item in results if item["summary_updated"]]
        losers = [item for item in results if not item["summary_updated"]]
        assert len(winners) == 1
        assert len(losers) == 1
        assert losers[0]["reason"] == "stale_summary"
        active = store.get_active_summary(chat_id)
        assert active is not None
        assert active["content"] == winners[0]["summary"]["content"]
        assert losers[0]["summary"]["content"] == active["content"]
        assert store.get_chat_state(chat_id)["next_action"] == winners[0]["state"]["next_action"]
        assert len(store.list_summary_ranges(chat_id)) == 1


def test_failed_pin_cannot_fall_through_to_newly_loaded_model(tmp_path, monkeypatch):
    client, app, manager = _make_app(tmp_path, None)
    calls = []

    def fail_pin():
        raise RuntimeError("No model is loaded")

    def complete(*args, **kwargs):
        calls.append(kwargs)
        return {"message": {"content": '{"summary":"wrong provider"}'}}

    with client:
        chat_id = _new_chat(client)
        _seed(client, chat_id, 10)
        monkeypatch.setattr(manager, "pin", fail_pin)
        monkeypatch.setattr(manager, "status", lambda: {"loaded": True})
        monkeypatch.setattr(manager, "complete", complete)
        response = client.post(f"/api/chats/{chat_id}/compact")
    assert not calls
    assert response.json()["reason"] == "model_not_loaded"
    assert app.state.store.get_active_summary(chat_id) is None


def test_manual_compaction_rejected_during_shutdown(tmp_path):
    client, app, manager = _make_app(tmp_path, None)
    with client:
        chat_id = _new_chat(client)
        _seed(client, chat_id, 10)
        manager.shutdown()
        response = client.post(f"/api/chats/{chat_id}/compact")
    assert response.status_code == 409
    assert app.state.store.get_active_summary(chat_id) is None


@pytest.mark.parametrize("phase", ["generation", "tokenization"])
def test_manual_compact_rejects_state_patch(tmp_path: Path, phase: str):
    provider = SyntheticProvider("state-race", block_tokenize=phase == "tokenization")
    entered, release = provider.entered, provider.release
    if phase == "tokenization":
        provider.release.set()
        entered, release = provider.tokenize_entered, provider.tokenize_release
    client, app, _manager = _make_app(tmp_path, provider)
    store = app.state.store
    with client:
        chat_id = _new_chat(client)
        messages = _seed(client, chat_id, 12)
        old = store.save_summary(
            chat_id,
            messages[0]["id"],
            messages[1]["id"],
            "valid old summary",
            5,
            "old-hash",
        )
        store.upsert_chat_state(chat_id, {"next_action": "before"})
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_compact_async, client, chat_id)
            assert entered.wait(timeout=TIMEOUT)
            patched = client.patch(
                f"/api/chats/{chat_id}/state",
                json={"next_action": "patched during compaction"},
            )
            assert patched.status_code == 200
            release.set()
            response = future.result(timeout=TIMEOUT)
        assert response.status_code == 200
        result = response.json()
        assert result["summary_updated"] is False
        assert result["reason"] == "stale_summary"
        assert result["summary"]["id"] == old["id"]
        assert result["summary"]["content"] == "valid old summary"
        assert result["state"]["next_action"] == "patched during compaction"
        active = store.get_active_summary(chat_id)
        assert active is not None
        assert active["id"] == old["id"]
        assert active["content"] == "valid old summary"
        assert store.get_chat_state(chat_id)["next_action"] == "patched during compaction"
        assert [row["id"] for row in store.list_summary_ranges(chat_id)] == [old["id"]]


def test_manual_compact_rejects_patch_creating_absent_state_during_tokenization(tmp_path: Path):
    provider = SyntheticProvider("absent-state-race", block_tokenize=True)
    provider.release.set()
    client, app, _manager = _make_app(tmp_path, provider)
    store = app.state.store
    with client:
        chat_id = _new_chat(client)
        _seed(client, chat_id, 10)
        assert store.chat_state_exists(chat_id) is False
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_compact_async, client, chat_id)
            assert provider.tokenize_entered.wait(timeout=TIMEOUT)
            patched = client.patch(
                f"/api/chats/{chat_id}/state",
                json={"next_action": "created during compaction"},
            )
            assert patched.status_code == 200
            provider.tokenize_release.set()
            response = future.result(timeout=TIMEOUT)
        assert response.status_code == 200
        result = response.json()
        assert result["summary_updated"] is False
        assert result["reason"] == "stale_summary"
        assert result["summary"] is None
        assert result["state"]["next_action"] == "created during compaction"
        assert store.get_chat_state(chat_id)["next_action"] == "created during compaction"
        assert store.get_active_summary(chat_id) is None
        assert store.list_summary_ranges(chat_id) == []
