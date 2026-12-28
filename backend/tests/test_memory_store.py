import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

from app.store import Store, TranscriptConflictError


@pytest.fixture
def store():
    instance = Store(":memory:")
    try:
        yield instance
    finally:
        instance.close()


def test_memory_store_keeps_tables_and_data_across_connections(store) -> None:
    store.set_setting("mode", "memory")
    store.add_scan_root("/models")
    chat_id = store.create_chat({"title": "Memory chat"})
    store.append_message(chat_id, "user", "hello")

    assert store.get_setting("mode") == "memory"
    assert store.list_scan_roots() == ["/models"]
    assert store.get_chat(chat_id)["messages"][0]["content"] == "hello"


def test_memory_store_accepts_path_sentinel() -> None:
    with closing(Store(Path(":memory:"))) as store:
        store.set_setting("path_kind", "sentinel")
        assert store.get_setting("path_kind") == "sentinel"


def test_memory_stores_are_independent(store) -> None:
    store.set_setting("value", "first")
    with closing(Store(":memory:")) as second:
        assert second.get_setting("value") is None


def test_memory_store_rolls_back_whole_transaction_on_error(store) -> None:
    chat_id = store.create_chat({})
    store.upsert_chat_state(chat_id, {"next_action": "original"})
    old_summary = store.save_summary(chat_id, 1, 1, "old", 1, "old-hash")
    with store._connect() as connection:
        connection.execute(
            """CREATE TRIGGER reject_summary BEFORE INSERT ON chat_summaries
               BEGIN SELECT RAISE(ABORT, 'summary blocked'); END"""
        )

    with pytest.raises(sqlite3.IntegrityError):
        store.save_summary(
            chat_id,
            1,
            2,
            "new",
            1,
            "new-hash",
            state_fields={"next_action": "changed"},
        )

    assert store.get_active_summary(chat_id)["id"] == old_summary["id"]
    assert store.get_chat_state(chat_id)["next_action"] == "original"


def test_memory_store_serializes_transactions_across_threads(store) -> None:
    store.set_setting("value", 1)
    holder_started = threading.Event()
    release_holder = threading.Event()
    reader_finished = threading.Event()

    def holder() -> None:
        with store._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "UPDATE settings SET value_json = '2' WHERE key = 'value'"
            )
            holder_started.set()
            assert release_holder.wait(timeout=2)

    def reader() -> None:
        assert holder_started.wait(timeout=2)
        store.get_setting("value")
        reader_finished.set()

    holder_thread = threading.Thread(target=holder)
    reader_thread = threading.Thread(target=reader)
    holder_thread.start()
    reader_thread.start()
    try:
        assert holder_started.wait(timeout=2)
        assert not reader_finished.wait(timeout=0.2)
        release_holder.set()
        holder_thread.join(timeout=2)
        reader_thread.join(timeout=2)
        assert not holder_thread.is_alive()
        assert not reader_thread.is_alive()
        assert reader_finished.is_set()
    finally:
        release_holder.set()
        holder_thread.join(timeout=2)
        reader_thread.join(timeout=2)
    assert store.get_setting("value") == 2


def test_memory_store_handles_concurrent_writes(store) -> None:

    def write(index: int) -> int:
        chat_id = store.create_chat({"title": f"chat-{index}"})
        store.append_message(chat_id, "user", f"message-{index}")
        return chat_id

    with ThreadPoolExecutor(max_workers=8) as pool:
        chat_ids = list(pool.map(write, range(40)))

    assert len(set(chat_ids)) == 40
    assert len(store.list_chats()) == 40


def test_memory_store_update_profile_uses_immediate_transaction(store) -> None:
    profile_id = store.save_profile({"name": "First", "model_path": "/m.gguf"})

    updated = store.update_profile(profile_id, {"name": "Second"})

    assert updated is not None
    assert updated["name"] == "Second"
    assert store.get_profile(profile_id)["name"] == "Second"
    assert store.update_profile(999, {"name": "Missing"}) is None


def test_memory_store_commit_rerun_is_atomic(store) -> None:
    chat_id = store.create_chat({"title": "Rerun"})
    store.append_message(chat_id, "user", "question")
    store.append_message(chat_id, "assistant", "old answer")
    chat = store.get_chat(chat_id)
    user_id = chat["messages"][0]["id"]
    assistant_id = chat["messages"][1]["id"]
    version = chat["transcript_version"]

    new_message_id, new_version = store.commit_rerun(
        chat_id,
        version,
        assistant_id,
        "new answer",
        "new reasoning",
        trigger_message_id=user_id,
    )

    assert new_message_id != assistant_id
    assert new_version == version + 1
    assert store.get_chat(chat_id)["messages"][-1]["content"] == "new answer"
    with pytest.raises(TranscriptConflictError):
        store.commit_rerun(
            chat_id,
            version,
            assistant_id,
            "stale",
            "",
            trigger_message_id=user_id,
        )
    assert store.get_chat(chat_id)["messages"][-1]["content"] == "new answer"


def test_memory_store_close_is_idempotent_and_invalidates_store(store) -> None:
    store.set_setting("key", "value")

    store.close()
    store.close()

    with pytest.raises(sqlite3.ProgrammingError):
        store.get_setting("key")
    with pytest.raises(sqlite3.ProgrammingError):
        with store._connect() as connection:
            connection.execute("SELECT 1")

def test_nested_write_does_not_commit_outer_transaction(store):
    with pytest.raises(sqlite3.ProgrammingError, match="Nested"):
        with store._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("INSERT INTO settings(key, value_json) VALUES ('outer', '1')")
            store.set_setting("other", 2)
    assert store.get_setting("outer") is None
    store.set_setting("other", 3)
    assert store.get_setting("other") == 3
