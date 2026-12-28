"""A failed summary write must not publish the model's task-state changes."""
import sqlite3


from app.compaction import compact_chat
from app.store import Store


def test_summary_insert_failure_rolls_back_task_state(tmp_path):
    store = Store(tmp_path / "chat.db")
    chat_id = store.create_chat({})
    for index in range(28):
        store.append_message(chat_id, "assistant" if index % 2 else "user", str(index))
    store.upsert_chat_state(chat_id, {"next_action": "original"})
    before = store.get_chat_state(chat_id)
    with store._connect() as connection:
        connection.execute(
            """CREATE TRIGGER reject_summary BEFORE INSERT ON chat_summaries
               BEGIN SELECT RAISE(ABORT, 'summary blocked'); END"""
        )

    class Model:
        def complete(self, *args, **kwargs):
            return {"message": {"content": '{"summary":"new","task_state":{"next_action":"changed"}}'}}

    try:
        result = compact_chat(store, {"inference": Model()}, chat_id, 4096, force=True)
    except sqlite3.IntegrityError as error:
        assert "summary blocked" in str(error)
    else:
        assert not result["summary_updated"]
    assert store.get_active_summary(chat_id) is None
    assert store.get_chat_state(chat_id) == before
