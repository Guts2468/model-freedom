from app.store import Store


def test_tool_index_preserves_matches_and_repairs_drift():
    store = Store(":memory:")
    chat = store.create_chat({"title": "Tools"})
    run = store.create_run(chat, {})
    first = store.add_run_event(run, "tool_result", {"content": "stable"})
    store.sync_tool_result_fts(chat)
    with store._connect() as db:
        before = db.total_changes
    store.sync_tool_result_fts(chat)
    assert db.total_changes == before

    def rows():
        with store._connect() as conn:
            return [tuple(row) for row in conn.execute(
                "SELECT rowid, event_id, content FROM tool_results_fts WHERE chat_id = ? ORDER BY event_id", (chat,)
            )]

    stable = rows()[0]
    second = store.add_run_event(run, "tool_result", {"content_preview": "preview"})
    store.sync_tool_result_fts(chat)
    assert rows()[0] == stable
    with store._connect() as conn:
        conn.execute("UPDATE tool_results_fts SET content = 'wrong' WHERE event_id = ?", (second,))
        conn.executemany("INSERT INTO tool_results_fts(event_id,chat_id,content) VALUES (?,?,?)",
                         [(first, chat, "stable"), (999, chat, "obsolete")])
    store.sync_tool_result_fts(chat)
    assert rows()[0] == stable
    assert [row[1:] for row in rows()] == [(first, "stable"), (second, "preview")]


def test_tool_index_honors_cutoff_inclusions_and_retirement(tmp_path):
    store = Store(tmp_path / "test.db")
    chat = store.create_chat({"title": "Tools"})
    store.append_message(chat, "user", "first")
    store.append_message(chat, "user", "second")
    ids = [msg["id"] for msg in store.get_chat(chat)["messages"]]
    runs = [store.create_run(chat, {}, trigger_message_id=i) for i in ids]
    events = [store.add_run_event(run, "tool_result", {"content": "result"}) for run in runs]

    def indexed(**kwargs):
        store.sync_tool_result_fts(chat, **kwargs)
        with store._connect() as db:
            return [row[0] for row in db.execute("SELECT event_id FROM tool_results_fts ORDER BY event_id")]

    assert indexed() == events
    assert indexed(max_trigger_message_id=ids[1]) == events[:1]
    assert indexed(max_trigger_message_id=ids[1], include_run_ids=[runs[1]]) == events
    with store._connect() as db:
        db.execute("UPDATE agent_runs SET retrievable = 0 WHERE id = ?", (runs[1],))
    assert indexed() == events[:1]
