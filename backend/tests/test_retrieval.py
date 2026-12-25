from pathlib import Path

from app.store import Store


def test_message_retrieval_and_short_query_fallback(tmp_path: Path):
    from app.retrieval import ensure_indexed, retrieve

    store = Store(tmp_path / "mf.db")
    chat_id = store.create_chat({"title": "Retrieval"})
    store.append_message(chat_id, "user", "an old zebracorn note")
    store.append_message(chat_id, "assistant", "a recent unrelated answer")

    ensure_indexed(store, chat_id)
    result = retrieve(
        store,
        chat_id,
        "find zebracorn",
        {"messages": 6, "chunks": 4, "tool_results": 4, "exclude_message_ids": []},
    )

    assert [item["content"] for item in result["messages"]] == ["an old zebracorn note"]
    assert result["chunks"] == []
    assert result["tool_results"] == []
    assert retrieve(store, chat_id, "hi", {})["messages"] == []

    store.append_message(chat_id, "user", "new message")
    ensure_indexed(store, chat_id)
    assert len(retrieve(store, chat_id, "zebracorn", {"exclude_message_ids": []})["messages"]) == 1


def test_message_retrieval_defaults_to_messages_older_than_recent_tail(tmp_path: Path):
    from app.retrieval import ensure_indexed, retrieve

    store = Store(tmp_path / "mf.db")
    chat_id = store.create_chat({"title": "Tail"})
    for index in range(10):
        store.append_message(chat_id, "user", f"sharedterm message {index}")
    ensure_indexed(store, chat_id)

    result = retrieve(store, chat_id, "sharedterm", {"messages": 6})

    assert [item["message_id"] for item in result["messages"]] == [1, 2]


def test_attachment_chunks_are_indexed_and_retrieved_by_relevance(tmp_path: Path):
    from app.retrieval import ensure_indexed, retrieve

    folder = tmp_path / "docs"
    folder.mkdir()
    relevant = folder / "a.txt"
    relevant.write_text("first line\nunique zebracorn excerpt\nlast line", encoding="utf-8")
    filler = folder / "b.txt"
    filler.write_text("filler content\n" * 500, encoding="utf-8")
    store = Store(tmp_path / "mf.db")
    chat_id = store.create_chat({"title": "Files"})
    store.add_attachment(chat_id, str(folder), "folder", folder.name)

    ensure_indexed(store, chat_id)
    result = retrieve(store, chat_id, "zebracorn", {"chunks": 4})

    assert len(result["chunks"]) == 1
    chunk = result["chunks"][0]
    assert chunk["path"] == str(relevant)
    assert "zebracorn" in chunk["content"]
    assert chunk["start_line"] >= 1
    assert chunk["end_line"] >= chunk["start_line"]
    assert all(str(filler) != item["path"] for item in result["chunks"])
    assert retrieve(store, chat_id, "unrelatedterm", {"chunks": 4})["chunks"] == []

    relevant.write_text("changed contents without the old token", encoding="utf-8")
    ensure_indexed(store, chat_id)
    assert retrieve(store, chat_id, "zebracorn", {"chunks": 4})["chunks"] == []


def test_delete_chat_removes_compiled_rows(tmp_path: Path):
    from app.retrieval import ensure_indexed

    store = Store(tmp_path / "mf.db")
    chat_id = store.create_chat({"title": "Delete"})
    store.append_message(chat_id, "user", "indexed message")
    store.upsert_chat_state(chat_id, {"goal": "indexed goal"})
    store.save_summary(chat_id, 1, 1, "summary", 1, "hash")
    run_id = store.create_run(chat_id, {})
    store.add_run_event(run_id, "tool_result", {"content_preview": "indexed tool"})
    ensure_indexed(store, chat_id)

    assert store.delete_chat(chat_id) is True

    with store._connect() as connection:
        for table in (
            "chat_state",
            "chat_summaries",
            "attachment_chunks",
            "attachment_chunks_fts",
            "messages_fts",
            "tool_results_fts",
        ):
            count = connection.execute(
                f"SELECT COUNT(*) FROM {table} WHERE chat_id = ?", (chat_id,)
            ).fetchone()[0]
            assert count == 0, table


def test_tool_results_are_indexed_idempotently(tmp_path: Path):
    from app.retrieval import ensure_indexed, retrieve

    store = Store(tmp_path / "mf.db")
    chat_id = store.create_chat({"title": "Tools"})
    run_id = store.create_run(chat_id, {})
    event_id = store.add_run_event(
        run_id,
        "tool_result",
        {"name": "search_files", "content_preview": "found quizzicalbadger in old output"},
    )

    ensure_indexed(store, chat_id)
    ensure_indexed(store, chat_id)
    result = retrieve(store, chat_id, "quizzicalbadger", {"tool_results": 4})

    assert len(result["tool_results"]) == 1
    assert result["tool_results"][0]["event_id"] == event_id
    assert "quizzicalbadger" in result["tool_results"][0]["content"]
