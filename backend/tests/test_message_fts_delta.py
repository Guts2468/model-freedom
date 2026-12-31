from pathlib import Path

from app.store import Store


def _fts_rows(store: Store, chat_id: int) -> list[dict]:
    with store._connect() as connection:
        rows = connection.execute(
            """
            SELECT rowid, message_id, chat_id, content
            FROM messages_fts
            WHERE chat_id = ?
            ORDER BY message_id, rowid
            """,
            (chat_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def test_exact_fts_match_is_a_true_noop_with_stable_rowids():
    store = Store(Path(":memory:"))
    chat_id = store.create_chat({"title": "Exact"})
    store.append_message(chat_id, "user", "zebracorn exact content")
    store.append_message(chat_id, "assistant", "another exact answer")
    store.sync_message_fts(chat_id)

    before = _fts_rows(store, chat_id)
    statements: list[str] = []
    store._memory.set_trace_callback(statements.append)
    try:
        store.sync_message_fts(chat_id)
    finally:
        store._memory.set_trace_callback(None)

    assert [row["rowid"] for row in _fts_rows(store, chat_id)] == [
        row["rowid"] for row in before
    ]
    write_keywords = ("INSERT", "UPDATE", "DELETE")
    assert not [
        statement
        for statement in statements
        if any(keyword in statement.upper() for keyword in write_keywords)
    ]


def test_append_preserves_existing_fts_rowids_and_inserts_only_new_row(tmp_path: Path):
    store = Store(tmp_path / "append.db")
    chat_id = store.create_chat({"title": "Append"})
    store.append_message(chat_id, "user", "first zebracorn")
    store.append_message(chat_id, "assistant", "second zebracorn")
    store.sync_message_fts(chat_id)

    before = _fts_rows(store, chat_id)
    old_rowids = {row["message_id"]: row["rowid"] for row in before}

    store.append_message(chat_id, "user", "third zebracorn")
    store.sync_message_fts(chat_id)

    after = _fts_rows(store, chat_id)
    assert len(after) == 3
    assert {row["message_id"] for row in after} == {1, 2, 3}
    for row in after:
        if row["message_id"] in old_rowids:
            assert row["rowid"] == old_rowids[row["message_id"]]
    assert len({row["rowid"] for row in after}) == 3


def test_sync_repairs_duplicates_missing_stale_content_changes_and_extras_with_chat_isolation(
    tmp_path: Path,
):
    store = Store(tmp_path / "repair.db")
    chat_id = store.create_chat({"title": "Repair"})
    other_chat_id = store.create_chat({"title": "Other"})
    for index in range(1, 4):
        store.append_message(chat_id, "user", f"message {index} oldword")
    store.append_message(other_chat_id, "user", "isolated otherchatword")
    store.sync_message_fts(chat_id)
    store.sync_message_fts(other_chat_id)

    initial = _fts_rows(store, chat_id)
    original_rowids = {row["message_id"]: row["rowid"] for row in initial}
    other_before = _fts_rows(store, other_chat_id)

    with store._connect() as connection:
        # Duplicate an unchanged row; the original exact row should be preserved.
        connection.execute(
            """
            INSERT INTO messages_fts (message_id, chat_id, content)
            VALUES (1, ?, 'message 1 oldword')
            """,
            (chat_id,),
        )
        # Same count, stale content: change source content without adding/deleting rows.
        connection.execute(
            "UPDATE messages SET content = 'message 2 newword' WHERE id = 2 AND chat_id = ?",
            (chat_id,),
        )
        # Missing index row.
        connection.execute(
            "DELETE FROM messages_fts WHERE chat_id = ? AND message_id = 3", (chat_id,)
        )
        # Extra/orphan row and an extra row pointing at another chat's message.
        connection.execute(
            """
            INSERT INTO messages_fts (message_id, chat_id, content)
            VALUES (999, ?, 'stale orphan')
            """,
            (chat_id,),
        )
        connection.execute(
            """
            INSERT INTO messages_fts (message_id, chat_id, content)
            VALUES (4, ?, 'cross chat extra')
            """,
            (chat_id,),
        )
        # Corruption in another chat must remain untouched when syncing chat_id.
        connection.execute(
            """
            INSERT INTO messages_fts (message_id, chat_id, content)
            VALUES (4, ?, 'isolated otherchatword')
            """,
            (other_chat_id,),
        )

    other_corrupt = _fts_rows(store, other_chat_id)
    assert len(other_corrupt) == 2

    store.sync_message_fts(chat_id)

    repaired = _fts_rows(store, chat_id)
    assert [(row["message_id"], row["content"]) for row in repaired] == [
        (1, "message 1 oldword"),
        (2, "message 2 newword"),
        (3, "message 3 oldword"),
    ]
    assert repaired[0]["rowid"] == original_rowids[1]
    assert repaired[1]["rowid"] == original_rowids[2]
    assert repaired[2]["rowid"] != original_rowids[3]

    with store._connect() as connection:
        matched = connection.execute(
            """
            SELECT message_id FROM messages_fts
            WHERE chat_id = ? AND messages_fts MATCH 'newword'
            """,
            (chat_id,),
        ).fetchall()
    assert [row["message_id"] for row in matched] == [2]

    # Syncing one chat does not alter another chat's rows, even corrupt ones.
    assert _fts_rows(store, other_chat_id) == other_corrupt

    store.sync_message_fts(other_chat_id)
    other_after = _fts_rows(store, other_chat_id)
    assert [(row["message_id"], row["content"]) for row in other_after] == [
        (4, "isolated otherchatword")
    ]
    assert other_after[0]["rowid"] == other_before[0]["rowid"]
    assert _fts_rows(store, chat_id) == repaired
