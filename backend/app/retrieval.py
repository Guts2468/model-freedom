"""SQLite FTS5 indexing and bounded retrieval for compiled chat context."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from pathlib import Path
from typing import Any

from app.attachments import _folder_files, _read_attachment
from app.compaction import RECENT_TAIL_MESSAGES
from app.store import Store

_TERM = re.compile(r"\w+", re.UNICODE)
CHUNK_CHARS = 3_000
CHUNK_OVERLAP = 300


def _read_text_file(path: Path, root: Path | None = None) -> tuple[str, str] | None:
    loaded = _read_attachment(path, root)
    if loaded is None:
        return None
    data, file_stat = loaded
    if not data or b"\x00" in data[:4096]:
        return None
    digest = hashlib.sha256()
    digest.update(str(path).encode("utf-8"))
    digest.update(str(file_stat.st_size).encode("ascii"))
    digest.update(str(file_stat.st_mtime_ns).encode("ascii"))
    digest.update(data)
    return data.decode("utf-8", errors="replace"), digest.hexdigest()


def _chunks(text: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_CHARS, len(text))
        content = text[start:end]
        start_line = text.count("\n", 0, start) + 1
        result.append(
            {
                "chunk_index": len(result),
                "start_line": start_line,
                "end_line": start_line + content.count("\n"),
                "content": content,
            }
        )
        if end >= len(text):
            break
        start = end - CHUNK_OVERLAP
    return result


def _index_attachments(store: Store, chat_id: int) -> None:
    valid: dict[int, set[str]] = {}
    for attachment in store.list_attachments(chat_id):
        attachment_id = int(attachment["id"])
        valid[attachment_id] = set()
        path = Path(str(attachment["path"])).expanduser()
        kind = str(attachment.get("kind") or ("folder" if path.is_dir() else "file"))
        is_folder = kind == "folder" and path.is_dir()
        files = _folder_files(path) if is_folder else [path]
        existing = store.attachment_chunk_hashes(chat_id, attachment_id)
        for candidate in files:
            loaded = _read_text_file(candidate, path if is_folder else None)
            if loaded is None:
                continue
            text, source_hash = loaded
            candidate_path = str(candidate)
            valid[attachment_id].add(candidate_path)
            if existing.get(candidate_path) == source_hash:
                continue
            store.replace_attachment_chunks(
                chat_id,
                attachment_id,
                candidate_path,
                source_hash,
                _chunks(text),
            )
    store.prune_attachment_chunks(chat_id, valid)


def ensure_indexed(store: Store, chat_id: int, *, sync_fts: bool = True) -> None:
    if sync_fts:
        store.sync_message_fts(chat_id)
    _index_attachments(store, chat_id)
    if sync_fts:
        store.sync_tool_result_fts(chat_id)


def _match_query(query: str) -> str:
    terms = [term for term in _TERM.findall(query) if len(term) >= 3]
    return " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)


def _like_pattern(query: str) -> str:
    value = query[-40:].replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{value}%"


def _search_messages(
    store: Store,
    chat_id: int,
    query: str,
    limit: int,
    exclude_message_ids: list[int],
    max_message_id: int | None = None,
) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    match = _match_query(query)
    excluded = list(exclude_message_ids)
    placeholders = ",".join("?" for _ in excluded)
    exclusion = f" AND message_id NOT IN ({placeholders})" if excluded else ""
    prefix = " AND message_id < ?" if max_message_id is not None else ""
    prefix_params = [max_message_id] if max_message_id is not None else []
    try:
        with store._connect() as connection:
            if match:
                rows = connection.execute(
                    f"""
                    SELECT message_id, chat_id, content, bm25(messages_fts) AS rank
                    FROM messages_fts
                    WHERE messages_fts MATCH ? AND chat_id = ?{exclusion}{prefix}
                    ORDER BY rank ASC LIMIT ?
                    """,
                    [match, chat_id, *excluded, *prefix_params, limit],
                ).fetchall()
            else:
                raise sqlite3.OperationalError("no usable FTS terms")
    except sqlite3.OperationalError:
        with store._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT message_id, chat_id, content, 0.0 AS rank
                FROM messages_fts
                WHERE chat_id = ? AND content LIKE ? ESCAPE '\\'{exclusion}{prefix}
                ORDER BY message_id DESC LIMIT ?
                """,
                [chat_id, _like_pattern(query), *excluded, *prefix_params, limit],
            ).fetchall()
    return [
        {
            "message_id": int(row["message_id"]),
            "chat_id": int(row["chat_id"]),
            "content": row["content"],
            "rank": float(row["rank"]),
        }
        for row in rows
    ]


def _search_chunks(store: Store, chat_id: int, query: str, limit: int) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    match = _match_query(query)
    try:
        with store._connect() as connection:
            if match:
                rows = connection.execute(
                    """
                    SELECT fts.chunk_id, fts.chat_id, fts.content, chunks.path,
                           chunks.start_line, chunks.end_line,
                           bm25(attachment_chunks_fts) AS rank
                    FROM attachment_chunks_fts AS fts
                    JOIN attachment_chunks AS chunks ON chunks.id = fts.chunk_id
                    WHERE attachment_chunks_fts MATCH ? AND fts.chat_id = ?
                    ORDER BY rank ASC LIMIT ?
                    """,
                    (match, chat_id, limit),
                ).fetchall()
            else:
                raise sqlite3.OperationalError("no usable FTS terms")
    except sqlite3.OperationalError:
        with store._connect() as connection:
            rows = connection.execute(
                """
                SELECT fts.chunk_id, fts.chat_id, fts.content, chunks.path,
                       chunks.start_line, chunks.end_line, 0.0 AS rank
                FROM attachment_chunks_fts AS fts
                JOIN attachment_chunks AS chunks ON chunks.id = fts.chunk_id
                WHERE fts.chat_id = ? AND fts.content LIKE ? ESCAPE '\\'
                ORDER BY fts.chunk_id DESC LIMIT ?
                """,
                (chat_id, _like_pattern(query), limit),
            ).fetchall()
    return [
        {
            "chunk_id": int(row["chunk_id"]),
            "chat_id": int(row["chat_id"]),
            "path": row["path"],
            "start_line": int(row["start_line"]),
            "end_line": int(row["end_line"]),
            "content": row["content"],
            "rank": float(row["rank"]),
        }
        for row in rows
    ]


def _search_tool_results(
    store: Store, chat_id: int, query: str, limit: int, max_event_id: int | None = None
) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    match = _match_query(query)
    prefix = " AND event_id <= ?" if max_event_id is not None else ""
    prefix_params = (max_event_id,) if max_event_id is not None else ()
    try:
        with store._connect() as connection:
            if match:
                rows = connection.execute(
                    f"""
                    SELECT event_id, chat_id, content, bm25(tool_results_fts) AS rank
                    FROM tool_results_fts
                    WHERE tool_results_fts MATCH ? AND chat_id = ?{prefix}
                    ORDER BY rank ASC LIMIT ?
                    """,
                    (match, chat_id, *prefix_params, limit),
                ).fetchall()
            else:
                raise sqlite3.OperationalError("no usable FTS terms")
    except sqlite3.OperationalError:
        with store._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT event_id, chat_id, content, 0.0 AS rank
                FROM tool_results_fts
                WHERE chat_id = ? AND content LIKE ? ESCAPE '\\'{prefix}
                ORDER BY event_id DESC LIMIT ?
                """,
                (chat_id, _like_pattern(query), *prefix_params, limit),
            ).fetchall()
    return [
        {
            "event_id": int(row["event_id"]),
            "chat_id": int(row["chat_id"]),
            "content": row["content"],
            "rank": float(row["rank"]),
        }
        for row in rows
    ]


def retrieve(
    store: Store,
    chat_id: int,
    query: str,
    limits: dict[str, Any] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Bounded FTS retrieval; supports prefix bounds for non-destructive reruns."""
    limits = limits or {}
    if "exclude_message_ids" in limits:
        excluded = [int(value) for value in limits.get("exclude_message_ids", [])]
    else:
        chat = store.get_chat(chat_id) or {"messages": []}
        dialogue = [
            message for message in chat["messages"]
            if message.get("role") in {"user", "assistant"}
        ]
        excluded = [
            int(message["id"]) for message in dialogue[-RECENT_TAIL_MESSAGES:]
        ]
    return {
        "messages": _search_messages(
            store,
            chat_id,
            query,
            int(limits.get("messages", 6)),
            excluded,
            max_message_id=limits.get("max_message_id"),
        ),
        "chunks": _search_chunks(
            store, chat_id, query, int(limits.get("chunks", 4))
        ),
        "tool_results": _search_tool_results(
            store,
            chat_id,
            query,
            int(limits.get("tool_results", 4)),
            max_event_id=limits.get("max_event_id"),
        ),
    }
