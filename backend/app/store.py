import json
import sqlite3
import threading
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.model_integrity import current_signature


class TranscriptConflictError(RuntimeError):
    """The chat transcript changed since a rerun captured its version."""


class SummaryConflictError(TranscriptConflictError):
    """The transcript or active summary changed since compaction captured it."""


_UNSET = object()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


CHAT_STATE_FIELDS = (
    "goal",
    "constraints",
    "definition_of_done",
    "decisions",
    "completed",
    "open_questions",
    "next_action",
    "artifacts",
)
CHAT_STATE_LIST_FIELDS = {
    "constraints",
    "definition_of_done",
    "decisions",
    "completed",
    "open_questions",
    "artifacts",
}


def empty_chat_state() -> dict[str, Any]:
    return {
        field: ([] if field in CHAT_STATE_LIST_FIELDS else "")
        for field in CHAT_STATE_FIELDS
    }


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._memory: sqlite3.Connection | None = None
        self._memory_lock = threading.RLock() if self.path == Path(":memory:") else None
        if self._memory_lock is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        else:
            self._memory = sqlite3.connect(":memory:", check_same_thread=False)
        try:
            if self._memory is not None:
                self._configure(self._memory)
            self._initialize()
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _configure(connection: sqlite3.Connection) -> None:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Keep a memory database alive and serialize through commit or rollback."""
        if self._memory_lock is None:
            with closing(sqlite3.connect(self.path)) as connection, connection:
                self._configure(connection)
                yield connection
            return
        with self._memory_lock:
            if self._memory is None:
                raise sqlite3.ProgrammingError("Cannot operate on a closed database.")
            if self._memory.in_transaction:
                raise sqlite3.ProgrammingError("Nested store transactions are unsupported")
            with self._memory as connection:
                yield connection

    @contextmanager
    def _write_transaction(self) -> Iterator[sqlite3.Connection]:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            yield connection

    def close(self) -> None:
        if self._memory_lock is not None:
            with self._memory_lock:
                if self._memory is not None:
                    self._memory.close()
                    self._memory = None

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS models (
                    path TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    format TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    modified_at REAL NOT NULL,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS scan_roots (
                    path TEXT PRIMARY KEY,
                    position INTEGER NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS profiles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    config_json TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    reasoning TEXT NOT NULL DEFAULT '',
                    FOREIGN KEY(chat_id) REFERENCES chats(id)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS adapters (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    record_json TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS serving_profiles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    record_json TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS checksums (
                    path TEXT NOT NULL,
                    algorithm TEXT NOT NULL,
                    value TEXT NOT NULL,
                    file_signature TEXT,
                    PRIMARY KEY (path, algorithm)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    path TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_attachments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    path TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(chat_id) REFERENCES chats(id)
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER,
                    status TEXT NOT NULL,
                    budget_json TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    final_text TEXT,
                    error TEXT
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL,
                    seq INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_state (
                    chat_id INTEGER PRIMARY KEY,
                    goal TEXT NOT NULL DEFAULT '',
                    constraints_json TEXT NOT NULL DEFAULT '[]',
                    definition_of_done_json TEXT NOT NULL DEFAULT '[]',
                    decisions_json TEXT NOT NULL DEFAULT '[]',
                    completed_json TEXT NOT NULL DEFAULT '[]',
                    open_questions_json TEXT NOT NULL DEFAULT '[]',
                    next_action TEXT NOT NULL DEFAULT '',
                    artifacts_json TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    first_message_id INTEGER NOT NULL,
                    last_message_id INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    tokens INTEGER NOT NULL,
                    source_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                    message_id UNINDEXED,
                    chat_id UNINDEXED,
                    content,
                    tokenize='trigram'
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS attachment_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    attachment_id INTEGER NOT NULL,
                    path TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    source_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS attachment_chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    chat_id UNINDEXED,
                    content,
                    tokenize='trigram'
                )
                """
            )
            connection.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS tool_results_fts USING fts5(
                    event_id UNINDEXED,
                    chat_id UNINDEXED,
                    content,
                    tokenize='trigram'
                )
                """
            )
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(chats)")}
            if "project_id" not in columns:
                connection.execute("ALTER TABLE chats ADD COLUMN project_id INTEGER")
            if "skills_json" not in columns:
                connection.execute("ALTER TABLE chats ADD COLUMN skills_json TEXT NOT NULL DEFAULT '[]'")
            if "transcript_version" not in columns:
                connection.execute("ALTER TABLE chats ADD COLUMN transcript_version INTEGER NOT NULL DEFAULT 1")
            project_columns = {row["name"] for row in connection.execute("PRAGMA table_info(projects)")}
            if "path" not in project_columns:
                connection.execute("ALTER TABLE projects ADD COLUMN path TEXT NOT NULL DEFAULT ''")
            message_columns = {row["name"] for row in connection.execute("PRAGMA table_info(messages)")}
            if "reasoning" not in message_columns:
                connection.execute("ALTER TABLE messages ADD COLUMN reasoning TEXT NOT NULL DEFAULT ''")
            run_columns = {row["name"] for row in connection.execute("PRAGMA table_info(agent_runs)")}
            if "retrievable" not in run_columns:
                connection.execute("ALTER TABLE agent_runs ADD COLUMN retrievable INTEGER NOT NULL DEFAULT 1")
            if "trigger_message_id" not in run_columns:
                connection.execute("ALTER TABLE agent_runs ADD COLUMN trigger_message_id INTEGER")
            if "assistant_message_id" not in run_columns:
                connection.execute("ALTER TABLE agent_runs ADD COLUMN assistant_message_id INTEGER")
            checksum_columns = {row["name"] for row in connection.execute("PRAGMA table_info(checksums)")}
            if "file_signature" not in checksum_columns:
                connection.execute("ALTER TABLE checksums ADD COLUMN file_signature TEXT")

    def upsert_model(self, record: dict[str, Any]) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO models (path, name, format, size_bytes, modified_at, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    name = excluded.name,
                    format = excluded.format,
                    size_bytes = excluded.size_bytes,
                    modified_at = excluded.modified_at,
                    metadata_json = excluded.metadata_json
                """,
                (
                    record["path"],
                    record["name"],
                    record["format"],
                    record["size_bytes"],
                    record["modified_at"],
                    json.dumps(record.get("metadata", {})),
                ),
            )
            # Rediscovery accepts the new inventory version, never the old digest.
            resolved = str(Path(record["path"]).resolve())
            cached = connection.execute(
                "SELECT file_signature FROM checksums WHERE path=? AND algorithm='sha256'",
                (resolved,),
            ).fetchone()
            if cached and cached[0]:
                try:
                    signature = current_signature(Path(resolved))
                except (OSError, ValueError):
                    return
                if signature != cached[0]:
                    connection.execute(
                        "DELETE FROM checksums WHERE path=? AND algorithm='sha256'", (resolved,)
                    )

    def list_models(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT path, name, format, size_bytes, modified_at, metadata_json FROM models"
            ).fetchall()
        return [
            {
                "path": row["path"],
                "name": row["name"],
                "format": row["format"],
                "size_bytes": row["size_bytes"],
                "modified_at": row["modified_at"],
                "metadata": json.loads(row["metadata_json"]),
            }
            for row in rows
        ]

    def set_setting(self, key: str, value: Any) -> None:
        self.update_settings({key: value})

    def delete_setting(self, key: str) -> None:
        self.update_settings({}, deletes=(key,))

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT value_json FROM settings WHERE key = ?", (key,)
            ).fetchone()
        return json.loads(row["value_json"]) if row else default

    @staticmethod
    def _read_settings(
        connection: sqlite3.Connection, keys: Iterable[str]
    ) -> dict[str, Any]:
        key_list = list(dict.fromkeys(keys))
        if not key_list:
            return {}
        placeholders = ",".join("?" for _ in key_list)
        rows = connection.execute(
            f"SELECT key, value_json FROM settings WHERE key IN ({placeholders})",
            key_list,
        ).fetchall()
        return {row["key"]: json.loads(row["value_json"]) for row in rows}

    def get_settings(self, keys: Iterable[str]) -> dict[str, Any]:
        with self._connect() as connection:
            return self._read_settings(connection, keys)

    def update_settings(
        self,
        updates: dict[str, Any],
        *,
        deletes: Iterable[str] = (),
        snapshot_keys: Iterable[str] = (),
    ) -> dict[str, Any]:
        with self._write_transaction() as connection:
            for key, value in updates.items():
                connection.execute(
                    """
                    INSERT INTO settings (key, value_json) VALUES (?, ?)
                    ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json
                    """,
                    (key, json.dumps(value)),
                )
            for key in deletes:
                connection.execute("DELETE FROM settings WHERE key = ?", (key,))
            return self._read_settings(connection, snapshot_keys)

    def add_scan_root(self, path: str) -> None:
        with self._connect() as connection:
            next_position = connection.execute(
                "SELECT COALESCE(MAX(position), 0) + 1 FROM scan_roots"
            ).fetchone()[0]
            connection.execute(
                "INSERT OR IGNORE INTO scan_roots (path, position) VALUES (?, ?)",
                (path, next_position),
            )

    def list_scan_roots(self) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute("SELECT path FROM scan_roots ORDER BY position").fetchall()
        return [row["path"] for row in rows]

    @staticmethod
    def _normalize_legacy_profile_config(config: dict[str, Any]) -> dict[str, Any]:
        normalized = dict(config)
        legacy_temperature = normalized.pop("temperature", None)
        if legacy_temperature is not None:
            params = dict(normalized.get("parameters") or {})
            params.setdefault("temperature", legacy_temperature)
            normalized["parameters"] = params
        for key in ("icon", "description"):
            if normalized.get(key) is None:
                normalized[key] = ""
        return normalized

    @staticmethod
    def _merge_profile_config(existing: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
        base = Store._normalize_legacy_profile_config(existing)
        patch_fields = dict(patch)
        merged = {**base, **patch_fields}
        if "parameters" in patch_fields:
            merged["parameters"] = {
                **(base.get("parameters") or {}),
                **patch_fields["parameters"],
            }
        merged.pop("id", None)
        return Store._normalize_legacy_profile_config(merged)

    def save_profile(self, config: dict[str, Any]) -> int:
        normalized = self._normalize_legacy_profile_config(config)
        with self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO profiles (name, config_json) VALUES (?, ?)",
                (normalized["name"], json.dumps(normalized)),
            )
            return int(cursor.lastrowid)

    def get_profile(self, profile_id: int) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, config_json FROM profiles WHERE id = ?", (profile_id,)
            ).fetchone()
        if row is None:
            return None
        profile = self._normalize_legacy_profile_config(json.loads(row["config_json"]))
        profile["id"] = row["id"]
        return profile

    def list_profiles(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, config_json FROM profiles ORDER BY id"
            ).fetchall()
        profiles = []
        for row in rows:
            profile = self._normalize_legacy_profile_config(json.loads(row["config_json"]))
            profile["id"] = row["id"]
            profiles.append(profile)
        return profiles

    def update_profile(self, profile_id: int, config: dict[str, Any]) -> dict[str, Any] | None:
        with self._write_transaction() as connection:
            row = connection.execute(
                "SELECT id, config_json FROM profiles WHERE id = ?", (profile_id,)
            ).fetchone()
            if row is None:
                connection.rollback()
                return None
            existing = json.loads(row["config_json"])
            existing["id"] = row["id"]
            merged = self._merge_profile_config(existing, config)
            connection.execute(
                "UPDATE profiles SET name = ?, config_json = ? WHERE id = ?",
                (merged.get("name", existing.get("name", "")), json.dumps(merged), profile_id),
            )
            merged["id"] = profile_id
            return merged

    def delete_profile(self, profile_id: int) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM profiles WHERE id = ?", (profile_id,))

    def create_chat(self, metadata: dict[str, Any]) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO chats (title, project_id, skills_json) VALUES (?, ?, ?)",
                (
                    metadata.get("title", "New chat"),
                    metadata.get("project_id"),
                    json.dumps(metadata.get("skills") or []),
                ),
            )
            return int(cursor.lastrowid)

    @staticmethod
    def _bump_transcript_version(connection: sqlite3.Connection, chat_id: int) -> None:
        connection.execute(
            "UPDATE chats SET transcript_version = transcript_version + 1 WHERE id = ?",
            (chat_id,),
        )

    @staticmethod
    def _reconcile_fts(
        connection: sqlite3.Connection, chat_id: int, table: str, expected: dict[int, str]
    ) -> None:
        """Consume a chat snapshot, keeping one exact match per source ID."""
        column = {"messages_fts": "message_id", "tool_results_fts": "event_id"}[table]
        stale: dict[int, int] = {}
        deletes = []
        for rowid, source_id, content in connection.execute(
            f"SELECT rowid, {column}, content FROM {table} WHERE chat_id = ? ORDER BY rowid",
            (chat_id,),
        ):
            if source_id not in expected:
                deletes.append((rowid,))
            elif expected[source_id] == content:
                del expected[source_id]
                if source_id in stale:
                    deletes.append((stale.pop(source_id),))
            elif source_id in stale:
                deletes.append((rowid,))
            else:
                stale[source_id] = rowid

        if deletes:
            connection.executemany(f"DELETE FROM {table} WHERE rowid = ?", deletes)
        if stale:
            connection.executemany(
                f"UPDATE {table} SET content = ? WHERE rowid = ?",
                [(expected.pop(key), rowid) for key, rowid in stale.items()],
            )
        if expected:
            connection.executemany(
                f"INSERT INTO {table} ({column}, chat_id, content) VALUES (?, ?, ?)",
                ((key, chat_id, text) for key, text in expected.items()),
            )

    @staticmethod
    def _sync_message_fts(connection: sqlite3.Connection, chat_id: int) -> None:
        rows = connection.execute(
            "SELECT id, content FROM messages WHERE chat_id = ? ORDER BY id", (chat_id,)
        )
        Store._reconcile_fts(connection, chat_id, "messages_fts", {row[0]: row[1] for row in rows})

    @staticmethod
    def _sync_tool_result_fts(
        connection: sqlite3.Connection,
        chat_id: int,
        *,
        max_trigger_message_id: int | None = None,
        include_run_ids: Iterable[int] = (),
    ) -> None:
        included = [int(run_id) for run_id in include_run_ids]
        placeholders = ",".join("?" for _ in included)
        run_filter = f" OR runs.id IN ({placeholders})" if included else ""
        cutoff_filter = (
            " AND (runs.trigger_message_id IS NOT NULL AND runs.trigger_message_id < ?"
            + run_filter
            + ")"
            if max_trigger_message_id is not None
            else ""
        )
        params: list[Any] = [chat_id]
        if max_trigger_message_id is not None:
            params.append(max_trigger_message_id)
            params.extend(included)
        rows = connection.execute(
            f"""
            SELECT events.id, events.payload_json
            FROM agent_events AS events
            JOIN agent_runs AS runs ON runs.id = events.run_id
            WHERE runs.chat_id = ? AND runs.retrievable = 1 AND events.kind = 'tool_result'{cutoff_filter}
            ORDER BY events.id
            """,
            params,
        )
        expected = {}
        for row in rows:
            payload = json.loads(row["payload_json"] or "{}")
            content = (
                payload.get("content")
                or payload.get("content_preview")
                or json.dumps(payload, sort_keys=True)
            )
            expected[row["id"]] = str(content)
        Store._reconcile_fts(connection, chat_id, "tool_results_fts", expected)

    def append_message(self, chat_id: int, role: str, content: str, reasoning: str = "") -> None:
        with self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO messages (chat_id, role, content, reasoning) VALUES (?, ?, ?, ?)",
                (chat_id, role, content, reasoning),
            )
            message_id = int(cursor.lastrowid)
            if role == "assistant":
                last_user = connection.execute(
                    "SELECT MAX(id) FROM messages WHERE chat_id = ? AND role = 'user' AND id < ?",
                    (chat_id, message_id),
                ).fetchone()[0]
                if last_user is not None:
                    connection.execute(
                        """
                        UPDATE agent_runs SET assistant_message_id = ?
                        WHERE id = (
                            SELECT id FROM agent_runs
                            WHERE chat_id = ? AND trigger_message_id = ? AND assistant_message_id IS NULL AND retrievable = 1
                            ORDER BY id DESC LIMIT 1
                        )
                        """,
                        (message_id, chat_id, last_user),
                    )
            self._bump_transcript_version(connection, chat_id)

    @staticmethod
    def _retire_suffix_runs(
        connection: sqlite3.Connection,
        chat_id: int,
        *,
        deleted_from_message_id: int,
        exclusive_trigger_cutoff: int,
    ) -> None:
        # Keep audit history, but never re-index discarded or untraceable tool output.
        # When multiple assistants share one user trigger, retire only runs linked
        # to deleted assistants—not every run on that trigger.
        connection.execute(
            """
            UPDATE agent_runs SET retrievable = 0
            WHERE chat_id = ? AND retrievable = 1 AND (
                (assistant_message_id IS NULL AND (trigger_message_id IS NULL OR trigger_message_id >= ?))
                OR assistant_message_id >= ?
            )
            """,
            (chat_id, exclusive_trigger_cutoff, deleted_from_message_id),
        )

    @staticmethod
    def _suffix_run_cutoff(
        connection: sqlite3.Connection, chat_id: int, from_message_id: int
    ) -> int:
        """Exclusive trigger cutoff that keeps only fully retained completed turns."""
        rows = connection.execute(
            "SELECT id, role FROM messages WHERE chat_id = ? AND id < ? ORDER BY id",
            (chat_id, from_message_id),
        ).fetchall()
        pending_user: int | None = None
        last_complete_user: int | None = None
        for row in rows:
            role = row["role"]
            if role == "user":
                pending_user = int(row["id"])
            elif role == "assistant" and pending_user is not None:
                last_complete_user = pending_user
                pending_user = None
        if pending_user is not None:
            return pending_user
        if last_complete_user is None:
            return 0
        return last_complete_user + 1

    def delete_messages_from(self, chat_id: int, message_id: int) -> bool:
        """Delete a message and everything after it (explicit truncation only)."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id FROM messages WHERE id = ? AND chat_id = ?", (message_id, chat_id)
            ).fetchone()
            if row is None:
                return False
            cutoff = self._suffix_run_cutoff(connection, chat_id, message_id)
            connection.execute(
                "DELETE FROM messages WHERE chat_id = ? AND id >= ?", (chat_id, message_id)
            )
            connection.execute(
                "DELETE FROM chat_summaries WHERE chat_id = ? AND last_message_id >= ?",
                (chat_id, message_id),
            )
            connection.execute(
                "DELETE FROM messages_fts WHERE chat_id = ? AND message_id >= ?",
                (chat_id, message_id),
            )
            self._retire_suffix_runs(
                connection,
                chat_id,
                deleted_from_message_id=message_id,
                exclusive_trigger_cutoff=cutoff,
            )
            self._sync_tool_result_fts(connection, chat_id)
            self._bump_transcript_version(connection, chat_id)
        return True

    def get_chat_version(self, chat_id: int) -> int | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT transcript_version FROM chats WHERE id = ?", (chat_id,)
            ).fetchone()
        return int(row["transcript_version"]) if row else None

    def commit_rerun(
        self,
        chat_id: int,
        expected_version: int,
        from_message_id: int,
        new_content: str,
        new_reasoning: str,
        *,
        trigger_message_id: int,
        run_id: int | None = None,
    ) -> tuple[int, int]:
        """Replace the discarded suffix in one version-checked transaction.

        Returns (assistant_message_id, transcript_version). Raises
        TranscriptConflictError when the transcript changed while generation ran.
        """
        with self._write_transaction() as connection:
            version_row = connection.execute(
                "SELECT transcript_version FROM chats WHERE id = ?", (chat_id,)
            ).fetchone()
            if version_row is None:
                raise TranscriptConflictError(f"Chat {chat_id} not found")
            current_version = int(version_row["transcript_version"])
            target = connection.execute(
                "SELECT id, role FROM messages WHERE chat_id = ? AND id = ?",
                (chat_id, from_message_id),
            ).fetchone()
            if (
                current_version != expected_version
                or target is None
                or target["role"] != "assistant"
            ):
                raise TranscriptConflictError(
                    "Transcript changed while rerunning; reload the chat before retrying"
                )
            cutoff = self._suffix_run_cutoff(connection, chat_id, from_message_id)
            connection.execute(
                "DELETE FROM messages WHERE chat_id = ? AND id >= ?",
                (chat_id, from_message_id),
            )
            connection.execute(
                "DELETE FROM messages_fts WHERE chat_id = ? AND message_id >= ?",
                (chat_id, from_message_id),
            )
            connection.execute(
                "DELETE FROM chat_summaries WHERE chat_id = ? AND last_message_id >= ?",
                (chat_id, from_message_id),
            )
            cursor = connection.execute(
                "INSERT INTO messages (chat_id, role, content, reasoning) VALUES (?, 'assistant', ?, ?)",
                (chat_id, new_content, new_reasoning),
            )
            assistant_message_id = int(cursor.lastrowid)
            connection.execute(
                "INSERT INTO messages_fts (message_id, chat_id, content) VALUES (?, ?, ?)",
                (assistant_message_id, chat_id, new_content),
            )
            self._retire_suffix_runs(
                connection,
                chat_id,
                deleted_from_message_id=from_message_id,
                exclusive_trigger_cutoff=cutoff,
            )
            if run_id is not None:
                connection.execute(
                    "UPDATE agent_runs SET assistant_message_id = ?, retrievable = 1 WHERE id = ? AND chat_id = ?",
                    (assistant_message_id, run_id, chat_id),
                )
            self._sync_tool_result_fts(connection, chat_id)
            self._bump_transcript_version(connection, chat_id)
            return assistant_message_id, current_version + 1

    def get_run_for_assistant_message(self, chat_id: int, assistant_message_id: int) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM agent_runs WHERE chat_id = ? AND assistant_message_id = ? ORDER BY id DESC LIMIT 1",
                (chat_id, assistant_message_id),
            ).fetchone()
        return self.get_run(int(row["id"])) if row else None

    def get_tool_result_cutoff_event_id(self, chat_id: int, max_trigger_message_id: int) -> int:
        """Largest tool_result event id belonging to the kept prefix of a rerun."""
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT MAX(events.id) FROM agent_events AS events
                JOIN agent_runs AS runs ON runs.id = events.run_id
                WHERE runs.chat_id = ? AND events.kind = 'tool_result'
                  AND runs.retrievable = 1 AND runs.trigger_message_id IS NOT NULL
                  AND runs.trigger_message_id < ?
                """,
                (chat_id, max_trigger_message_id),
            ).fetchone()
        return int(row[0] or 0)

    def get_chat(self, chat_id: int) -> dict[str, Any] | None:
        with self._connect() as connection:
            chat = connection.execute(
                "SELECT id, title, project_id, skills_json, transcript_version FROM chats WHERE id = ?",
                (chat_id,),
            ).fetchone()
            if chat is None:
                return None
            rows = connection.execute(
                "SELECT id, role, content, reasoning FROM messages WHERE chat_id = ? ORDER BY id",
                (chat_id,),
            ).fetchall()
            attachments = connection.execute(
                "SELECT id, path, kind, name, created_at FROM chat_attachments WHERE chat_id = ? ORDER BY id",
                (chat_id,),
            ).fetchall()
        return {
            "id": chat["id"],
            "title": chat["title"],
            "project_id": chat["project_id"],
            "skills": json.loads(chat["skills_json"] or "[]"),
            "transcript_version": int(chat["transcript_version"]),
            "attachments": [
                {
                    "id": row["id"],
                    "path": row["path"],
                    "kind": row["kind"],
                    "name": row["name"],
                    "created_at": row["created_at"],
                }
                for row in attachments
            ],
            "messages": [
                {
                    "id": row["id"],
                    "role": row["role"],
                    "content": row["content"],
                    "reasoning": row["reasoning"] or "",
                }
                for row in rows
            ],
        }

    @staticmethod
    def _chat_state_from_row(row: sqlite3.Row | None) -> dict[str, Any]:
        if row is None:
            return empty_chat_state()
        state = empty_chat_state()
        for field in CHAT_STATE_FIELDS:
            column = f"{field}_json" if field in CHAT_STATE_LIST_FIELDS else field
            value = row[column]
            state[field] = json.loads(value or "[]") if field in CHAT_STATE_LIST_FIELDS else (value or "")
        return state

    def get_chat_state(self, chat_id: int) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM chat_state WHERE chat_id = ?", (chat_id,)
            ).fetchone()
        return self._chat_state_from_row(row)

    @staticmethod
    def _upsert_chat_state(
        connection: sqlite3.Connection, chat_id: int, fields: dict[str, Any]
    ) -> None:
        unknown = set(fields) - set(CHAT_STATE_FIELDS)
        if unknown:
            raise ValueError(f"Unknown chat state fields: {', '.join(sorted(unknown))}")
        connection.execute(
            "INSERT OR IGNORE INTO chat_state (chat_id, updated_at) VALUES (?, ?)",
            (chat_id, utc_now()),
        )
        if fields:
            assignments = ["updated_at = ?"]
            values: list[Any] = [utc_now()]
            for field, value in fields.items():
                column = f"{field}_json" if field in CHAT_STATE_LIST_FIELDS else field
                assignments.append(f"{column} = ?")
                values.append(
                    json.dumps(value) if field in CHAT_STATE_LIST_FIELDS else str(value)
                )
            values.append(chat_id)
            connection.execute(
                f"UPDATE chat_state SET {', '.join(assignments)} WHERE chat_id = ?",
                values,
            )

    def upsert_chat_state(self, chat_id: int, fields: dict[str, Any]) -> dict[str, Any]:
        with self._connect() as connection:
            self._upsert_chat_state(connection, chat_id, fields)
        return self.get_chat_state(chat_id)

    def chat_state_exists(self, chat_id: int) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM chat_state WHERE chat_id = ?", (chat_id,)
            ).fetchone()
        return row is not None

    def get_compaction_snapshot(self, chat_id: int) -> dict[str, Any] | None:
        """Read transcript version, dialogue, and active summary as one snapshot."""
        with self._connect() as connection:
            connection.execute("BEGIN")
            chat = connection.execute(
                "SELECT id, transcript_version FROM chats WHERE id = ?", (chat_id,)
            ).fetchone()
            if chat is None:
                connection.commit()
                return None
            rows = connection.execute(
                "SELECT id, role, content FROM messages WHERE chat_id = ? ORDER BY id",
                (chat_id,),
            ).fetchall()
            summary = connection.execute(
                "SELECT * FROM chat_summaries WHERE chat_id = ? ORDER BY id DESC LIMIT 1",
                (chat_id,),
            ).fetchone()
            state_row = connection.execute(
                "SELECT * FROM chat_state WHERE chat_id = ?", (chat_id,)
            ).fetchone()
            connection.commit()
        return {
            "transcript_version": int(chat["transcript_version"]),
            "messages": [
                {"id": row["id"], "role": row["role"], "content": row["content"]}
                for row in rows
            ],
            "summary": dict(summary) if summary else None,
            "state": self._chat_state_from_row(state_row),
            "state_exists": state_row is not None,
        }

    def get_active_summary(self, chat_id: int) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM chat_summaries WHERE chat_id = ? ORDER BY id DESC LIMIT 1",
                (chat_id,),
            ).fetchone()
        return dict(row) if row else None

    def save_summary(
        self,
        chat_id: int,
        first_message_id: int,
        last_message_id: int,
        content: str,
        tokens: int,
        source_hash: str,
        *,
        expected_version: int | object = _UNSET,
        expected_summary_id: int | None | object = _UNSET,
        expected_state: dict[str, Any] | object = _UNSET,
        expected_state_exists: bool | object = _UNSET,
        state_fields: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._write_transaction() as connection:
            if expected_version is not _UNSET:
                version_row = connection.execute(
                    "SELECT transcript_version FROM chats WHERE id = ?", (chat_id,)
                ).fetchone()
                if version_row is None:
                    raise SummaryConflictError(f"Chat {chat_id} no longer exists")
                if int(version_row["transcript_version"]) != int(expected_version):
                    raise SummaryConflictError(
                        "Transcript changed while compaction was running"
                    )
            if expected_summary_id is not _UNSET:
                active = connection.execute(
                    "SELECT id FROM chat_summaries WHERE chat_id = ? ORDER BY id DESC LIMIT 1",
                    (chat_id,),
                ).fetchone()
                active_id = int(active["id"]) if active else None
                if active_id != expected_summary_id:
                    raise SummaryConflictError(
                        "Active summary changed while compaction was running"
                    )
            if expected_state_exists is not _UNSET or expected_state is not _UNSET:
                state_row = connection.execute(
                    "SELECT * FROM chat_state WHERE chat_id = ?", (chat_id,)
                ).fetchone()
                if (
                    expected_state_exists is not _UNSET
                    and (state_row is not None) != bool(expected_state_exists)
                ):
                    raise SummaryConflictError(
                        "Chat state changed while compaction was running"
                    )
                if (
                    expected_state is not _UNSET
                    and self._chat_state_from_row(state_row) != expected_state
                ):
                    raise SummaryConflictError(
                        "Chat state changed while compaction was running"
                    )
            connection.execute("DELETE FROM chat_summaries WHERE chat_id = ?", (chat_id,))
            cursor = connection.execute(
                """
                INSERT INTO chat_summaries (
                    chat_id, first_message_id, last_message_id, content,
                    tokens, source_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chat_id,
                    first_message_id,
                    last_message_id,
                    content,
                    tokens,
                    source_hash,
                    utc_now(),
                ),
            )
            summary_id = int(cursor.lastrowid)
            if state_fields is not None:
                self._upsert_chat_state(connection, chat_id, state_fields)
            row = connection.execute(
                "SELECT * FROM chat_summaries WHERE id = ?", (summary_id,)
            ).fetchone()
            if row is None:
                raise RuntimeError("Summary could not be read")
            return dict(row)

    def list_summary_ranges(self, chat_id: int) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, chat_id, first_message_id, last_message_id,
                       source_hash, created_at
                FROM chat_summaries WHERE chat_id = ? ORDER BY id
                """,
                (chat_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_chats(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, title, project_id, skills_json, transcript_version FROM chats ORDER BY id"
            ).fetchall()
        return [
            {
                "id": row["id"],
                "title": row["title"],
                "project_id": row["project_id"],
                "skills": json.loads(row["skills_json"] or "[]"),
                "transcript_version": int(row["transcript_version"]),
            }
            for row in rows
        ]

    def update_chat(self, chat_id: int, fields: dict[str, Any]) -> dict[str, Any] | None:
        if self.get_chat(chat_id) is None:
            return None
        updates: list[str] = []
        values: list[Any] = []
        if "title" in fields and fields["title"] is not None:
            updates.append("title = ?")
            values.append(str(fields["title"]))
        if "project_id" in fields:
            updates.append("project_id = ?")
            values.append(fields["project_id"])
        if "skills" in fields and fields["skills"] is not None:
            updates.append("skills_json = ?")
            values.append(json.dumps(list(fields["skills"])))
        if updates:
            values.append(chat_id)
            with self._connect() as connection:
                connection.execute(
                    f"UPDATE chats SET {', '.join(updates)} WHERE id = ?", values
                )
        return self.get_chat(chat_id)

    def export_chat(self, chat_id: int) -> dict[str, Any]:
        chat = self.get_chat(chat_id)
        if chat is None:
            raise KeyError(f"Chat {chat_id} not found")
        return {"title": chat["title"], "messages": chat["messages"]}

    def import_chat(self, exported: dict[str, Any]) -> int:
        chat_id = self.create_chat({"title": exported.get("title", "Imported chat")})
        for message in exported.get("messages", []):
            self.append_message(chat_id, message["role"], message["content"], message.get("reasoning") or "")
        return chat_id

    def delete_chat(self, chat_id: int) -> bool:
        chat = self.get_chat(chat_id)
        if chat is None:
            return False
        with self._connect() as connection:
            for table in (
                "chat_state",
                "chat_summaries",
                "attachment_chunks",
                "attachment_chunks_fts",
                "messages_fts",
                "tool_results_fts",
            ):
                connection.execute(f"DELETE FROM {table} WHERE chat_id = ?", (chat_id,))
            connection.execute("DELETE FROM chat_attachments WHERE chat_id = ?", (chat_id,))
            connection.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
            connection.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
        return True

    def sync_message_fts(self, chat_id: int) -> None:
        with self._write_transaction() as connection:
            self._sync_message_fts(connection, chat_id)

    def attachment_chunk_hashes(self, chat_id: int, attachment_id: int) -> dict[str, str]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT path, source_hash FROM attachment_chunks
                WHERE chat_id = ? AND attachment_id = ?
                """,
                (chat_id, attachment_id),
            ).fetchall()
        return {row["path"]: row["source_hash"] for row in rows}

    def replace_attachment_chunks(
        self,
        chat_id: int,
        attachment_id: int,
        path: str,
        source_hash: str,
        chunks: list[dict[str, Any]],
    ) -> None:
        with self._connect() as connection:
            old_ids = connection.execute(
                """
                SELECT id FROM attachment_chunks
                WHERE chat_id = ? AND attachment_id = ? AND path = ?
                """,
                (chat_id, attachment_id, path),
            ).fetchall()
            connection.executemany(
                "DELETE FROM attachment_chunks_fts WHERE chunk_id = ?",
                [(row["id"],) for row in old_ids],
            )
            connection.execute(
                """
                DELETE FROM attachment_chunks
                WHERE chat_id = ? AND attachment_id = ? AND path = ?
                """,
                (chat_id, attachment_id, path),
            )
            for chunk in chunks:
                cursor = connection.execute(
                    """
                    INSERT INTO attachment_chunks (
                        chat_id, attachment_id, path, chunk_index, start_line,
                        end_line, content, source_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chat_id,
                        attachment_id,
                        path,
                        chunk["chunk_index"],
                        chunk["start_line"],
                        chunk["end_line"],
                        chunk["content"],
                        source_hash,
                        utc_now(),
                    ),
                )
                connection.execute(
                    "INSERT INTO attachment_chunks_fts (chunk_id, chat_id, content) VALUES (?, ?, ?)",
                    (int(cursor.lastrowid), chat_id, chunk["content"]),
                )

    def prune_attachment_chunks(self, chat_id: int, valid: dict[int, set[str]]) -> None:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, attachment_id, path FROM attachment_chunks WHERE chat_id = ?",
                (chat_id,),
            ).fetchall()
            stale = [
                row["id"]
                for row in rows
                if row["path"] not in valid.get(int(row["attachment_id"]), set())
            ]
            connection.executemany(
                "DELETE FROM attachment_chunks_fts WHERE chunk_id = ?",
                [(chunk_id,) for chunk_id in stale],
            )
            connection.executemany(
                "DELETE FROM attachment_chunks WHERE id = ?",
                [(chunk_id,) for chunk_id in stale],
            )

    def list_attachment_chunks(self, chat_id: int) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, chat_id, attachment_id, path, chunk_index, start_line,
                       end_line, content, source_hash, created_at
                FROM attachment_chunks WHERE chat_id = ?
                ORDER BY attachment_id, path, chunk_index
                """,
                (chat_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def sync_tool_result_fts(
        self,
        chat_id: int,
        *,
        max_trigger_message_id: int | None = None,
        include_run_ids: Iterable[int] = (),
    ) -> None:
        with self._write_transaction() as connection:
            self._sync_tool_result_fts(
                connection,
                chat_id,
                max_trigger_message_id=max_trigger_message_id,
                include_run_ids=include_run_ids,
            )

    # ------------------------------------------------------------- agent runs

    @staticmethod
    def _run_record(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "chat_id": row["chat_id"],
            "status": row["status"],
            "budget": json.loads(row["budget_json"] or "{}"),
            "started_at": row["started_at"],
            "ended_at": row["ended_at"],
            "final_text": row["final_text"],
            "error": row["error"],
            "trigger_message_id": row["trigger_message_id"] if "trigger_message_id" in row.keys() else None,
            "assistant_message_id": row["assistant_message_id"] if "assistant_message_id" in row.keys() else None,
        }

    def create_run(
        self,
        chat_id: int | None,
        budget: dict[str, Any],
        *,
        trigger_message_id: int | None = None,
        retrievable: bool = True,
    ) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO agent_runs (chat_id, status, budget_json, started_at, trigger_message_id, retrievable)
                VALUES (?, 'running', ?, ?, ?, ?)
                """,
                (chat_id, json.dumps(budget), utc_now(), trigger_message_id, int(retrievable)),
            )
            return int(cursor.lastrowid)

    def finish_run(
        self,
        run_id: int,
        status: str,
        final_text: str | None = None,
        error: str | None = None,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE agent_runs
                SET status = ?, ended_at = ?, final_text = ?, error = ?
                WHERE id = ?
                """,
                (status, utc_now(), final_text, error, run_id),
            )

    def add_run_event(self, run_id: int, kind: str, payload: dict[str, Any]) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO agent_events (run_id, seq, kind, payload_json, created_at)
                VALUES (
                    ?,
                    (SELECT COALESCE(MAX(seq), 0) + 1 FROM agent_events WHERE run_id = ?),
                    ?,
                    ?,
                    ?
                )
                """,
                (run_id, run_id, kind, json.dumps(payload), utc_now()),
            )
            return int(cursor.lastrowid)

    def get_run(self, run_id: int) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM agent_runs WHERE id = ?", (run_id,)
            ).fetchone()
            if row is None:
                return None
            events = connection.execute(
                """
                SELECT id, run_id, seq, kind, payload_json, created_at
                FROM agent_events WHERE run_id = ? ORDER BY seq
                """,
                (run_id,),
            ).fetchall()
        run = self._run_record(row)
        run["events"] = [
            {
                "id": event["id"],
                "run_id": event["run_id"],
                "seq": event["seq"],
                "kind": event["kind"],
                "payload": json.loads(event["payload_json"] or "{}"),
                "created_at": event["created_at"],
            }
            for event in events
        ]
        return run

    def list_chat_runs(self, chat_id: int) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM agent_runs WHERE chat_id = ? ORDER BY id DESC", (chat_id,)
            ).fetchall()
        return [self._run_record(row) for row in rows]

    # ---------------------------------------------------------------- projects

    def create_project(self, name: str, description: str = "", path: str = "") -> dict[str, Any]:
        now = utc_now()
        with self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO projects (name, description, path, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (name, description, path, now, now),
            )
            project_id = int(cursor.lastrowid)
        return self.get_project(project_id) or {"id": project_id, "name": name, "description": description, "path": path}

    def get_project(self, project_id: int) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, name, description, path, created_at, updated_at FROM projects WHERE id = ?",
                (project_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_projects(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, name, description, path, created_at, updated_at FROM projects ORDER BY id"
            ).fetchall()
        return [dict(row) for row in rows]

    def update_project(self, project_id: int, fields: dict[str, Any]) -> dict[str, Any] | None:
        if self.get_project(project_id) is None:
            return None
        updates: list[str] = ["updated_at = ?"]
        values: list[Any] = [utc_now()]
        if "name" in fields and fields["name"] is not None:
            updates.append("name = ?")
            values.append(str(fields["name"]))
        if "description" in fields and fields["description"] is not None:
            updates.append("description = ?")
            values.append(str(fields["description"]))
        if "path" in fields and fields["path"] is not None:
            updates.append("path = ?")
            values.append(str(fields["path"]))
        values.append(project_id)
        with self._connect() as connection:
            connection.execute(
                f"UPDATE projects SET {', '.join(updates)} WHERE id = ?", values
            )
        return self.get_project(project_id)

    def delete_project(self, project_id: int) -> bool:
        if self.get_project(project_id) is None:
            return False
        with self._connect() as connection:
            connection.execute("UPDATE chats SET project_id = NULL WHERE project_id = ?", (project_id,))
            connection.execute("DELETE FROM projects WHERE id = ?", (project_id,))
        return True

    # -------------------------------------------------------------- attachments

    def add_attachment(self, chat_id: int, path: str, kind: str, name: str) -> dict[str, Any]:
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT id, path, kind, name, created_at FROM chat_attachments WHERE chat_id = ? AND path = ?",
                (chat_id, path),
            ).fetchone()
            if existing:
                return dict(existing)
            now = utc_now()
            cursor = connection.execute(
                "INSERT INTO chat_attachments (chat_id, path, kind, name, created_at) VALUES (?, ?, ?, ?, ?)",
                (chat_id, path, kind, name, now),
            )
            attachment_id = int(cursor.lastrowid)
        return {"id": attachment_id, "path": path, "kind": kind, "name": name, "created_at": now}

    def list_attachments(self, chat_id: int) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, path, kind, name, created_at FROM chat_attachments WHERE chat_id = ? ORDER BY id",
                (chat_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def remove_attachment(self, chat_id: int, attachment_id: int) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM chat_attachments WHERE id = ? AND chat_id = ?",
                (attachment_id, chat_id),
            )
            return cursor.rowcount > 0

    def set_checksum(
        self,
        path: str,
        algorithm: str,
        value: str,
        file_signature: str | None = None,
        *, require_current: bool = False,
    ) -> None:
        with self._connect() as connection:
            if require_current:
                # Serialize only publication, never the expensive file read.
                connection.execute("BEGIN IMMEDIATE")
                if current_signature(Path(path)) != file_signature:
                    raise ValueError("Checksum calculation superseded")
            connection.execute(
                """
                INSERT INTO checksums (path, algorithm, value, file_signature)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(path, algorithm) DO UPDATE SET
                    value = excluded.value,
                    file_signature = excluded.file_signature
                """,
                (path, algorithm, value, file_signature),
            )

    def get_checksum(self, path: str, algorithm: str) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT value FROM checksums WHERE path = ? AND algorithm = ?",
                (path, algorithm),
            ).fetchone()
        return row["value"] if row else None

    def model_checksums(self) -> dict[str, tuple[str, str | None]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT path, value, file_signature FROM checksums WHERE algorithm = 'sha256'"
            ).fetchall()
        return {
            row["path"]: (row["value"], row["file_signature"])
            for row in rows
        }

    def delete_model(self, path: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM models WHERE path = ?", (path,))
            connection.execute("DELETE FROM checksums WHERE path = ?", (path,))

    def save_adapter(self, record: dict[str, Any]) -> dict[str, Any]:
        with self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO adapters (record_json) VALUES (?)",
                (json.dumps(record),),
            )
            adapter_id = int(cursor.lastrowid)
        stored = dict(record)
        stored["id"] = adapter_id
        with self._connect() as connection:
            connection.execute(
                "UPDATE adapters SET record_json = ? WHERE id = ?",
                (json.dumps(stored), adapter_id),
            )
        return stored

    def list_adapters(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, record_json FROM adapters ORDER BY id"
            ).fetchall()
        adapters = []
        for row in rows:
            record = json.loads(row["record_json"])
            record["id"] = row["id"]
            adapters.append(record)
        return adapters

    def get_adapter(self, adapter_id: int) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, record_json FROM adapters WHERE id = ?", (adapter_id,)
            ).fetchone()
        if row is None:
            return None
        record = json.loads(row["record_json"])
        record["id"] = row["id"]
        return record

    def update_adapter(self, adapter_id: int, record: dict[str, Any]) -> dict[str, Any]:
        stored = dict(record)
        stored["id"] = adapter_id
        with self._connect() as connection:
            connection.execute(
                "UPDATE adapters SET record_json = ? WHERE id = ?",
                (json.dumps(stored), adapter_id),
            )
        return stored

    def delete_adapter(self, adapter_id: int) -> bool:
        if self.get_adapter(adapter_id) is None:
            return False
        with self._connect() as connection:
            connection.execute("DELETE FROM adapters WHERE id = ?", (adapter_id,))
        return True

    def save_serving_profile(self, record: dict[str, Any]) -> dict[str, Any]:
        with self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO serving_profiles (record_json) VALUES (?)",
                (json.dumps(record),),
            )
            profile_id = int(cursor.lastrowid)
        stored = dict(record)
        stored["id"] = profile_id
        with self._connect() as connection:
            connection.execute(
                "UPDATE serving_profiles SET record_json = ? WHERE id = ?",
                (json.dumps(stored), profile_id),
            )
        return stored

    def list_serving_profiles(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, record_json FROM serving_profiles ORDER BY id"
            ).fetchall()
        profiles = []
        for row in rows:
            record = json.loads(row["record_json"])
            record["id"] = row["id"]
            profiles.append(record)
        return profiles

    def get_serving_profile(self, profile_id: int) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, record_json FROM serving_profiles WHERE id = ?",
                (profile_id,),
            ).fetchone()
        if row is None:
            return None
        record = json.loads(row["record_json"])
        record["id"] = row["id"]
        return record

    def delete_serving_profile(self, profile_id: int) -> bool:
        if self.get_serving_profile(profile_id) is None:
            return False
        with self._connect() as connection:
            connection.execute("DELETE FROM serving_profiles WHERE id = ?", (profile_id,))
        return True
