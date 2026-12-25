import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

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
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(chats)")}
            if "project_id" not in columns:
                connection.execute("ALTER TABLE chats ADD COLUMN project_id INTEGER")
            if "skills_json" not in columns:
                connection.execute("ALTER TABLE chats ADD COLUMN skills_json TEXT NOT NULL DEFAULT '[]'")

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
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO settings (key, value_json) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json
                """,
                (key, json.dumps(value)),
            )

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT value_json FROM settings WHERE key = ?", (key,)
            ).fetchone()
        return json.loads(row["value_json"]) if row else default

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

    def save_profile(self, config: dict[str, Any]) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO profiles (name, config_json) VALUES (?, ?)",
                (config["name"], json.dumps(config)),
            )
            return int(cursor.lastrowid)

    def get_profile(self, profile_id: int) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, config_json FROM profiles WHERE id = ?", (profile_id,)
            ).fetchone()
        if row is None:
            return None
        profile = json.loads(row["config_json"])
        profile["id"] = row["id"]
        return profile

    def list_profiles(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, config_json FROM profiles ORDER BY id"
            ).fetchall()
        profiles = []
        for row in rows:
            profile = json.loads(row["config_json"])
            profile["id"] = row["id"]
            profiles.append(profile)
        return profiles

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

    def append_message(self, chat_id: int, role: str, content: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO messages (chat_id, role, content) VALUES (?, ?, ?)",
                (chat_id, role, content),
            )

    def get_chat(self, chat_id: int) -> dict[str, Any] | None:
        with self._connect() as connection:
            chat = connection.execute(
                "SELECT id, title, project_id, skills_json FROM chats WHERE id = ?", (chat_id,)
            ).fetchone()
            if chat is None:
                return None
            rows = connection.execute(
                "SELECT id, role, content FROM messages WHERE chat_id = ? ORDER BY id",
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
                {"id": row["id"], "role": row["role"], "content": row["content"]}
                for row in rows
            ],
        }

    def list_chats(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, title, project_id, skills_json FROM chats ORDER BY id"
            ).fetchall()
        return [
            {
                "id": row["id"],
                "title": row["title"],
                "project_id": row["project_id"],
                "skills": json.loads(row["skills_json"] or "[]"),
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
            self.append_message(chat_id, message["role"], message["content"])
        return chat_id

    def delete_chat(self, chat_id: int) -> bool:
        chat = self.get_chat(chat_id)
        if chat is None:
            return False
        with self._connect() as connection:
            connection.execute("DELETE FROM chat_attachments WHERE chat_id = ?", (chat_id,))
            connection.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
            connection.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
        return True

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
        }

    def create_run(self, chat_id: int | None, budget: dict[str, Any]) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO agent_runs (chat_id, status, budget_json, started_at)
                VALUES (?, 'running', ?, ?)
                """,
                (chat_id, json.dumps(budget), utc_now()),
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

    def create_project(self, name: str, description: str = "") -> dict[str, Any]:
        now = utc_now()
        with self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO projects (name, description, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (name, description, now, now),
            )
            project_id = int(cursor.lastrowid)
        return self.get_project(project_id) or {"id": project_id, "name": name, "description": description}

    def get_project(self, project_id: int) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, name, description, created_at, updated_at FROM projects WHERE id = ?",
                (project_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_projects(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, name, description, created_at, updated_at FROM projects ORDER BY id"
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

    def set_checksum(self, path: str, algorithm: str, value: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO checksums (path, algorithm, value) VALUES (?, ?, ?)
                ON CONFLICT(path, algorithm) DO UPDATE SET value = excluded.value
                """,
                (path, algorithm, value),
            )

    def get_checksum(self, path: str, algorithm: str) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT value FROM checksums WHERE path = ? AND algorithm = ?",
                (path, algorithm),
            ).fetchone()
        return row["value"] if row else None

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
