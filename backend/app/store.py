import json
import sqlite3
from pathlib import Path
from typing import Any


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
                "INSERT INTO chats (title) VALUES (?)",
                (metadata.get("title", "New chat"),),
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
                "SELECT id, title FROM chats WHERE id = ?", (chat_id,)
            ).fetchone()
            if chat is None:
                return None
            rows = connection.execute(
                "SELECT id, role, content FROM messages WHERE chat_id = ? ORDER BY id",
                (chat_id,),
            ).fetchall()
        return {
            "id": chat["id"],
            "title": chat["title"],
            "messages": [
                {"id": row["id"], "role": row["role"], "content": row["content"]}
                for row in rows
            ],
        }

    def list_chats(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute("SELECT id, title FROM chats ORDER BY id").fetchall()
        return [{"id": row["id"], "title": row["title"]} for row in rows]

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
            connection.execute("DELETE FROM messages WHERE chat_id = ?", (chat_id,))
            connection.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
        return True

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
