from pathlib import Path

from app.store import Store


def test_store_persists_model_metadata(tmp_path: Path) -> None:
    store = Store(tmp_path / "model-freedom.db")

    store.upsert_model(
        {
            "path": "/models/tiny.gguf",
            "name": "tiny",
            "format": "gguf",
            "size_bytes": 1234,
            "modified_at": 100.0,
            "metadata": {"architecture": "llama", "quantization": "Q4_K_M"},
        }
    )

    models = store.list_models()
    assert len(models) == 1
    assert models[0]["path"] == "/models/tiny.gguf"
    assert models[0]["metadata"]["quantization"] == "Q4_K_M"


def test_store_persists_settings_and_scan_roots(tmp_path: Path) -> None:
    db_path = tmp_path / "model-freedom.db"
    store = Store(db_path)

    store.set_setting("hf_opt_in", False)
    store.set_setting("file_tools_enabled", True)
    store.add_scan_root("/models")
    store.add_scan_root("/mnt/models")

    reopened = Store(db_path)
    assert reopened.get_setting("hf_opt_in") is False
    assert reopened.get_setting("file_tools_enabled") is True
    assert reopened.list_scan_roots() == ["/models", "/mnt/models"]


def test_store_persists_profiles_with_full_config(tmp_path: Path) -> None:
    store = Store(tmp_path / "model-freedom.db")
    config = {
        "name": "Coder",
        "model_path": "/models/coder.gguf",
        "system_prompt": "You are a careful assistant.",
        "parameters": {
            "n_ctx": 8192,
            "temperature": 0.2,
            "top_p": 0.95,
            "top_k": 40,
            "repeat_penalty": 1.1,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "mirostat": 0,
            "mirostat_tau": 5.0,
            "mirostat_eta": 0.1,
            "rope_scaling": 1.0,
            "rope_freq_base": 10000,
            "n_gpu_layers": 32,
            "n_batch": 512,
            "threads": 8,
        },
        "loras": [{"path": "/loras/coder.gguf", "alpha": 1.25, "enabled": True}],
    }

    profile_id = store.save_profile(config)
    loaded = store.get_profile(profile_id)

    assert loaded["name"] == "Coder"
    assert loaded["parameters"]["n_ctx"] == 8192
    assert loaded["loras"][0]["alpha"] == 1.25
    assert loaded["system_prompt"] == "You are a careful assistant."
    assert len(store.list_profiles()) == 1
    store.delete_profile(profile_id)
    assert store.list_profiles() == []


def test_store_exports_and_imports_chat_sessions(tmp_path: Path) -> None:
    store = Store(tmp_path / "model-freedom.db")
    session_id = store.create_chat({"title": "Test chat"})
    store.append_message(session_id, "user", "Hello")
    store.append_message(session_id, "assistant", "Hi there")

    exported = store.export_chat(session_id)
    imported_id = store.import_chat(exported)
    imported = store.get_chat(imported_id)

    assert exported["title"] == "Test chat"
    assert [message["content"] for message in exported["messages"]] == ["Hello", "Hi there"]
    assert [message["content"] for message in imported["messages"]] == ["Hello", "Hi there"]
    assert len(store.list_chats()) == 2


def test_store_persists_checksums_and_deletes_models(tmp_path: Path) -> None:
    store = Store(tmp_path / "model-freedom.db")
    store.upsert_model(
        {
            "path": "/models/tiny.gguf",
            "name": "tiny",
            "format": "gguf",
            "size_bytes": 10,
            "modified_at": 1.0,
            "metadata": {},
        }
    )
    store.set_checksum("/models/tiny.gguf", "sha256", "abc123")

    assert store.get_checksum("/models/tiny.gguf", "sha256") == "abc123"
    store.delete_model("/models/tiny.gguf")
    assert store.list_models() == []


def test_store_migrates_project_path_column(tmp_path: Path) -> None:
    import sqlite3

    db_path = tmp_path / "legacy.db"
    connection = sqlite3.connect(db_path)
    connection.execute(
        """
        CREATE TABLE projects (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        "INSERT INTO projects (name, description, created_at, updated_at) VALUES ('legacy', '', '2026-01-01', '2026-01-01')"
    )
    connection.commit()
    connection.close()

    store = Store(db_path)
    legacy = store.list_projects()[0]
    assert legacy["name"] == "legacy"
    assert legacy["path"] == ""
    created = store.create_project("repo", "", "/tmp/repo")
    assert created["path"] == "/tmp/repo"
