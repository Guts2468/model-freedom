"""A storage error must not leave a partially applied settings form."""
import sqlite3

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.mark.parametrize("memory", [False, True], ids=["disk", "memory"])
@pytest.mark.parametrize("failure", ["update", "delete"])
def test_mixed_settings_patch_rolls_back_on_storage_error(tmp_path, memory, failure):
    app = create_app(":memory:" if memory else tmp_path / "settings.db", serve_frontend=False)
    with TestClient(app) as client:
        initial = client.post("/api/settings", json={
            "hf_opt_in": False,
            "memory_estimate_cache_type_k": "q5_1",
            "memory_estimate_reserve_bytes": 1024,
        })
        assert initial.status_code == 200
        patch = {
            "hf_opt_in": True,
            "memory_estimate_cache_type_k": None,
            "memory_estimate_reserve_bytes": 0,
        }
        with app.state.store._connect() as db:
            db.execute("""
                CREATE TRIGGER fail_write BEFORE UPDATE ON settings
                WHEN NEW.key = 'memory_estimate_reserve_bytes'
                BEGIN SELECT RAISE(ABORT, 'simulated storage failure'); END
            """ if failure == "update" else """
                CREATE TRIGGER fail_write AFTER DELETE ON settings
                WHEN OLD.key = 'memory_estimate_cache_type_k'
                BEGIN SELECT RAISE(ABORT, 'simulated storage failure'); END
            """)
        with pytest.raises(sqlite3.IntegrityError, match="simulated storage failure"):
            client.post("/api/settings", json=patch)
        assert client.get("/api/settings").json() == initial.json()
        with app.state.store._connect() as db:
            db.execute("DROP TRIGGER fail_write")
        saved = client.post("/api/settings", json=patch)
        assert saved.status_code == 200
        assert saved.json() == client.get("/api/settings").json() == {**initial.json(), **patch}
