"""Old Settings panels included all three switches with every advisory edit."""
from fastapi.testclient import TestClient

from app.main import create_app


def test_legacy_mixed_form_requires_explicit_fields_before_writing():
    with TestClient(create_app(":memory:", serve_frontend=False)) as client:
        switches = {"hf_opt_in": False, "file_tools_enabled": False, "vllm_opt_in": False}
        assert client.post("/api/settings", json=switches).status_code == 200
        latest = client.post("/api/settings", json={"file_tools_enabled": True}).json()
        form = {**switches, "memory_estimate_reserve_bytes": 0}
        rejected = client.post("/api/settings", json=form)
        assert rejected.status_code == 409
        assert "reload" in rejected.json()["detail"].lower()
        assert client.get("/api/settings").json() == latest

        header = "X-Settings-Fields"
        partial = client.post("/api/settings", json=form, headers={header: "hf_opt_in"})
        assert partial.status_code == 409
        assert client.get("/api/settings").json() == latest
        explicit = client.post("/api/settings", json=form, headers={header: ",".join(form)})
        assert explicit.status_code == 200
        assert explicit.json() == {**latest, **form}
