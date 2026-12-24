from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolate_discovery_homes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "_home"
    home.mkdir()
    repo_data = tmp_path / "_repo_data"
    (repo_data / "models").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr("app.resources.repo_data_dir", lambda: repo_data)
