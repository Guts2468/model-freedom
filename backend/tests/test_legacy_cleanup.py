"""Upgrade cleanup must never stop an active legacy installation."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from app import inference
from app.resources import OWNED_PID_FILENAME


@pytest.fixture
def child():
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) as process:
        try:
            yield process
        finally:
            if process.poll() is None:
                process.kill()


def test_legacy_live_owner_is_untouched(tmp_path, child):
    path = tmp_path / OWNED_PID_FILENAME
    inference.write_owned_pid_record(path, child.pid)
    inference.reap_owned_inference_children(path, legacy_orphan_only=True)
    assert child.poll() is None
    assert path.exists()


def test_orphan_cleanup_rechecks_identity_and_preserves_new_record(tmp_path, child, monkeypatch):
    path = tmp_path / OWNED_PID_FILENAME
    monkeypatch.setattr(inference, "_is_orphan", lambda pid: True)
    path.write_text(json.dumps({"pid": child.pid, "starttime": "stale"}))
    inference.reap_owned_inference_children(path, legacy_orphan_only=True)
    assert child.poll() is None
    inference.write_owned_pid_record(path, child.pid)
    send = inference._signal_owned_pid

    def replace_record(*args):
        inference.write_owned_pid_record(path, os.getpid())
        send(*args)

    monkeypatch.setattr(inference, "_signal_owned_pid", replace_record)
    inference.reap_owned_inference_children(path, legacy_orphan_only=True)
    child.wait(timeout=3)
    assert json.loads(path.read_text())["pid"] == os.getpid()


def test_desktop_reaps_both_records(tmp_path, child, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("MODEL_FREEDOM_DB", "custom/alternate.db")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from desktop.model_freedom_desktop import ModelFreedomLauncher

    launcher = ModelFreedomLauncher.__new__(ModelFreedomLauncher)
    launcher._cleaned = False
    launcher.backend_process = None
    launcher.ownership_token = "new-launch"
    launcher.data_dir = tmp_path
    legacy = tmp_path / "custom" / "logs" / OWNED_PID_FILENAME
    inference.write_owned_pid_record(legacy, child.pid)
    monkeypatch.setattr(inference, "_is_orphan", lambda pid: pid == child.pid)
    launcher.cleanup()
    child.wait(timeout=3)
    assert not legacy.exists()


def test_ownership_token_does_not_alias_whitespace(monkeypatch):
    from app.resources import OWNERSHIP_TOKEN_ENV, ownership_token_from_env

    monkeypatch.setenv(OWNERSHIP_TOKEN_ENV, "owner")
    assert ownership_token_from_env() == "owner"
    monkeypatch.setenv(OWNERSHIP_TOKEN_ENV, " owner ")
    assert ownership_token_from_env() is None


@pytest.mark.parametrize("parent, expected", [(b"1", True), (b"42", False), (None, False)])
def test_orphan_detection_requires_positive_parent_evidence(monkeypatch, parent, expected):
    def read_stat(path):
        if parent is None:
            raise PermissionError
        return b"42 (name with ) inside) S " + parent + b" 99"

    monkeypatch.setattr(Path, "is_file", lambda path: True)
    monkeypatch.setattr(Path, "read_bytes", read_stat)
    assert inference._is_orphan(42) is expected


def test_legacy_publication_at_removal_survives(tmp_path, child, monkeypatch):
    path = tmp_path / OWNED_PID_FILENAME
    inference.write_owned_pid_record(path, child.pid)
    monkeypatch.setattr(inference, "_is_orphan", lambda pid: True)
    unlink, replace = Path.unlink, os.replace
    published = False

    def publish(source):
        nonlocal published
        if Path(source) == path and not published:
            published = True
            inference.write_owned_pid_record(path, os.getpid())

    def racing_unlink(source, **kwargs):
        publish(source)
        return unlink(source, **kwargs)

    def racing_replace(source, target):
        publish(source)
        return replace(source, target)

    monkeypatch.setattr(Path, "unlink", racing_unlink)
    monkeypatch.setattr(os, "replace", racing_replace)
    inference.reap_owned_inference_children(path, legacy_orphan_only=True)
    child.wait(timeout=3)
    assert published
    assert json.loads(path.read_text())["pid"] == os.getpid()
