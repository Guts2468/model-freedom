"""Shutdown drain, owned-child cleanup, and desktop teardown tests."""

from __future__ import annotations

import errno
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.inference import InferenceBusyError, InferenceManager, write_owned_pid_record
from app.main import create_app
from app.providers.llama_server import LlamaServerProvider, default_runner

TIMEOUT = 5.0


class FakeProvider:
    def __init__(self, name: str = "p1") -> None:
        self.name = name
        self.stopped = False
        self.stop_calls = 0
        self.entered = threading.Event()
        self.release = threading.Event()
        self.block = False
        self.process: Any = None

    def start(self, profile: dict[str, Any]) -> None:
        return None

    def stop(self) -> None:
        self.stop_calls += 1
        self.stopped = True

    def health(self) -> dict[str, Any]:
        return {"ok": not self.stopped, "reason": "Backend available", "port": 18081}

    def chat(
        self,
        messages: list[dict[str, str]],
        adapters: list[dict[str, Any]],
        scales: list[float],
        params: dict[str, Any],
    ) -> Iterator[str]:
        self.entered.set()
        if self.block:
            assert self.release.wait(timeout=TIMEOUT), "generation was never released"
        yield self.name

    def chat_deltas(
        self,
        messages: list[dict[str, Any]],
        adapters: list[dict[str, Any]],
        scales: list[float],
        params: dict[str, Any],
    ) -> Iterator[tuple[str, str]]:
        for token in self.chat(messages, adapters, scales, params):
            yield ("content", token)


class InprocessFake(FakeProvider):
    """Stand-in for llama-cpp-python: stop() must stay safe during a live stream."""

    def stop(self) -> None:
        super().stop()
        self.model = None


def _model_file(tmp_path: Path, name: str = "a.gguf") -> Path:
    path = tmp_path / name
    path.write_bytes(b"gguf")
    return path


def _manager(tmp_path: Path, provider: FakeProvider, drain_s: float = 0.2) -> InferenceManager:
    manager = InferenceManager(log_dir=tmp_path, shutdown_drain_s=drain_s)
    manager._make_provider = lambda backend: provider  # type: ignore[method-assign]
    manager.load(str(_model_file(tmp_path)), None, None, "llama_server", 18081)
    return manager


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _wait_dead(pid: int, timeout: float = TIMEOUT) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
            if stat[stat.rfind(")") + 2] == "Z":
                return True
        except OSError:
            pass  # Without procfs, check process liveness below.
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_alive(pid)


def test_ordinary_unload_still_409_during_active_call(tmp_path: Path) -> None:
    provider = FakeProvider()
    provider.block = True
    manager = _manager(tmp_path, provider)
    worker = threading.Thread(target=lambda: list(manager.stream([{"role": "user", "content": "hi"}])))
    worker.start()
    assert provider.entered.wait(timeout=TIMEOUT)
    with pytest.raises(InferenceBusyError, match="busy"):
        manager.unload()
    assert provider.stopped is False
    provider.release.set()
    worker.join(timeout=TIMEOUT)
    assert manager.unload()["loaded"] is False


def test_ordinary_http_unload_still_409_during_active_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = FakeProvider()
    provider.block = True
    monkeypatch.setattr("app.routers.inference.file_tools.ensure_within_roots", lambda *a, **k: None)
    app = create_app(tmp_path / "mf.db", serve_frontend=False)
    manager = _manager(tmp_path, provider)
    app.state.inference = manager
    with TestClient(app) as client:
        worker = threading.Thread(
            target=lambda: client.post("/api/chat/stream", json={"message": "hi"})
        )
        worker.start()
        assert provider.entered.wait(timeout=TIMEOUT)
        unload = client.post("/api/inference/unload")
        assert unload.status_code == 409
        assert "busy" in unload.json()["detail"].lower()
        assert provider.stopped is False
        provider.release.set()
        worker.join(timeout=TIMEOUT)


def test_shutdown_drains_active_call_then_stops_provider(tmp_path: Path) -> None:
    provider = FakeProvider()
    provider.block = True
    manager = _manager(tmp_path, provider, drain_s=2.0)
    worker = threading.Thread(target=lambda: list(manager.stream([{"role": "user", "content": "hi"}])))
    worker.start()
    assert provider.entered.wait(timeout=TIMEOUT)

    finished = threading.Event()

    def _shutdown() -> None:
        manager.shutdown()
        finished.set()

    stopper = threading.Thread(target=_shutdown)
    stopper.start()
    time.sleep(0.05)
    assert provider.stopped is False
    provider.release.set()
    worker.join(timeout=TIMEOUT)
    assert finished.wait(timeout=TIMEOUT)
    stopper.join(timeout=TIMEOUT)
    assert provider.stopped is True
    assert manager.provider is None


def test_shutdown_timeout_still_stops_busy_provider(tmp_path: Path) -> None:
    provider = FakeProvider()
    provider.block = True
    manager = _manager(tmp_path, provider, drain_s=0.15)
    worker = threading.Thread(target=lambda: list(manager.stream([{"role": "user", "content": "hi"}])))
    worker.start()
    assert provider.entered.wait(timeout=TIMEOUT)
    started = time.monotonic()
    manager.shutdown()
    elapsed = time.monotonic() - started
    assert elapsed < 2.0
    assert provider.stopped is True
    provider.release.set()
    worker.join(timeout=TIMEOUT)


def test_shutdown_is_idempotent(tmp_path: Path) -> None:
    provider = FakeProvider()
    manager = _manager(tmp_path, provider)
    manager.shutdown()
    manager.shutdown()
    manager.shutdown()
    assert provider.stop_calls == 1
    assert manager.provider is None


def test_shutdown_rejects_new_reservations(tmp_path: Path) -> None:
    provider = FakeProvider()
    provider.block = True
    manager = _manager(tmp_path, provider, drain_s=1.0)
    worker = threading.Thread(target=lambda: list(manager.stream([{"role": "user", "content": "hi"}])))
    worker.start()
    assert provider.entered.wait(timeout=TIMEOUT)

    started = threading.Event()

    def _shutdown() -> None:
        started.set()
        manager.shutdown()

    stopper = threading.Thread(target=_shutdown)
    stopper.start()
    assert started.wait(timeout=TIMEOUT)
    deadline = time.time() + TIMEOUT
    rejected = False
    while time.time() < deadline:
        try:
            manager.pin()
        except RuntimeError as error:
            if "shut" in str(error).lower() or "unload" in str(error).lower():
                rejected = True
                break
        time.sleep(0.01)
    provider.release.set()
    worker.join(timeout=TIMEOUT)
    stopper.join(timeout=TIMEOUT)
    assert rejected
    with pytest.raises(RuntimeError):
        manager.pin()


def test_shutdown_safe_for_inprocess_stream(tmp_path: Path) -> None:
    from app.inference import ServingBackend

    provider = InprocessFake()
    provider.block = True
    manager = _manager(tmp_path, provider, drain_s=0.15)
    manager.backend = ServingBackend.llama_cpp_inprocess
    errors: list[BaseException] = []

    def _stream() -> None:
        try:
            list(manager.stream([{"role": "user", "content": "hi"}]))
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    worker = threading.Thread(target=_stream)
    worker.start()
    assert provider.entered.wait(timeout=TIMEOUT)
    manager.shutdown()
    assert not provider.stopped
    provider.release.set()
    worker.join(timeout=TIMEOUT)
    assert not errors
    assert provider.stopped is True
    assert manager._active_calls == 0


def test_lifespan_shutdown_stops_busy_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = FakeProvider()
    provider.block = True
    monkeypatch.setattr("app.routers.inference.file_tools.ensure_within_roots", lambda *a, **k: None)
    app = create_app(tmp_path / "mf.db", serve_frontend=False)
    manager = _manager(tmp_path, provider, drain_s=0.15)
    app.state.inference = manager
    # Keep the request transport alive when the lifespan client's portal closes.
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        client = TestClient(app)
        try:
            with TestClient(app):
                request = pool.submit(client.post, "/api/chat/stream", json={"message": "hi"})
                assert provider.entered.wait(timeout=TIMEOUT)
        finally:
            provider.release.set()
        assert request.result(timeout=TIMEOUT).status_code == 200
        client.close()
    assert provider.stopped is True


def test_lifespan_shutdown_does_not_mask_cleanup_failure(tmp_path: Path) -> None:
    provider = FakeProvider()
    app = create_app(tmp_path / "mf.db", serve_frontend=False)
    manager = _manager(tmp_path, provider)
    app.state.inference = manager

    def broken_stop() -> None:
        raise RuntimeError("cleanup boom")

    provider.stop = broken_stop  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="cleanup boom"):
        with TestClient(app):
            pass


def test_llama_server_stop_is_idempotent(tmp_path: Path) -> None:
    model = tmp_path / "base.gguf"
    model.write_bytes(b"gguf")

    class FakeProcess:
        def __init__(self) -> None:
            self.pid = 4242
            self.terminated = False
            self.killed = False
            self.wait_calls = 0

        def poll(self) -> int | None:
            return 0 if self.terminated or self.killed else None

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            self.killed = True

        def wait(self, timeout: float | None = None) -> int:
            self.wait_calls += 1
            return 0

    class FakeHttp:
        def get(self, url: str, timeout: float = 5.0) -> Any:
            return type("R", (), {"status_code": 200})()

        def post(self, url: str, json: Any = None, timeout: float = 5.0) -> Any:
            return type("R", (), {"status_code": 200, "raise_for_status": lambda self: None})()

    process = FakeProcess()
    provider = LlamaServerProvider(
        binary="llama-server",
        runner=lambda command, log_path: process,
        http=FakeHttp(),
        log_dir=tmp_path / "logs",
        port_checker=lambda host, port: True,
    )
    provider.start({"base_model": str(model), "adapter_slots": [], "port": 18081, "parameters": {}})
    provider.stop()
    provider.stop()
    assert process.terminated is True
    assert provider.process is None


def test_owned_child_stop_leaves_no_survivor(tmp_path: Path) -> None:
    log_path = tmp_path / "child.log"
    child = default_runner(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        log_path,
    )
    try:
        assert child.poll() is None
        provider = LlamaServerProvider(log_dir=tmp_path / "logs")
        provider.process = child
        provider.stop()
        assert _wait_dead(child.pid)
        assert child.poll() is not None
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=2)


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux parent-death signaling")
def test_owned_child_dies_when_backend_parent_is_killed(tmp_path: Path) -> None:
    from app.inference import reap_owned_inference_children

    cleanup_record = tmp_path / "child-identity.json"
    child_pid_file = tmp_path / "child.pid"
    parent_code = r"""
import os, sys, time
from pathlib import Path
import app.inference  # noqa: F401  # import before providers to avoid circular import
from app.providers.llama_server import default_runner
log_path = Path(sys.argv[1])
pid_file = Path(sys.argv[2])
child = default_runner([sys.executable, "-c", "import time; time.sleep(30)"], log_path)
pid_file.write_text(str(child.pid))
time.sleep(30)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    parent = subprocess.Popen(
        [sys.executable, "-c", parent_code, str(tmp_path / "parent.log"), str(child_pid_file)],
        env=env,
    )
    try:
        deadline = time.time() + TIMEOUT
        while time.time() < deadline and not child_pid_file.exists():
            time.sleep(0.05)
        assert child_pid_file.exists()
        child_pid = int(child_pid_file.read_text())
        assert _pid_alive(child_pid)
        write_owned_pid_record(cleanup_record, child_pid)
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=TIMEOUT)
        assert _wait_dead(child_pid), "owned inference child survived backend kill"
        cleanup_record.unlink()
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=2)
        if cleanup_record.exists():
            reap_owned_inference_children(cleanup_record)


def test_shutdown_does_not_kill_unrelated_process(tmp_path: Path) -> None:
    outsider = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    provider = FakeProvider()
    manager = _manager(tmp_path, provider)
    try:
        manager.shutdown()
        time.sleep(0.1)
        assert outsider.poll() is None
        assert _pid_alive(outsider.pid)
    finally:
        outsider.kill()
        outsider.wait(timeout=2)



def test_shutdown_after_pin_release_does_not_wait_full_drain(tmp_path: Path) -> None:
    provider = FakeProvider()
    manager = _manager(tmp_path, provider, drain_s=1.0)
    lease, _status = manager.pin()
    lease.release()
    started = time.monotonic()
    manager.shutdown()
    elapsed = time.monotonic() - started
    assert elapsed < 0.5
    assert provider.stopped is True


def test_reap_refuses_recycled_pid_without_identity(tmp_path: Path) -> None:
    outsider = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    pid_file = tmp_path / "owned-inference.pid"
    pid_file.write_text(str(outsider.pid))
    try:
        from app.inference import reap_owned_inference_children

        reap_owned_inference_children(pid_file)
        time.sleep(0.1)
        assert outsider.poll() is None
    finally:
        outsider.kill()
        outsider.wait(timeout=2)


def test_desktop_cleanup_reaps_owned_child_and_skips_outsiders(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from desktop.model_freedom_desktop import ModelFreedomLauncher, reap_owned_inference_children

    owned = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
    )
    outsider = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    pid_file = tmp_path / "owned-inference.pid"
    write_owned_pid_record(pid_file, owned.pid)
    try:
        reap_owned_inference_children(pid_file)
        assert _wait_dead(owned.pid)
        assert outsider.poll() is None
        reap_owned_inference_children(pid_file)
        assert outsider.poll() is None
    finally:
        if owned.poll() is None:
            owned.kill()
            owned.wait(timeout=2)
        outsider.kill()
        outsider.wait(timeout=2)

    launcher = ModelFreedomLauncher.__new__(ModelFreedomLauncher)
    launcher._closing = False
    launcher._cleaned = False
    launcher.backend_process = None
    launcher.backend_port = 1
    launcher.data_dir = tmp_path
    launcher.ownership_token = "partial-launcher"
    launcher.cleanup()
    launcher.cleanup()
    assert launcher._cleaned is True


def test_force_stop_rechecks_pid_identity(tmp_path, monkeypatch):
    import errno
    from app import inference

    pid_file = tmp_path / "owned.pid"
    pid_file.write_text('{"pid": 99999, "starttime": "first"}')
    identities = iter(["first", "first", "replacement"])
    calls = []
    monkeypatch.setattr(inference, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(inference, "read_process_identity", lambda pid: {"starttime": next(identities)})
    monkeypatch.setattr(os, "pidfd_open", lambda pid, flags=0: (_ for _ in ()).throw(OSError(errno.ENOSYS, "no pidfd")), raising=False)
    monkeypatch.setattr(os, "kill", lambda pid, sig: calls.append(sig))
    inference.reap_owned_inference_children(pid_file, timeout_s=0)
    assert calls == [signal.SIGTERM]


def test_effective_pid_path_tracks_database_configuration(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("MODEL_FREEDOM_OWNERSHIP_TOKEN", raising=False)
    from app.resources import effective_db_path, owned_inference_pid_file

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.delenv("MODEL_FREEDOM_DB", raising=False)
    monkeypatch.setenv("MODEL_FREEDOM_DATA_DIR", str(data_dir))
    monkeypatch.setenv("MODEL_FREEDOM_USE_USER_DATA", "1")

    assert effective_db_path(data_dir=data_dir) == data_dir / "model-freedom.db"
    assert owned_inference_pid_file(data_dir=data_dir) == data_dir / "logs" / "owned-inference.pid"

    external = tmp_path / "external" / "custom.db"
    monkeypatch.setenv("MODEL_FREEDOM_DB", str(external))
    assert effective_db_path(data_dir=data_dir) == external
    assert owned_inference_pid_file(data_dir=data_dir) == external.parent / "logs" / "owned-inference.pid"

    monkeypatch.setenv("MODEL_FREEDOM_DB", "relative/custom.db")
    assert effective_db_path(data_dir=data_dir) == data_dir / "relative" / "custom.db"
    assert owned_inference_pid_file(data_dir=data_dir) == data_dir / "relative" / "logs" / "owned-inference.pid"

    monkeypatch.setenv("MODEL_FREEDOM_OWNERSHIP_TOKEN", "launch-abc")
    assert (
        owned_inference_pid_file(data_dir=data_dir)
        == data_dir / "relative" / "logs" / "owned-inference.launch-abc.pid"
    )
    monkeypatch.delenv("MODEL_FREEDOM_OWNERSHIP_TOKEN", raising=False)

    assert not (data_dir / "model-freedom.db").exists()
    assert not (external.parent / "logs").exists()
    assert not (data_dir / "relative").exists()


def _launcher_for_cleanup(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from desktop.model_freedom_desktop import ModelFreedomLauncher

    launcher = ModelFreedomLauncher.__new__(ModelFreedomLauncher)
    launcher._closing = False
    launcher._cleaned = False
    launcher.backend_process = None
    launcher.backend_port = 1
    launcher.data_dir = tmp_path / "data"
    launcher.data_dir.mkdir(parents=True, exist_ok=True)
    launcher.ownership_token = "test-desktop-owner"
    return launcher


@pytest.mark.parametrize("db_override", ["external/custom.db", None])
def test_desktop_cleanup_reaps_owned_child_at_effective_pid_path(
    tmp_path: Path, monkeypatch, db_override: str | None
) -> None:
    from app.resources import owned_inference_pid_file

    data_dir = tmp_path / "data"
    monkeypatch.setenv("MODEL_FREEDOM_DATA_DIR", str(data_dir))
    monkeypatch.setenv("MODEL_FREEDOM_USE_USER_DATA", "1")
    if db_override is None:
        monkeypatch.delenv("MODEL_FREEDOM_DB", raising=False)
    else:
        monkeypatch.setenv("MODEL_FREEDOM_DB", db_override)
    launcher = _launcher_for_cleanup(tmp_path)
    pid_file = owned_inference_pid_file(
        data_dir=data_dir, ownership_token=launcher.ownership_token
    )

    owned = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
    )
    outsider = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    write_owned_pid_record(pid_file, owned.pid)
    try:
        launcher.cleanup()
        assert _wait_dead(owned.pid), "owned inference child survived cleanup"
        assert outsider.poll() is None
    finally:
        if owned.poll() is None:
            owned.kill()
            owned.wait(timeout=2)
        outsider.kill()
        outsider.wait(timeout=2)


def test_reap_refuses_stale_process_start_time(tmp_path: Path) -> None:
    from app.inference import reap_owned_inference_children

    outsider = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    pid_file = tmp_path / "owned-inference.pid"
    pid_file.write_text(
        json.dumps({"pid": outsider.pid, "starttime": "definitely-not-this-process"})
    )
    try:
        reap_owned_inference_children(pid_file, timeout_s=0.1)
        time.sleep(0.1)
        assert outsider.poll() is None
    finally:
        outsider.kill()
        outsider.wait(timeout=2)


def _require_pidfd():
    if not callable(getattr(os, "pidfd_open", None)) or not callable(
        getattr(signal, "pidfd_send_signal", None)
    ):
        pytest.skip("pidfd signaling is not available on this platform")

    try:
        fd = os.pidfd_open(os.getpid(), 0)
        try:
            signal.pidfd_send_signal(fd, 0)
        finally:
            os.close(fd)
    except OSError as error:
        pytest.skip(f"pidfd unavailable: {error}")


def test_reap_signals_only_through_verified_pidfd(tmp_path: Path, monkeypatch) -> None:
    import errno
    from app import inference

    _require_pidfd()
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    pid_file = tmp_path / "owned-inference.pid"
    write_owned_pid_record(pid_file, child.pid)
    signaled: list[int] = []
    killed: list[int] = []
    real_send = signal.pidfd_send_signal
    real_kill = os.kill

    def fake_send(fd: int, sig: int, *args: object) -> None:
        signaled.append(sig)
        return real_send(fd, sig, *args)

    def fake_kill(pid: int, sig: int) -> None:
        if sig != 0:
            killed.append(sig)
        return real_kill(pid, sig)

    monkeypatch.setattr(signal, "pidfd_send_signal", fake_send)
    monkeypatch.setattr(inference.os, "kill", fake_kill)
    try:
        inference.reap_owned_inference_children(pid_file, timeout_s=TIMEOUT)
        assert _wait_dead(child.pid)
        assert signaled == [signal.SIGTERM]
        assert killed == []
    finally:
        monkeypatch.undo()
        if child.poll() is None:
            child.kill()
            child.wait(timeout=2)


def test_reap_fails_closed_when_pidfd_identity_is_ambiguous(tmp_path: Path, monkeypatch) -> None:
    import errno
    from app import inference

    outsider = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    pid_file = tmp_path / "owned-inference.pid"
    pid_file.write_text(json.dumps({"pid": outsider.pid, "starttime": "stale"}))
    signals: list[int] = []
    monkeypatch.setattr(signal, "pidfd_send_signal", lambda fd, sig, *a: signals.append(sig), raising=False)
    monkeypatch.setattr(os, "kill", lambda pid, sig: signals.append(sig) if sig != 0 else None)
    try:
        inference.reap_owned_inference_children(pid_file, timeout_s=0.1)
        assert signals == []
        assert outsider.poll() is None
    finally:
        monkeypatch.undo()
        outsider.kill()
        outsider.wait(timeout=2)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux child wrapper")
def test_frozen_launcher_never_relaunches_desktop(tmp_path, monkeypatch):
    from app.providers import llama_server

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", "/fake/desktop")
    monkeypatch.setattr(subprocess, "Popen", lambda argv, **kwargs: argv)
    argv = llama_server._spawn_owned_child(["llama-server"], tmp_path / "child.log")
    assert argv[0] in ("/usr/bin/python3", "llama-server")
    assert argv[-1] == "llama-server"

def test_two_owners_in_same_logs_dir_do_not_disturb_each_other(tmp_path: Path) -> None:
    from app.inference import reap_owned_inference_children
    from app.resources import owned_inference_pid_file

    data_dir = tmp_path / "shared-data"
    data_dir.mkdir()
    logs = data_dir / "logs"
    logs.mkdir()
    owner_a = "desktop-alpha"
    owner_b = "desktop-beta"
    pid_a = owned_inference_pid_file(data_dir=data_dir, ownership_token=owner_a)
    pid_b = owned_inference_pid_file(data_dir=data_dir, ownership_token=owner_b)

    child_a = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
    )
    child_b = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=True,
    )
    write_owned_pid_record(pid_a, child_a.pid)
    write_owned_pid_record(pid_b, child_b.pid)
    try:
        reap_owned_inference_children(pid_a, timeout_s=TIMEOUT)
        assert _wait_dead(child_a.pid)
        assert child_b.poll() is None
        assert pid_b.is_file(), "second owner's record must remain until it reaps"
        reap_owned_inference_children(pid_b, timeout_s=TIMEOUT)
        assert _wait_dead(child_b.pid)
        assert not pid_b.exists()
    finally:
        for child in (child_a, child_b):
            if child.poll() is None:
                child.kill()
                child.wait(timeout=2)


@pytest.mark.parametrize("failure", [errno.EMFILE, errno.ENFILE])
def test_reap_falls_back_under_fd_pressure(tmp_path: Path, monkeypatch, failure) -> None:
    from app import inference

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    pid_file = tmp_path / "owned-inference.pid"
    write_owned_pid_record(pid_file, child.pid)
    calls: list[tuple[int, int]] = []

    def fake_pidfd_open(pid: int, flags: int = 0) -> int:
        raise OSError(failure, "too many open files")

    real_kill = os.kill

    def track_kill(pid: int, sig: int) -> None:
        if sig != 0:
            calls.append((pid, sig))
        return real_kill(pid, sig)

    monkeypatch.setattr(os, "pidfd_open", fake_pidfd_open, raising=False)
    monkeypatch.setattr(signal, "pidfd_send_signal", lambda *a: pytest.fail("no fd"), raising=False)
    monkeypatch.setattr(inference.os, "kill", track_kill)
    try:
        inference.reap_owned_inference_children(pid_file, timeout_s=TIMEOUT)
        assert _wait_dead(child.pid)
        assert (child.pid, signal.SIGTERM) in calls
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=2)


def test_pid_alive_without_procfs(tmp_path: Path, monkeypatch) -> None:
    from app import inference

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
    try:
        monkeypatch.setattr(
            Path,
            "read_text",
            lambda self, *args, **kwargs: (_ for _ in ()).throw(OSError(2, "no proc")),
            raising=False,
        )
        assert inference._pid_alive(child.pid) is True
    finally:
        child.kill()
        child.wait(timeout=2)

def test_inference_managers_without_token_do_not_share_pid_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MODEL_FREEDOM_OWNERSHIP_TOKEN", raising=False)
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    first = InferenceManager(log_dir=log_dir)
    second = InferenceManager(log_dir=log_dir)
    assert first._ownership_token != second._ownership_token
    assert first._owned_pid_path() != second._owned_pid_path()


def test_effective_db_path_without_data_dir_does_not_create_user_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.resources import effective_db_path, user_data_dir_path

    platform_dir = tmp_path / "platform-model-freedom"
    monkeypatch.delenv("MODEL_FREEDOM_DB", raising=False)
    monkeypatch.delenv("MODEL_FREEDOM_DATA_DIR", raising=False)
    monkeypatch.setenv("MODEL_FREEDOM_USE_USER_DATA", "1")
    monkeypatch.setattr(
        "app.resources.platformdirs.user_data_dir",
        lambda app: str(platform_dir),
    )
    assert effective_db_path() == platform_dir / "model-freedom.db"
    assert not platform_dir.exists()


def test_ownership_token_must_be_safe_filename() -> None:
    from app.resources import normalize_ownership_token

    with pytest.raises(ValueError, match="Invalid ownership token"):
        normalize_ownership_token("bad.token")
    with pytest.raises(ValueError, match="Invalid ownership token"):
        normalize_ownership_token("")

    assert normalize_ownership_token("launch-abc_1") == "launch-abc_1"


def test_pidfd_identity_recovers_after_closing_descriptor(tmp_path: Path, monkeypatch) -> None:
    from app import inference

    _require_pidfd()
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    pid_file = tmp_path / "owned-inference.pid"
    write_owned_pid_record(pid_file, child.pid)
    real_identity = inference.read_process_identity(child.pid)
    assert real_identity is not None
    calls = {"n": 0}

    def flaky_identity(pid: int):
        calls["n"] += 1
        if calls["n"] == 1:
            return None
        return real_identity

    monkeypatch.setattr(inference, "read_process_identity", flaky_identity)
    try:
        inference.reap_owned_inference_children(pid_file, timeout_s=TIMEOUT)
        assert _wait_dead(child.pid)
        assert calls["n"] >= 2
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=2)


@pytest.mark.parametrize("blocked", ["record", "identity"])
def test_unreadable_ownership_is_preserved_for_retry(tmp_path, monkeypatch, blocked):
    from app import inference

    path = tmp_path / "owned.pid"
    path.write_text('{"pid": 99999, "starttime": "123"}')
    monkeypatch.setattr(os, "pidfd_open", None, raising=False)
    monkeypatch.setattr(os, "kill", lambda *_: pytest.fail("unverified signal"))
    monkeypatch.setattr(inference, "_pid_alive", lambda pid: True)
    if blocked == "record":
        def exhausted(*args, **kwargs):
            raise OSError(errno.EMFILE, "descriptor pressure")
        monkeypatch.setattr(Path, "read_text", exhausted)
    else:
        monkeypatch.setattr(inference, "read_process_identity", lambda pid: None)
    inference.reap_owned_inference_children(path)
    assert path.exists()


@pytest.mark.parametrize("fail_at", [1, 2, 3])
def test_transient_identity_failure_keeps_record(tmp_path, monkeypatch, fail_at):
    from app import inference

    path = tmp_path / "owned.pid"
    record = {"pid": 99999, "starttime": "123"}
    path.write_text(json.dumps(record))
    identities = iter([record] * (fail_at - 1) + [None, record])
    events: list[str] = []

    def identity(pid: int):
        value = next(identities)
        events.append("ok" if value is not None else "fail")
        return value

    def kill(pid: int, sig: int) -> None:
        if sig != 0:
            events.append("signal")

    monkeypatch.setattr(os, "pidfd_open", None, raising=False)
    monkeypatch.setattr(os, "kill", kill)
    monkeypatch.setattr(inference, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(inference, "read_process_identity", identity)
    inference.reap_owned_inference_children(path, timeout_s=0)
    assert "fail" in events
    assert "signal" not in events[events.index("fail"):]
    assert path.exists()
