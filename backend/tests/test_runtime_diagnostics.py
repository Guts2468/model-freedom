from app import resources
from app.inference import InferenceManager
from app.providers.llama_server import LlamaServerProvider
import pytest


class LocalServer(LlamaServerProvider):
    def start(self, profile):
        self.running = True

    def health(self):
        return {"ok": self.running}

    def stop(self):
        self.running = False
        self._diagnostics.add("gpu_compilation")


def test_runtime_samples_only_real_transitions(tmp_path, monkeypatch):
    manager = InferenceManager(log_dir=tmp_path)
    model = tmp_path / "a.gguf"
    model.write_bytes(b"GGUF")
    readings = [0, 2048, 1024]

    def probe():
        return {"available": True, "name": "GPU", "free_bytes": readings.pop(0)}

    monkeypatch.setattr(resources, "vram_status", probe)
    monkeypatch.setattr(manager, "_make_provider", lambda _: LocalServer(log_dir=tmp_path))

    def load():
        return manager.load(str(model), backend="llama_server")["runtime_diagnostics"]

    assert manager.status()["runtime_diagnostics"] is None
    started = load()
    assert started["before_load"]["free_bytes"] == 0
    assert load() == started
    assert manager.status()["runtime_diagnostics"] == started
    assert readings == [2048, 1024]
    manager.provider._diagnostics.add("unexpected_exit")
    manager.provider.running = False
    assert manager.status()["runtime_diagnostics"]["codes"] == ["unexpected_exit"]
    stopped = manager.unload()["runtime_diagnostics"]
    assert stopped["codes"] == ["unexpected_exit", "gpu_compilation"]
    assert stopped["after_unload"]["free_bytes"] == 2048
    assert manager.unload()["runtime_diagnostics"] == stopped
    assert load() == {"phase": "started", "before_load": {"free_bytes": 1024, "device": "GPU"}, "codes": []}
    assert not readings


def test_failed_launch_and_missing_telemetry(tmp_path, monkeypatch):
    manager = InferenceManager(log_dir=tmp_path)
    model = tmp_path / "b.gguf"
    model.write_bytes(b"GGUF")

    def unavailable():
        raise OSError("unavailable")

    def fail(profile):
        raise RuntimeError("private launch detail")

    server = LocalServer(log_dir=tmp_path)
    monkeypatch.setattr(resources, "vram_status", unavailable)
    monkeypatch.setattr(manager, "_make_provider", lambda _: server)
    monkeypatch.setattr(server, "start", fail)
    with pytest.raises(RuntimeError, match="private launch detail"):
        manager.load(str(model), backend="llama_server")
    assert manager.status()["runtime_diagnostics"] == {
        "phase": "failed", "before_load": None, "codes": ["gpu_compilation"],
    }
