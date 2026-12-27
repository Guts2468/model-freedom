from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from app.inference import InferenceManager
from app.providers.llama_server import LlamaServerProvider


class _FakeProcess:
    def __init__(self) -> None:
        self.pid = 4242
        self.terminated = False

    def poll(self) -> int | None:
        return 0 if self.terminated else None

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        return 0


class _FakeResponse:
    def __init__(self, payload: Any) -> None:
        self.status_code = 200
        self._payload = payload

    def json(self) -> Any:
        return self._payload

    def raise_for_status(self) -> None:
        return None


class _FakeHttp:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, Any]] = []
        self.adapters: list[dict[str, Any]] = []

    def get(self, url: str, timeout: float = 5.0) -> _FakeResponse:
        if url.endswith("/health"):
            return _FakeResponse({"status": "ok"})
        if url.endswith("/lora-adapters"):
            return _FakeResponse(self.adapters)
        raise AssertionError(url)

    def post(self, url: str, json: Any = None, timeout: float = 5.0) -> _FakeResponse:
        self.calls.append(("POST", url, json))
        if url.endswith("/lora-adapters"):
            self.adapters = json
            return _FakeResponse({"success": True})
        raise AssertionError(url)


class _ProfileProvider:
    def __init__(self) -> None:
        self.profiles: list[dict[str, Any]] = []
        self.stopped = False

    def start(self, profile: dict[str, Any]) -> None:
        self.profiles.append(profile)

    def stop(self) -> None:
        self.stopped = True

    def health(self) -> dict[str, Any]:
        return {"ok": not self.stopped, "port": 18081}


def _write_gguf(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    path.write_bytes(b"gguf")
    return path


@pytest.mark.parametrize(
    ("field", "new_value"),
    [("id", "adapter-two"), ("name", "Renamed Adapter")],
)
def test_adapter_identity_change_does_not_reuse_stale_mapping(
    field: str, new_value: str, tmp_path: Path
) -> None:
    model = _write_gguf(tmp_path, "base.gguf")
    adapter = _write_gguf(tmp_path, "adapter.gguf")
    providers: list[_ProfileProvider] = []

    def make_provider(backend: Any) -> _ProfileProvider:
        provider = _ProfileProvider()
        providers.append(provider)
        return provider

    manager = InferenceManager(log_dir=tmp_path)
    manager._make_provider = make_provider  # type: ignore[method-assign]

    original = {"id": "adapter-one", "name": "Original", "path": str(adapter), "scale": 0.5}
    manager.load(str(model), {}, [original], backend="llama_server", port=18081)
    first = providers[0]

    # Identical profile still reuses the running provider.
    manager.load(str(model), {}, [dict(original)], backend="llama_server", port=18081)
    assert len(providers) == 1
    assert manager.provider is first

    changed = dict(original)
    changed[field] = new_value
    manager.load(str(model), {}, [changed], backend="llama_server", port=18081)

    assert len(providers) == 2
    assert first.stopped is True
    assert manager.provider is providers[1]
    assert providers[1].profiles[0]["adapter_slots"][0][field] == new_value


def test_llama_server_rejects_comma_in_adapter_path_before_launch(tmp_path: Path) -> None:
    model = _write_gguf(tmp_path, "base.gguf")
    adapter = _write_gguf(tmp_path, "adapter,v1.gguf")
    launched: list[list[str]] = []
    http = _FakeHttp()
    provider = LlamaServerProvider(
        binary="llama-server",
        runner=lambda command, log_path: launched.append(command) or _FakeProcess(),
        http=http,
        log_dir=tmp_path / "logs",
        port_checker=lambda host, port: True,
    )

    with pytest.raises(RuntimeError, match="comma"):
        provider.start(
            {
                "base_model": str(model),
                "adapter_slots": [
                    {"id": "one", "path": str(adapter), "scale": 0.5},
                ],
                "port": 18081,
                "parameters": {},
            }
        )

    assert launched == []


def test_comma_adapter_load_fails_before_replacing_active_model(tmp_path: Path) -> None:
    model = _write_gguf(tmp_path, "base.gguf")
    replacement = _write_gguf(tmp_path, "replacement.gguf")
    adapter = _write_gguf(tmp_path, "adapter,v1.gguf")
    providers: list[_ProfileProvider] = []

    def make_provider(backend: Any) -> _ProfileProvider:
        provider = _ProfileProvider()
        providers.append(provider)
        return provider

    manager = InferenceManager(log_dir=tmp_path)
    manager._make_provider = make_provider  # type: ignore[method-assign]
    manager.load(str(model), {}, [], backend="llama_server", port=18081)
    first = providers[0]

    with pytest.raises(RuntimeError, match="comma"):
        manager.load(
            str(replacement),
            {},
            [{"id": "one", "path": str(adapter), "scale": 0.5}],
            backend="llama_server",
            port=18081,
        )

    assert manager.provider is first
    assert first.stopped is False
    assert manager.model_path == str(model.resolve())

def test_missing_adapter_load_fails_before_replacing_active_model(tmp_path: Path) -> None:
    model = _write_gguf(tmp_path, "base.gguf")
    replacement = _write_gguf(tmp_path, "replacement.gguf")
    providers: list[_ProfileProvider] = []

    def make_provider(backend: Any) -> _ProfileProvider:
        provider = _ProfileProvider()
        providers.append(provider)
        return provider

    manager = InferenceManager(log_dir=tmp_path)
    manager._make_provider = make_provider  # type: ignore[method-assign]
    manager.load(str(model), {}, [], backend="llama_server", port=18081)
    first = providers[0]

    with pytest.raises(FileNotFoundError, match="not found"):
        manager.load(
            str(replacement),
            {},
            [{"id": "one", "path": str(tmp_path / "missing.gguf"), "scale": 0.5}],
            backend="llama_server",
            port=18081,
        )

    assert manager.provider is first
    assert first.stopped is False


@pytest.mark.skipif(os.name != "posix", reason="POSIX FIFOs")
def test_nonregular_adapter_load_fails_before_replacing_active_model(tmp_path: Path) -> None:
    import stat

    model = _write_gguf(tmp_path, "base.gguf")
    replacement = _write_gguf(tmp_path, "replacement.gguf")
    fifo = tmp_path / "adapter.fifo"
    os.mkfifo(fifo)
    providers: list[_ProfileProvider] = []

    def make_provider(backend: Any) -> _ProfileProvider:
        provider = _ProfileProvider()
        providers.append(provider)
        return provider

    manager = InferenceManager(log_dir=tmp_path)
    manager._make_provider = make_provider  # type: ignore[method-assign]
    manager.load(str(model), {}, [], backend="llama_server", port=18081)
    first = providers[0]

    with pytest.raises(RuntimeError, match="regular file"):
        manager.load(
            str(replacement),
            {},
            [{"id": "one", "path": str(fifo), "scale": 0.5}],
            backend="llama_server",
            port=18081,
        )

    assert manager.provider is first
    assert first.stopped is False

@pytest.mark.skipif(os.name != "posix", reason="POSIX symlinks")
def test_symlink_to_regular_adapter_is_allowed(tmp_path: Path) -> None:
    model = _write_gguf(tmp_path, "base.gguf")
    real = _write_gguf(tmp_path, "real-adapter.gguf")
    link = tmp_path / "adapter-link.gguf"
    link.symlink_to(real)
    providers: list[_ProfileProvider] = []

    def make_provider(backend: Any) -> _ProfileProvider:
        provider = _ProfileProvider()
        providers.append(provider)
        return provider

    manager = InferenceManager(log_dir=tmp_path)
    manager._make_provider = make_provider  # type: ignore[method-assign]
    manager.load(
        str(model),
        {},
        [{"id": "one", "path": str(link), "scale": 0.5}],
        backend="llama_server",
        port=18081,
    )
    assert providers[0].profiles[0]["adapter_slots"][0]["path"] == str(link)
