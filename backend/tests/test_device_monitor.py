from __future__ import annotations

import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app import resources
from app.main import create_app
from app.resources import (
    device_status,
    gpu_status,
    parse_nvidia_smi_memory,
    vram_status,
)

MIB = 1024 * 1024
RAM = {"total_bytes": 16 * 1024 * MIB, "available_bytes": 8 * 1024 * MIB}
SAMPLE_VRAM = {
    "available": True,
    "name": "Synthetic GPU",
    "total_bytes": 1024 * MIB,
    "free_bytes": 256 * MIB,
    "detail": "Synthetic GPU",
}
SAMPLE_DEVICE = {
    "ram": RAM,
    "vram": SAMPLE_VRAM,
    "gpu": {
        "available": True,
        "name": "Synthetic GPU",
        "detail": "Synthetic GPU",
        "memory_total_bytes": 1024 * MIB,
        "memory_free_bytes": 256 * MIB,
    },
}


def install_probe(monkeypatch: pytest.MonkeyPatch, results: list[Any]) -> list[list[str]]:
    calls: list[list[str]] = []

    def fake_check_output(cmd: list[str], **kwargs: Any) -> str:
        calls.append(list(cmd))
        result = results[min(len(calls) - 1, len(results) - 1)]
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(
        "app.resources.shutil.which",
        lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None,
    )
    monkeypatch.setattr("app.resources.subprocess.check_output", fake_check_output)
    monkeypatch.setattr("app.resources.ram_status", lambda: dict(RAM))
    return calls


def make_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr("app.resources.ram_status", lambda: dict(RAM))
    return TestClient(create_app(tmp_path / "model-freedom.db", serve_frontend=False))


def test_parse_zero_free_is_valid() -> None:
    parsed = parse_nvidia_smi_memory("GPU A, 1024, 0\n")
    assert parsed["available"] is True
    assert parsed["total_bytes"] == 1024 * MIB
    assert parsed["free_bytes"] == 0


@pytest.mark.parametrize("bad", ["-1", "1e308", "nan", "inf", "-inf", "not-a-number", ""])
def test_parse_invalid_memory_becomes_unknown(bad: str) -> None:
    parsed = parse_nvidia_smi_memory(f"GPU A, 1024, {bad}\n")
    assert parsed["free_bytes"] is None
    assert parsed["total_bytes"] == 1024 * MIB


def test_parse_over_total_free_becomes_unknown() -> None:
    parsed = parse_nvidia_smi_memory("GPU A, 1024, 2048\n")
    assert parsed["total_bytes"] == 1024 * MIB
    assert parsed["free_bytes"] is None


@pytest.mark.parametrize("raw", ["", "\n\n", "garbage", "GPU A, 1024"])
def test_parse_malformed_or_missing_rows_become_unavailable(raw: str) -> None:
    parsed = parse_nvidia_smi_memory(raw)
    assert parsed["available"] is False
    assert parsed["name"] is None
    assert parsed["total_bytes"] is None
    assert parsed["free_bytes"] is None


def test_parse_missing_values_keep_gpu_but_unknown_memory() -> None:
    parsed = parse_nvidia_smi_memory("GPU A, [N/A], [N/A]\n")
    assert parsed["available"] is True
    assert parsed["name"] == "GPU A"
    assert parsed["total_bytes"] is None
    assert parsed["free_bytes"] is None


def test_parse_uses_first_gpu_without_summing() -> None:
    parsed = parse_nvidia_smi_memory("GPU A, 1024, 512\nGPU B, 4096, 4096\n")
    assert parsed["name"] == "GPU A"
    assert parsed["total_bytes"] == 1024 * MIB
    assert parsed["free_bytes"] == 512 * MIB


def test_probe_timeout_becomes_unknown_without_raising(monkeypatch: pytest.MonkeyPatch) -> None:
    install_probe(monkeypatch, [subprocess.TimeoutExpired(["nvidia-smi"], 2)])
    vram = vram_status()
    assert vram["available"] is False
    assert vram["total_bytes"] is None
    assert vram["free_bytes"] is None
    assert "timed out" in vram["detail"].lower()


def test_device_status_uses_one_probe_for_vram_and_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = install_probe(monkeypatch, ["GPU A, 1024, 256\n"])
    device = device_status()
    assert len(calls) == 1
    assert device["vram"]["free_bytes"] == 256 * MIB
    assert device["gpu"]["memory_free_bytes"] == 256 * MIB
    assert device["gpu"]["name"] == "GPU A"


def test_gpu_status_is_backward_compatible_and_probes_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = install_probe(monkeypatch, ["GPU A, 1024, 256\n"])
    gpu = gpu_status()
    assert len(calls) == 1
    assert gpu == {
        "available": True,
        "name": "GPU A",
        "detail": "GPU A",
        "memory_total_bytes": 1024 * MIB,
        "memory_free_bytes": 256 * MIB,
    }


def test_vram_status_is_never_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = install_probe(monkeypatch, ["GPU A, 1024, 256\n"])
    assert vram_status()["available"] is True
    assert vram_status()["available"] is True
    assert len(calls) == 2


def test_health_uses_one_fresh_probe_per_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = install_probe(monkeypatch, ["GPU A, 1024, 256\n"])
    client = make_client(tmp_path, monkeypatch)
    first = client.get("/api/health").json()
    second = client.get("/api/health").json()
    assert len(calls) == 2
    for payload in (first, second):
        assert payload["status"] == "ok"
        assert payload["gpu"]["memory_free_bytes"] == 256 * MIB
        assert payload["vram"]["free_bytes"] == 256 * MIB


def test_device_api_schema_unknowns_and_drm_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [200.0]
    monkeypatch.setattr("app.resources._monotonic", lambda: now[0])
    install_probe(monkeypatch, ["GPU A, 1024, -5\n"])
    client = make_client(tmp_path, monkeypatch)
    payload = client.get("/api/device").json()
    assert set(payload) == {"ram", "vram", "gpu"}
    assert set(payload["ram"]) == {"total_bytes", "available_bytes"}
    assert set(payload["vram"]) == {"available", "name", "total_bytes", "free_bytes", "detail"}
    assert payload["vram"]["available"] is True
    assert payload["vram"]["free_bytes"] is None
    assert payload["gpu"]["memory_free_bytes"] is None

    monkeypatch.setattr("app.resources.shutil.which", lambda name: None)
    monkeypatch.setattr("app.resources._drm_present", lambda: True)
    now[0] = 202.0
    drm_device = client.get("/api/device").json()
    assert drm_device["vram"]["available"] is False
    assert drm_device["vram"]["free_bytes"] is None
    assert drm_device["gpu"]["available"] is True
    assert drm_device["gpu"]["name"] == "DRM GPU"
    assert drm_device["gpu"]["memory_total_bytes"] is None
    assert drm_device["gpu"]["memory_free_bytes"] is None


def test_device_cache_hit_ttl_expiry_and_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    monkeypatch.setattr("app.resources._monotonic", lambda: now[0])
    calls = install_probe(
        monkeypatch,
        [
            subprocess.TimeoutExpired(["nvidia-smi"], 2),
            "GPU A, 1024, 512\n",
        ],
    )
    client = make_client(tmp_path, monkeypatch)

    first = client.get("/api/device").json()
    assert first["vram"]["available"] is False
    assert len(calls) == 1

    now[0] = 100.5
    second = client.get("/api/device").json()
    assert second["vram"]["available"] is False
    assert len(calls) == 1

    now[0] = 101.0
    third = client.get("/api/device").json()
    assert third["vram"]["available"] is True
    assert third["vram"]["free_bytes"] == 512 * MIB
    assert third["gpu"]["memory_free_bytes"] == 512 * MIB
    assert len(calls) == 2

    health = client.get("/api/health").json()
    assert health["vram"]["free_bytes"] == 512 * MIB
    assert len(calls) == 3


def test_device_cache_is_single_flight_for_concurrent_callers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = threading.Event()
    release = threading.Event()
    calls = 0
    calls_lock = threading.Lock()

    def slow_device() -> dict[str, Any]:
        nonlocal calls
        with calls_lock:
            calls += 1
        started.set()
        assert release.wait(5)
        return SAMPLE_DEVICE

    monkeypatch.setattr("app.routers.core.device_status", slow_device)
    client = make_client(tmp_path, monkeypatch)

    def fetch() -> dict[str, Any]:
        return TestClient(client.app).get("/api/device").json()

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(fetch) for _ in range(6)]
        assert started.wait(5)
        time.sleep(0.1)
        release.set()
        results = [future.result(timeout=5) for future in futures]

    assert calls == 1
    assert all(result == SAMPLE_DEVICE for result in results)


def test_device_cache_is_app_scoped_and_isolated_from_health(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = install_probe(monkeypatch, ["GPU A, 1024, 256\n"])
    first_client = make_client(tmp_path / "one", monkeypatch)
    second_client = make_client(tmp_path / "two", monkeypatch)

    first_client.get("/api/device")
    first_client.get("/api/device")
    assert len(calls) == 1
    second_client.get("/api/device")
    assert len(calls) == 2


def test_invalid_ram_readings(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resources.parse_meminfo("MemTotal: 0 kB")["total_bytes"] is None
    assert resources.parse_meminfo("MemAvailable: 5 invalid")["available_bytes"] is None
    monkeypatch.setattr(Path, "is_file", lambda self: False)
    for pages in (-1, 11, 0):
        values = {"SC_PAGE_SIZE": 4096, "SC_PHYS_PAGES": 10, "SC_AVPHYS_PAGES": pages}
        monkeypatch.setattr(resources.os, "sysconf", values.__getitem__, raising=False)
        assert resources.ram_status() == {
            "total_bytes": 40960, "available_bytes": 0 if pages == 0 else None,
        }
