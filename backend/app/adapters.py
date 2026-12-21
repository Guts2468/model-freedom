from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.providers.base import AdapterFormat, AdapterRole, ServingBackend


CONVERT_CANDIDATES = [
    Path(os.getenv("MODEL_FREEDOM_CONVERT_LORA", "")),
    Path.home() / ".unsloth" / "llama.cpp" / "convert_lora_to_gguf.py",
    Path("/usr/local/share/llama.cpp/convert_lora_to_gguf.py"),
]


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_dir():
        files = sorted(item for item in path.rglob("*") if item.is_file())
        for item in files:
            digest.update(item.name.encode("utf-8"))
            digest.update(item.read_bytes())
        return digest.hexdigest()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect_format(path: Path) -> AdapterFormat:
    if path.is_file() and path.suffix.lower() == ".gguf":
        return AdapterFormat.gguf
    if path.is_dir() and (path / "adapter_config.json").is_file():
        return AdapterFormat.peft_safetensors
    raise ValueError("Adapter path must be a GGUF file or a PEFT directory")


def read_peft_rank(path: Path) -> int | None:
    config_path = path / "adapter_config.json"
    if not config_path.is_file():
        return None
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    rank = payload.get("r")
    return int(rank) if rank is not None else None


def find_convert_script() -> Path:
    for candidate in CONVERT_CANDIDATES:
        if candidate and candidate.is_file():
            return candidate
    raise FileNotFoundError("convert_lora_to_gguf.py was not found; set MODEL_FREEDOM_CONVERT_LORA")


def run_convert(command: list[str]) -> None:
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or "conversion failed"
        raise RuntimeError(detail)


def build_convert_command(peft_dir: Path, base_config_dir: Path, outfile: Path) -> list[str]:
    if not base_config_dir.is_dir() or not (base_config_dir / "config.json").is_file():
        raise ValueError("A local base config directory with config.json is required")
    script = find_convert_script()
    return [
        sys.executable,
        str(script),
        str(peft_dir),
        "--base",
        str(base_config_dir),
        "--outfile",
        str(outfile),
        "--outtype",
        "f16",
    ]


def validate_adapter_for_backend(
    adapter: dict[str, Any],
    backend: str,
    base_model: str | None = None,
) -> None:
    adapter_format = AdapterFormat(adapter["format"])
    serving_backend = ServingBackend(backend)
    if serving_backend in {ServingBackend.llama_server, ServingBackend.llama_cpp_inprocess}:
        if adapter_format != AdapterFormat.gguf:
            raise ValueError("llama.cpp backends require GGUF adapters")
    elif serving_backend == ServingBackend.vllm_http:
        if adapter_format != AdapterFormat.peft_safetensors:
            raise ValueError("vLLM requires PEFT safetensors adapters")
    else:
        raise ValueError(f"Unsupported backend: {backend}")
    adapter_base = str(adapter.get("base_model") or "")
    if base_model and adapter_base and adapter_base not in base_model and base_model not in adapter_base:
        raise ValueError("Adapter base model does not match the selected base model")


def normalize_role(role: str | None) -> str:
    value = (role or AdapterRole.general.value).strip().lower()
    return AdapterRole(value).value


def inventory_record(
    *,
    name: str,
    path: Path,
    role: str,
    base_model: str,
    adapter_format: AdapterFormat,
    scale: float = 1.0,
) -> dict[str, Any]:
    rank = read_peft_rank(path) if adapter_format == AdapterFormat.peft_safetensors else None
    return {
        "name": name,
        "path": str(path),
        "role": normalize_role(role),
        "base_model": base_model,
        "format": adapter_format.value,
        "rank": rank,
        "scale": scale,
        "hash": sha256_path(path),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
