import json
import re
import struct
from pathlib import Path
from typing import Any, Protocol


GGUF_MAGIC = b"GGUF"

GGUF_SCALAR_FORMATS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}

GGUF_ARRAY_ITEM_FORMATS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    8: None,  # STRING handled specially
    10: "<Q",
    11: "<q",
    12: "<d",
}

MAX_VALUE_BYTES = 64 * 1024 * 1024  # 64 MiB per value cap
MAX_GGUF_KV_COUNT = 4096
MAX_GGUF_ARRAY_ITEMS = 2_000_000  # Bound Python object expansion across the header.
MAX_GGUF_HEADER_BYTES = 64 * 1024 * 1024


class ModelStore(Protocol):
    def upsert_model(self, record: dict[str, Any]) -> None: ...


def detect_format(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix == ".gguf":
        return "gguf"
    if suffix == ".safetensors":
        return "safetensors"
    if suffix in {".bin", ".pt", ".pth", ".ckpt"}:
        return "pytorch"
    return None


def _read_c_string(handle: Any, remaining: int) -> str:
    if remaining < 8:
        raise ValueError("String length exceeds cap")
    length_data = handle.read(8)
    if len(length_data) != 8:
        raise ValueError("Truncated string length")
    length = struct.unpack("<Q", length_data)[0]
    remaining_after_length = remaining - 8
    if length > remaining_after_length or length > MAX_VALUE_BYTES:
        raise ValueError("String length exceeds cap")
    raw = handle.read(length)
    if len(raw) != length:
        raise ValueError("Truncated string value")
    return raw.rstrip(b"\x00").decode("utf-8", errors="replace")


def _read_gguf_value(handle: Any, value_type: int, remaining: int, array_budget: int) -> Any:
    if value_type == 8:
        return _read_c_string(handle, remaining)
    if value_type in GGUF_SCALAR_FORMATS:
        fmt = GGUF_SCALAR_FORMATS[value_type]
        size = struct.calcsize(fmt)
        if size > remaining or size > MAX_VALUE_BYTES:
            raise ValueError("Value exceeds remaining file")
        raw = handle.read(size)
        if len(raw) != size:
            raise ValueError("Truncated scalar value")
        return struct.unpack(fmt, raw)[0]
    if value_type == 9:
        # ARRAY: inner_type (uint32), count (uint64), then count items of inner_type
        if remaining < 12:
            raise ValueError("Truncated array header")
        inner_type_data = handle.read(4)
        if len(inner_type_data) != 4:
            raise ValueError("Truncated array inner type")
        inner_type = struct.unpack("<I", inner_type_data)[0]
        count_data = handle.read(8)
        if len(count_data) != 8:
            raise ValueError("Truncated array count")
        count = struct.unpack("<Q", count_data)[0]
        if count > array_budget:
            raise ValueError("Array count exceeds cap")
        if inner_type not in GGUF_ARRAY_ITEM_FORMATS:
            raise ValueError(f"Unsupported array item type {inner_type}")
        if inner_type == 8:
            if count * 8 > remaining - 12:
                raise ValueError("String array exceeds cap")
            items = []
            leftover = remaining - 12
            for _ in range(count):
                before = handle.tell()
                items.append(_read_c_string(handle, leftover))
                used = handle.tell() - before
                leftover -= used
                if leftover < 0:
                    raise ValueError("String array exceeds cap")
            return items
        fmt = GGUF_ARRAY_ITEM_FORMATS[inner_type]
        item_size = struct.calcsize(fmt)
        total = count * item_size
        if total > remaining - 12 or total > MAX_VALUE_BYTES:
            raise ValueError("Array data exceeds cap")
        raw = handle.read(total)
        if len(raw) != total:
            raise ValueError("Truncated array data")
        if count == 0:
            return []
        return list(struct.unpack("<" + str(count) + fmt[1:], raw))
    raise ValueError(f"Unsupported GGUF value type {value_type}")


def parse_gguf_metadata(path: Path) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    try:
        file_size = path.stat().st_size
        with path.open("rb") as handle:
            if handle.read(4) != GGUF_MAGIC:
                return metadata
            header_data = handle.read(20)
            if len(header_data) != 20:
                return metadata
            version, tensor_count, kv_count = struct.unpack("<IQQ", header_data)
            metadata["gguf_version"] = version
            metadata["tensor_count"] = tensor_count
            if kv_count > MAX_GGUF_KV_COUNT:
                raise ValueError("GGUF kv_count exceeds cap")
            header_limit = min(file_size, MAX_GGUF_HEADER_BYTES)
            array_budget = MAX_GGUF_ARRAY_ITEMS
            for _ in range(kv_count):
                if handle.tell() >= header_limit:
                    raise ValueError("GGUF header exceeds cap")
                remaining_header = header_limit - handle.tell()
                key = _read_c_string(handle, remaining_header)
                if header_limit - handle.tell() < 4:
                    raise ValueError("GGUF header exceeds cap")
                value_type_data = handle.read(4)
                if len(value_type_data) != 4:
                    raise ValueError("Truncated value type")
                value_type = struct.unpack("<I", value_type_data)[0]
                remaining = header_limit - handle.tell()
                value = _read_gguf_value(handle, value_type, remaining, array_budget)
                if isinstance(value, list):
                    array_budget -= len(value)
                metadata[key] = value
                if handle.tell() > header_limit:
                    raise ValueError("GGUF header exceeds cap")
    except (OSError, struct.error, UnicodeDecodeError, ValueError, MemoryError, OverflowError):
        return {}
    return metadata


def parse_safetensors_metadata(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as handle:
            raw_length = handle.read(8)
            if len(raw_length) != 8:
                return {}
            length = struct.unpack("<Q", raw_length)[0]
            if length > 64 * 1024 * 1024:
                return {}
            header = handle.read(length)
            payload = json.loads(header.decode("utf-8"))
            if not isinstance(payload, dict):
                return {}
            return payload
    except (OSError, struct.error, json.JSONDecodeError, UnicodeDecodeError):
        return {}


def _normalize_metadata(fmt: str, metadata: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(metadata)
    if fmt == "safetensors":
        inner = metadata.get("metadata")
        if isinstance(inner, dict):
            normalized.update({f"hf.{key}": value for key, value in inner.items()})
    architecture = (
        normalized.get("general.architecture")
        or normalized.get("hf.architecture")
        or normalized.get("architecture")
    )
    quantization = normalized.get("general.quantization_version") or normalized.get("quantization")
    context_length = (
        normalized.get("general.context_length")
        or normalized.get("llama.context_length")
        or normalized.get("max_position_embeddings")
    )
    if context_length is None:
        for key, value in normalized.items():
            if str(key).endswith(".context_length"):
                context_length = value
                break
    if architecture is not None:
        normalized["architecture"] = architecture
    if quantization is not None:
        normalized["quantization"] = quantization
    if context_length is not None:
        normalized["context_length"] = context_length
    return normalized


QUANT_PATTERN = (
    r"(?:UD-)?"
    r"(?:IQ\d(?:_[A-Z0-9]+)*|Q\d(?:_[A-Z0-9]+)*|F16|F32|BF16|FP16|FP32)"
)


def parse_quantization_from_name(filename: str) -> str | None:
    match = re.search(QUANT_PATTERN, Path(filename).stem, flags=re.IGNORECASE)
    if match is None:
        return None
    token = match.group(0)
    if token.upper().startswith("UD-"):
        return "UD-" + token[3:].upper()
    return token.upper()


def default_auto_model_dirs(database_path: str | Path) -> list[str]:
    from app.resources import managed_models_dir, repo_data_dir

    candidates = [
        managed_models_dir(database_path),
        Path.home() / ".cache" / "huggingface" / "hub",
        Path.home() / "models",
        repo_data_dir() / "models",
    ]
    unique: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        resolved = str(Path(candidate).expanduser().resolve())
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(resolved)
    return unique


def model_load_roots(scan_root_list: list[str], auto_model_dirs: list[str]) -> list[str]:
    roots: list[str] = []
    seen: set[str] = set()
    for item in [*scan_root_list, *auto_model_dirs]:
        if item in seen:
            continue
        seen.add(item)
        roots.append(item)
    return roots


def prepare_auto_discovery(store: Any, database_path: str | Path) -> list[str]:
    dirs = default_auto_model_dirs(database_path)
    setter = getattr(store, "set_setting", None)
    if callable(setter):
        setter("auto_model_dirs", dirs)
    hf_hub = str((Path.home() / ".cache" / "huggingface" / "hub").expanduser().resolve())
    for directory in dirs:
        gguf_only = Path(directory).resolve() == Path(hf_hub)
        scan_roots([directory], store, gguf_only=gguf_only)
    return dirs


def scan_roots(roots: list[str], store: ModelStore, gguf_only: bool = False) -> int:
    found = 0
    for root in roots:
        root_path = Path(root).expanduser()
        if not root_path.exists():
            continue
        for path in root_path.rglob("*"):
            try:
                if not path.is_file():
                    continue
                fmt = detect_format(path)
                if fmt is None:
                    continue
                if gguf_only and fmt != "gguf":
                    continue
                if ".no_exist" in path.parts:
                    continue
                lowered = path.name.lower()
                if gguf_only and (
                    lowered.startswith("mmproj")
                    or lowered.startswith("mtp-")
                    or "lora" in lowered
                ):
                    continue
                if path.name.endswith(".part"):
                    continue
                metadata: dict[str, Any] = {}
                if fmt == "gguf":
                    metadata = parse_gguf_metadata(path)
                    if not metadata:
                        continue
                elif fmt == "safetensors":
                    metadata = parse_safetensors_metadata(path)
                stat = path.stat()
                normalized = _normalize_metadata(fmt, metadata)
                filename_quant = parse_quantization_from_name(path.name)
                if filename_quant and not isinstance(normalized.get("quantization"), str):
                    normalized["quantization"] = filename_quant
                # HF hub cache stores models as snapshot symlinks into blobs/<sha>;
                # keep the snapshot path so the model shows its real filename.
                if gguf_only and path.is_symlink():
                    record_path = str(path.absolute())
                else:
                    record_path = str(path.resolve())
                store.upsert_model(
                    {
                        "path": record_path,
                        "name": path.name,
                        "format": fmt,
                        "size_bytes": stat.st_size,
                        "modified_at": stat.st_mtime,
                        "metadata": normalized,
                    }
                )
                found += 1
            except (OSError, PermissionError, ValueError, MemoryError, OverflowError, struct.error):
                continue
    return found
