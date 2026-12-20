import json
import struct
from pathlib import Path

from app.discovery import detect_format, parse_gguf_metadata, parse_safetensors_metadata, scan_roots


GGUF_MAGIC = b"GGUF"


def write_gguf(path: Path, key: str, value: str) -> None:
    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<I", 3)
    header += struct.pack("<Q", 1)
    header += struct.pack("<Q", 1)
    header += struct.pack("<Q", len(key) + 1) + key.encode() + b"\x00"
    header += struct.pack("<I", 8)
    header += struct.pack("<Q", len(value) + 1) + value.encode() + b"\x00"
    path.write_bytes(header)


def test_detect_format_classifies_supported_model_files() -> None:
    assert detect_format(Path("tiny.gguf")) == "gguf"
    assert detect_format(Path("model.safetensors")) == "safetensors"
    assert detect_format(Path("pytorch_model.bin")) == "pytorch"
    assert detect_format(Path("notes.txt")) is None


def test_parse_gguf_metadata_reads_string_value(tmp_path: Path) -> None:
    path = tmp_path / "tiny.gguf"
    write_gguf(path, "general.architecture", "llama")

    metadata = parse_gguf_metadata(path)

    assert metadata["general.architecture"] == "llama"


def test_parse_safetensors_metadata_reads_json_header(tmp_path: Path) -> None:
    path = tmp_path / "model.safetensors"
    payload = {"format": "pt", "metadata": {"architecture": "llama"}}
    encoded = json.dumps(payload).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"weights")

    metadata = parse_safetensors_metadata(path)

    assert metadata["metadata"]["architecture"] == "llama"


def test_scan_roots_upserts_models_without_duplicates(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    write_gguf(models_dir / "tiny.gguf", "general.architecture", "llama")

    class MemoryStore:
        def __init__(self) -> None:
            self.rows: dict[str, dict] = {}

        def upsert_model(self, record: dict) -> None:
            self.rows[record["path"]] = record

    store = MemoryStore()
    first = scan_roots([str(models_dir)], store)
    second = scan_roots([str(models_dir)], store)

    assert first == 1
    assert second == 1
    assert len(store.rows) == 1
    record = next(iter(store.rows.values()))
    assert record["format"] == "gguf"
    assert record["metadata"]["general.architecture"] == "llama"

def write_gguf_array(path: Path, key: str, items: list) -> None:
    """Write a spec-correct GGUF with an ARRAY value.
    ARRAY layout: uint32 value_type=9, uint32 inner_type, uint64 count, then count items.
    """
    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<I", 3)
    header += struct.pack("<Q", 1)
    header += struct.pack("<Q", 1)
    header += struct.pack("<Q", len(key) + 1) + key.encode() + b"\x00"
    header += struct.pack("<I", 9)  # ARRAY
    header += struct.pack("<I", 4)  # inner type INT32
    header += struct.pack("<Q", len(items))
    for item in items:
        header += struct.pack("<i", item)
    path.write_bytes(header)


def test_parse_gguf_metadata_reads_array_of_int32(tmp_path: Path) -> None:
    path = tmp_path / "array.gguf"
    write_gguf_array(path, "lfm2.attention.head_count_kv", [30, 31, 32])

    metadata = parse_gguf_metadata(path)

    assert metadata["lfm2.attention.head_count_kv"] == [30, 31, 32]

def write_hostile_gguf(path: Path) -> None:
    """Write a GGUF with a hostile ARRAY whose claimed count is huge."""
    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<I", 3)
    header += struct.pack("<Q", 1)
    header += struct.pack("<Q", 1)
    key = "hostile.array"
    header += struct.pack("<Q", len(key) + 1) + key.encode() + b"\x00"
    header += struct.pack("<I", 9)  # ARRAY
    header += struct.pack("<I", 4)  # inner type INT32
    header += struct.pack("<Q", 2**40)  # hostile huge count
    header += struct.pack("<i", 1)
    path.write_bytes(header)


def test_scan_handles_huge_array_count_gracefully(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    good_file = models_dir / "safe_model.gguf"
    bad_file = models_dir / "bad_model.gguf"
    write_gguf(good_file, "general.architecture", "llama")
    write_hostile_gguf(models_dir / "bad_model.gguf")

    class MemoryStore:
        def __init__(self) -> None:
            self.rows: dict[str, dict] = {}

        def upsert_model(self, record: dict) -> None:
            self.rows[record["path"]] = record

    store = MemoryStore()
    found = scan_roots([str(models_dir)], store)

    # hostile file skipped without raising; good file still indexed
    assert found >= 1
    safe_names = [Path(p).name for p in store.rows]
    assert "bad_model.gguf" not in safe_names
    assert "safe_model.gguf" in safe_names

def write_gguf_string_array(path: Path, key: str, items: list[str]) -> None:
    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<I", 3)
    header += struct.pack("<Q", 1)
    header += struct.pack("<Q", 1)
    header += struct.pack("<Q", len(key) + 1) + key.encode() + b"\x00"
    header += struct.pack("<I", 9)
    header += struct.pack("<I", 8)
    header += struct.pack("<Q", len(items))
    for item in items:
        encoded = item.encode() + b"\x00"
        header += struct.pack("<Q", len(encoded)) + encoded
    path.write_bytes(header)


def test_parse_gguf_metadata_reads_array_of_strings(tmp_path: Path) -> None:
    path = tmp_path / "tokens.gguf"
    write_gguf_string_array(path, "tokenizer.ggml.tokens", ["<s>", "hello"])

    metadata = parse_gguf_metadata(path)

    assert metadata["tokenizer.ggml.tokens"] == ["<s>", "hello"]

