from app.hub import classify_fit, parse_variants
from app.resources import parse_meminfo, parse_nvidia_smi_memory


MEMINFO = """
MemTotal:       16384000 kB
MemFree:         1024000 kB
MemAvailable:    4096000 kB
"""


def test_parse_meminfo_reads_total_and_available() -> None:
    parsed = parse_meminfo(MEMINFO)
    assert parsed["total_bytes"] == 16384000 * 1024
    assert parsed["available_bytes"] == 4096000 * 1024


def test_parse_nvidia_smi_memory_reads_name_and_mib() -> None:
    parsed = parse_nvidia_smi_memory("NVIDIA GeForce RTX 4090, 24564, 20110\n")
    assert parsed["available"] is True
    assert parsed["name"] == "NVIDIA GeForce RTX 4090"
    assert parsed["total_bytes"] == 24564 * 1024 * 1024
    assert parsed["free_bytes"] == 20110 * 1024 * 1024


def test_classify_fit_uses_free_vram() -> None:
    device = {
        "vram": {"available": True, "free_bytes": 8 * 1024 * 1024 * 1024, "total_bytes": 8 * 1024 * 1024 * 1024},
        "ram": {"available_bytes": 16 * 1024 * 1024 * 1024, "total_bytes": 16 * 1024 * 1024 * 1024},
    }
    assert classify_fit(2 * 1024 * 1024 * 1024, device) == "fits"
    assert classify_fit(6 * 1024 * 1024 * 1024, device) == "tight"
    assert classify_fit(9 * 1024 * 1024 * 1024, device) == "too-large"


def test_parse_variants_keeps_gguf_and_quantization() -> None:
    payload = {
        "siblings": [
            {"rfilename": "README.md", "size": 12},
            {"rfilename": "model-Q4_K_M.gguf", "size": 1000},
            {"rfilename": "model-UD-Q4_K_XL.gguf", "size": 2000},
        ]
    }
    device = {
        "vram": {"available": False, "free_bytes": None, "total_bytes": None},
        "ram": {"available_bytes": 10_000, "total_bytes": 10_000},
    }
    variants = parse_variants(payload, device)
    names = [item["filename"] for item in variants]
    assert names == ["model-Q4_K_M.gguf", "model-UD-Q4_K_XL.gguf"]
    assert variants[0]["quantization"] == "Q4_K_M"
    assert variants[1]["quantization"] == "UD-Q4_K_XL"
    assert variants[0]["fit"] == "fits"
