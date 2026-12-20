from pathlib import Path
from typing import Any


def is_within_roots(path: Path, roots: list[str]) -> bool:
    resolved = path.expanduser().resolve()
    for root in roots:
        root_path = Path(root).expanduser().resolve()
        if resolved == root_path or root_path in resolved.parents:
            return True
    return False


def ensure_within_roots(path: Path, roots: list[str]) -> Path:
    resolved = path.expanduser().resolve()
    if not is_within_roots(resolved, roots):
        raise ValueError("Path is outside configured roots")
    return resolved


def list_directory(path: Path, roots: list[str]) -> list[dict[str, Any]]:
    target = ensure_within_roots(path, roots)
    if not target.is_dir():
        raise ValueError("Path is not a directory")
    entries = []
    for entry in sorted(target.iterdir(), key=lambda item: item.name):
        try:
            stat = entry.stat()
        except OSError:
            continue
        entries.append(
            {
                "name": entry.name,
                "path": str(entry.resolve()),
                "is_dir": entry.is_dir(),
                "size_bytes": stat.st_size,
            }
        )
    return entries


def read_file(path: Path, roots: list[str], max_bytes: int = 2_000_000) -> str:
    target = ensure_within_roots(path, roots)
    if not target.is_file():
        raise ValueError("Path is not a file")
    data = target.read_bytes()
    if len(data) > max_bytes:
        raise ValueError("File exceeds the 2 MB read limit")
    return data.decode("utf-8", errors="replace")


def write_file(path: Path, content: str, roots: list[str]) -> dict[str, Any]:
    parent = ensure_within_roots(path.parent, roots)
    target = ensure_within_roots(path, roots)
    parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return {"path": str(target), "size_bytes": target.stat().st_size}
