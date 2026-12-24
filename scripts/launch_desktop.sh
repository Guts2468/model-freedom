#!/usr/bin/env bash
# Launch the Model Freedom desktop app from a checkout (used by the desktop entry).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
exec "$ROOT/backend/.venv/bin/python" "$ROOT/desktop/model_freedom_desktop.py" "$@"
