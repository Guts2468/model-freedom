#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${MODEL_FREEDOM_PYTHON:-$ROOT/backend/.venv/bin/python}"
PYINSTALLER="${MODEL_FREEDOM_PYINSTALLER:-$ROOT/backend/.venv/bin/pyinstaller}"

if [[ ! -x "$PYTHON" ]]; then
  echo "Python interpreter not found: $PYTHON" >&2
  exit 1
fi

if [[ ! -x "$PYINSTALLER" ]]; then
  echo "PyInstaller not found: $PYINSTALLER" >&2
  echo "Install packaging extras with: $PYTHON -m pip install pyinstaller PySide6 platformdirs" >&2
  exit 1
fi

if [[ ! -f "$ROOT/frontend/public/icon.svg" ]]; then
  echo "Missing icon asset: $ROOT/frontend/public/icon.svg" >&2
  exit 1
fi

echo "==> Building frontend"
npm --prefix "$ROOT/frontend" run build

echo "==> Packaging desktop app with PyInstaller"
cd "$ROOT"
"$PYINSTALLER" --noconfirm --clean "$ROOT/desktop/model_freedom.spec"

ARTIFACT="$ROOT/dist/model-freedom/model-freedom"
if [[ ! -x "$ARTIFACT" ]]; then
  echo "Expected packaged artifact missing: $ARTIFACT" >&2
  exit 1
fi

echo "==> Built $ARTIFACT"
