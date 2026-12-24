#!/usr/bin/env bash
# Install a user-level .desktop entry + icon for the Model Freedom checkout so
# the app starts from the application menu with a click (no terminal needed).
#
# The entry is named "Model Freedom (checkout)" with its own desktop-file id
# (model-freedom-checkout.desktop) so it never shadows an RPM-installed
# /usr/share/applications/model-freedom.desktop entry.
#
# Usage: scripts/install_desktop_entry.sh [--uninstall]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}"
APPS_DIR="$DATA_DIR/applications"
ICON_DIR="$DATA_DIR/icons/hicolor/scalable/apps"
DESKTOP_FILE="$APPS_DIR/model-freedom-checkout.desktop"
LEGACY_DESKTOP_FILE="$APPS_DIR/model-freedom.desktop"
ICON_FILE="$ICON_DIR/model-freedom.svg"
LAUNCHER="$ROOT/scripts/launch_desktop.sh"

# Desktop Entry spec: quoted Exec arguments escape \ " ` $ with a backslash,
# and literal % must be written %% so it is not interpreted as a field code.
escape_exec() {
  printf '%s' "$1" | sed -e 's/%/%%/g' -e 's/\\/\\\\/g' -e 's/"/\\"/g' -e 's/\$/\\$/g' -e 's/`/\\`/g'
}
# Desktop Entry string values escape backslashes.
escape_string() {
  printf '%s' "$1" | sed -e 's/\\/\\\\/g'
}

refresh_caches() {
  if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database -q "$APPS_DIR" 2>/dev/null || true
  fi
  if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    gtk-update-icon-cache -q -t "$DATA_DIR/icons/hicolor" 2>/dev/null || true
  fi
  if command -v kbuildsycoca6 >/dev/null 2>&1; then
    kbuildsycoca6 --noincremental >/dev/null 2>&1 || true
  elif command -v kbuildsycoca5 >/dev/null 2>&1; then
    kbuildsycoca5 --noincremental >/dev/null 2>&1 || true
  fi
}

if [[ "${1:-}" == "--uninstall" ]]; then
  rm -f "$DESKTOP_FILE" "$LEGACY_DESKTOP_FILE" "$ICON_FILE"
  refresh_caches
  echo "Removed Model Freedom checkout desktop entry."
  exit 0
fi

if [[ ! -f "$ROOT/frontend/public/icon.svg" ]]; then
  echo "Missing icon: $ROOT/frontend/public/icon.svg" >&2
  exit 1
fi
if [[ ! -x "$ROOT/backend/.venv/bin/python" ]]; then
  echo "Missing backend venv python: $ROOT/backend/.venv/bin/python" >&2
  echo "Create it first: python -m venv backend/.venv && backend/.venv/bin/python -m pip install -r requirements.txt" >&2
  exit 1
fi
chmod +x "$LAUNCHER" 2>/dev/null || true

mkdir -p "$APPS_DIR" "$ICON_DIR"
cp "$ROOT/frontend/public/icon.svg" "$ICON_FILE"
# Remove the older checkout entry (same id as the RPM one) so it cannot shadow
# an RPM-installed /usr/share/applications/model-freedom.desktop.
rm -f "$LEGACY_DESKTOP_FILE"

cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=Model Freedom (checkout)
Comment=Local-first desktop app for discovering, configuring, and running local LLMs
Exec="$(escape_exec "$LAUNCHER")"
Path=$(escape_string "$ROOT")
Icon=model-freedom
Terminal=false
Categories=Development;Science;
StartupNotify=true
StartupWMClass=model-freedom
EOF
chmod 0644 "$DESKTOP_FILE"

refresh_caches
echo "Installed: $DESKTOP_FILE"
echo "Icon:      $ICON_FILE"
echo "Launch \"Model Freedom (checkout)\" from the application menu (or run: $LAUNCHER)."
