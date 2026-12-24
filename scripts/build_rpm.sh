#!/usr/bin/env bash
# Build a Fedora RPM from the PyInstaller desktop bundle.
#
# Usage:
#   scripts/build_rpm.sh              # rebuild the bundle, then the RPM
#   scripts/build_rpm.sh --skip-build # reuse an existing dist/model-freedom
#
# Environment:
#   MODEL_FREEDOM_PYTHON       python used for the bundle (default backend/.venv/bin/python)
#   MODEL_FREEDOM_PYINSTALLER  pyinstaller binary (see scripts/build_desktop.sh)
#   MODEL_FREEDOM_RPM_TOPDIR   rpmbuild _topdir (default <repo>/build/rpmbuild, git-ignored)
#
# Output: dist/model-freedom-<version>-<release>.<arch>.rpm
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SPEC="$ROOT/desktop/model-freedom-rpm.spec"
BUNDLE="$ROOT/dist/model-freedom"
TOPDIR="${MODEL_FREEDOM_RPM_TOPDIR:-$ROOT/build/rpmbuild}"
SKIP_BUILD=0

usage() {
  echo "Usage: $0 [--skip-build]"
  echo "Builds the desktop bundle (unless --skip-build) and wraps it in an RPM."
}

for arg in "$@"; do
  case "$arg" in
    --skip-build) SKIP_BUILD=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $arg" >&2; usage >&2; exit 1 ;;
  esac
done

if ! command -v rpmbuild >/dev/null 2>&1; then
  echo "rpmbuild not found; install the rpm-build package." >&2
  exit 1
fi

if [[ ! -f "$SPEC" ]]; then
  echo "Spec file missing: $SPEC" >&2
  exit 1
fi

VERSION="$(sed -n 's/^version = "\([^"]*\)".*/\1/p' "$ROOT/pyproject.toml" | head -n1)"
if [[ -z "$VERSION" ]]; then
  echo "Could not read version from $ROOT/pyproject.toml" >&2
  exit 1
fi

ARCH="$(uname -m)"
if [[ "$ARCH" != "x86_64" ]]; then
  echo "Spec is ExclusiveArch x86_64; refusing to build on $ARCH." >&2
  exit 1
fi

if [[ "$SKIP_BUILD" -eq 0 || ! -x "$BUNDLE/model-freedom" ]]; then
  echo "==> Building desktop bundle"
  bash "$ROOT/scripts/build_desktop.sh"
fi

if [[ ! -x "$BUNDLE/model-freedom" ]]; then
  echo "Bundle artifact missing: $BUNDLE/model-freedom" >&2
  exit 1
fi
if [[ ! -f "$ROOT/frontend/public/icon.svg" ]]; then
  echo "Missing icon asset: $ROOT/frontend/public/icon.svg" >&2
  exit 1
fi

mkdir -p "$TOPDIR"/{BUILD,RPMS,SOURCES,SPECS,SRPMS}

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

echo "==> Staging bundle tarball"
cp -a "$BUNDLE" "$STAGE/app"
cp "$ROOT/desktop/model-freedom.desktop" "$STAGE/model-freedom.desktop"
# Installed as a named hicolor app icon so the .desktop Icon=model-freedom resolves.
cp "$ROOT/frontend/public/icon.svg" "$STAGE/model-freedom.svg"
tar -C "$STAGE" -czf "$TOPDIR/SOURCES/model-freedom-${VERSION}-bundle.tar.gz" \
  app model-freedom.desktop model-freedom.svg

echo "==> Building RPM with rpmbuild"
rpmbuild -bb \
  --define "_topdir $TOPDIR" \
  --define "mf_version $VERSION" \
  "$SPEC"

RPM="$(find "$TOPDIR/RPMS" -name "model-freedom-${VERSION}-*.rpm" -printf '%T@ %p\n' \
  | sort -nr | head -n1 | cut -d' ' -f2-)"
if [[ -z "$RPM" || ! -f "$RPM" ]]; then
  echo "rpmbuild finished but no RPM was found under $TOPDIR/RPMS" >&2
  exit 1
fi

cp "$RPM" "$ROOT/dist/"
echo "==> Built $ROOT/dist/$(basename "$RPM")"
