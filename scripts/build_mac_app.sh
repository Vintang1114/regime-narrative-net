#!/bin/bash
# Build "Regime Dashboard.app": a native window around the Streamlit dashboard,
# with its own Dock icon and no Terminal window. Run via: make mac-app [DEST=dir]
#   DEST              where to put the .app (default: ~/Applications)
#   VENV              the repo's virtualenv (default: <repo>/.venv)
#   REGIME_SKIP_PIP=1 skip installing pywebview (used by the tests)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
DEST="${DEST:-$HOME/Applications}"
VENV="${VENV:-$REPO/.venv}"
APP="$DEST/Regime Dashboard.app"
TEMPLATES="$HERE/mac-app"

if [ "$(uname -s)" != "Darwin" ]; then
    echo "make mac-app only works on macOS." >&2
    exit 1
fi

if [ ! -x "$VENV/bin/python" ]; then
    echo "No virtualenv at $VENV; run 'make install' first." >&2
    /usr/bin/osascript -e 'display dialog "The dashboard is not set up yet. Run: make install" with title "Regime Dashboard" buttons {"OK"} default button 1 with icon caution' >/dev/null 2>&1 || true
    exit 1
fi

if [ "${REGIME_SKIP_PIP:-0}" != "1" ]; then
    echo "Installing pywebview into $VENV ..."
    "$VENV/bin/pip" install -q "pywebview>=5"
fi

mkdir -p "$DEST"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

cp "$TEMPLATES/Info.plist" "$APP/Contents/Info.plist"
/usr/bin/plutil -lint -s "$APP/Contents/Info.plist"

# Bake absolute paths in here; the committed template has only placeholders.
# Escape sed replacement specials (\ & |) in the paths.
esc() { printf '%s' "$1" | sed -e 's/[\\&|]/\\&/g'; }
sed -e "s|@@REGIME_NET_HOME@@|$(esc "$REPO")|g" \
    -e "s|@@REGIME_NET_PYTHON@@|$(esc "$VENV/bin/python")|g" \
    "$TEMPLATES/RegimeDashboard" > "$APP/Contents/MacOS/RegimeDashboard"
chmod +x "$APP/Contents/MacOS/RegimeDashboard"

# Icon: draw a 1024px PNG with Pillow, scale it with sips, pack it with iconutil.
WORK="$(mktemp -d "${TMPDIR:-/tmp}/regime-icon.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
"$VENV/bin/python" "$HERE/make_icon.py" "$WORK/icon_1024.png"
SET="$WORK/AppIcon.iconset"
mkdir -p "$SET"
for size in 16 32 128 256 512; do
    double=$((size * 2))
    /usr/bin/sips -z "$size" "$size" "$WORK/icon_1024.png" --out "$SET/icon_${size}x${size}.png" >/dev/null
    /usr/bin/sips -z "$double" "$double" "$WORK/icon_1024.png" --out "$SET/icon_${size}x${size}@2x.png" >/dev/null
done
/usr/bin/iconutil -c icns "$SET" -o "$APP/Contents/Resources/AppIcon.icns"

# Make Finder and the Dock notice the new bundle and its icon.
touch "$APP"
LSREGISTER="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
if [ -x "$LSREGISTER" ]; then
    "$LSREGISTER" -f "$APP" >/dev/null 2>&1 || true
fi

echo "Built: $APP"
echo "Open it from Finder (or: open \"$APP\"). To pin it, drag the .app from Finder into the Dock."
