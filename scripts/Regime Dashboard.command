#!/bin/bash
# Double-click to open the Regime dashboard in your browser (macOS).
# Install a copy on your Desktop with: make launcher
# Close this window or press Ctrl-C to stop the dashboard.

PORT="${REGIME_PORT:-8501}"
URL="http://localhost:${PORT}"
BAKED="@@REGIME_NET_HOME@@"   # filled in by `make launcher`

# Find the repo: an explicit REGIME_NET_HOME, the baked-in path, or this script's folder.
if [ -n "${REGIME_NET_HOME:-}" ]; then
    REPO="$REGIME_NET_HOME"
elif [ -f "$BAKED/pyproject.toml" ]; then
    REPO="$BAKED"
else
    REPO="$(cd "$(dirname "$0")/.." && pwd)"
fi

pause() {
    echo
    read -n 1 -s -r -p "Press any key to close this window."
    echo
}

if ! cd "$REPO" 2>/dev/null || [ ! -f src/regime_net/app.py ]; then
    echo "Could not find the regime-narrative-net folder (looked in: $REPO)."
    echo "Run 'make launcher' again from inside the repo."
    pause
    exit 1
fi

if [ ! -x .venv/bin/python ]; then
    echo "The dashboard is not set up yet."
    echo "Open Terminal, go to $REPO and run:  make install"
    pause
    exit 1
fi

is_up() {
    curl -s -o /dev/null --max-time 1 "${URL}/_stcore/health"
}

if is_up; then
    echo "The dashboard is already running. Opening $URL"
    open "$URL"
    exit 0
fi

echo "Starting the dashboard (this window keeps it running; close it to stop)..."
.venv/bin/python -m streamlit run src/regime_net/app.py \
    --server.headless true --server.address 127.0.0.1 --server.port "$PORT" &
PID=$!

stop() {
    kill "$PID" 2>/dev/null
    wait "$PID" 2>/dev/null
    exit 0
}
trap stop INT TERM HUP

tries=0
while [ "$tries" -lt 40 ]; do        # about 20 seconds
    if is_up; then
        echo "Opening $URL"
        open "$URL"
        break
    fi
    if ! kill -0 "$PID" 2>/dev/null; then
        echo "The dashboard stopped before it was ready; see the messages above."
        pause
        exit 1
    fi
    sleep 0.5
    tries=$((tries + 1))
done
if [ "$tries" -ge 40 ]; then
    echo "Still starting after 20 seconds; open $URL yourself once it is ready."
fi

wait "$PID"
