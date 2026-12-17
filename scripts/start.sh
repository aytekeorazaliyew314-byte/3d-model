#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${PORT:-7860}"
USE_TUNNEL="${USE_TUNNEL:-1}"
LOG_FILE="/tmp/3d_studio_server.log"

cd "${REPO_ROOT}"

export ATTN_BACKEND="${ATTN_BACKEND:-xformers}"
export SPCONV_ALGO="${SPCONV_ALGO:-native}"

uvicorn app.server:app --host 0.0.0.0 --port "${PORT}" --no-access-log > "${LOG_FILE}" 2>&1 &
SERVER_PID=$!

cleanup() {
  kill "${SERVER_PID}" 2>/dev/null || true
}
trap cleanup EXIT

echo ">>> Waiting for 3D Model Studio server on port ${PORT}..."
READY=0
for _ in $(seq 1 30); do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "ERROR: Server process crashed during startup. Logs:"
    cat "${LOG_FILE}" || true
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${PORT}/api/status" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 1
done

if [ "${READY}" -ne 1 ]; then
  echo "ERROR: Server did not respond within 30s. Logs:"
  cat "${LOG_FILE}" || true
  exit 1
fi

echo ">>> Server is UP and healthy on http://127.0.0.1:${PORT}"

if [ "${USE_TUNNEL}" = "1" ]; then
  if [ ! -x "${REPO_ROOT}/cloudflared" ]; then
    echo ">>> Downloading cloudflared for public HTTPS link..."
    wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O "${REPO_ROOT}/cloudflared"
    chmod +x "${REPO_ROOT}/cloudflared"
  fi
  echo ">>> Starting public tunnel (look for https://*.trycloudflare.com below)..."
  "${REPO_ROOT}/cloudflared" tunnel --url "http://127.0.0.1:${PORT}" --no-autoupdate
else
  wait "${SERVER_PID}"
fi
