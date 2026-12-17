#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${PORT:-7860}"
USE_TUNNEL="${USE_TUNNEL:-1}"

cd "${REPO_ROOT}"

# Prefer xformers on Turing T4 GPUs (compute capability < 8.0)
export ATTN_BACKEND="${ATTN_BACKEND:-xformers}"
export SPCONV_ALGO="${SPCONV_ALGO:-native}"

uvicorn app.server:app --host 0.0.0.0 --port "${PORT}" &
SERVER_PID=$!

cleanup() {
  kill "${SERVER_PID}" 2>/dev/null || true
}
trap cleanup EXIT

if [ "${USE_TUNNEL}" = "1" ]; then
  if [ ! -x "${REPO_ROOT}/cloudflared" ]; then
    echo ">>> Downloading cloudflared for free public HTTPS link..."
    wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O "${REPO_ROOT}/cloudflared"
    chmod +x "${REPO_ROOT}/cloudflared"
  fi
  echo ">>> Starting public tunnel (look for https://*.trycloudflare.com below)..."
  "${REPO_ROOT}/cloudflared" tunnel --url "http://127.0.0.1:${PORT}" --no-autoupdate
else
  wait "${SERVER_PID}"
fi
