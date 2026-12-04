#!/usr/bin/env bash
# Graceful stop for the Qwen4 vLLM container on spark1.
# Never uses pkill -f and never touches containers belonging to other projects.
set -euo pipefail

CONTAINER_NAME="${CONTAINER_NAME:-qwen4-vllm}"
PORT="${PORT:-8000}"
STOP_TIMEOUT="${STOP_TIMEOUT:-60}"
DRAIN_WAIT_S="${DRAIN_WAIT_S:-15}"

if ! docker ps -a --format '{{.Names}}' | grep -Fxq "$CONTAINER_NAME"; then
  echo "[stop.sh] Container '$CONTAINER_NAME' does not exist."
  exit 0
fi

running=$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || echo "false")
if [ "$running" = "true" ]; then
  # Wait briefly for any active requests to drain cleanly before SIGTERM.
  deadline=$(( $(date +%s) + DRAIN_WAIT_S ))
  while [ "$(date +%s)" -lt "$deadline" ]; do
    active=$(curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/metrics" 2>/dev/null \
      | awk '/^vllm:num_requests_running\{/ { s += $2 } END { printf "%d", s+0 }' || echo 0)
    if [ "${active:-0}" -eq 0 ]; then
      break
    fi
    echo "[stop.sh] Waiting for ${active} active request(s) to drain..."
    sleep 1
  done
  echo "[stop.sh] Stopping '$CONTAINER_NAME' gracefully (timeout=${STOP_TIMEOUT}s)..."
  docker stop -t "$STOP_TIMEOUT" "$CONTAINER_NAME" >/dev/null
fi

docker rm "$CONTAINER_NAME" >/dev/null 2>&1 || true
echo "[stop.sh] Stopped and removed '$CONTAINER_NAME'."
