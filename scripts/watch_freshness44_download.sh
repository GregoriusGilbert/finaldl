#!/usr/bin/env bash
# Live progress for data/raw/freshness44/freshness44.zip (Kaggle target ~6.72 GiB).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ZIP="$ROOT/data/raw/freshness44/freshness44.zip"
TARGET_BYTES=$((6720 * 1024 * 1024))
PREV_BYTES=0
PREV_TIME=$(date +%s)

bar() {
  local pct="$1"
  local width=40
  local filled=$((pct * width / 100))
  local empty=$((width - filled))
  printf '['
  printf '%0.s#' $(seq 1 "$filled" 2>/dev/null) || true
  printf '%0.s-' $(seq 1 "$empty" 2>/dev/null) || true
  printf ']'
}

while true; do
  if [[ ! -f "$ZIP" ]]; then
    echo "Waiting for $ZIP ..."
    sleep 2
    continue
  fi
  BYTES=$(stat -c '%s' "$ZIP")
  NOW=$(date +%s)
  PCT=$(awk -v b="$BYTES" -v t="$TARGET_BYTES" 'BEGIN { printf "%.1f", (b/t)*100 }')
  GIB=$(awk -v b="$BYTES" 'BEGIN { printf "%.2f", b/1073741824 }')
  DT=$((NOW - PREV_TIME))
  if [[ "$DT" -ge 1 && "$BYTES" -gt "$PREV_BYTES" ]]; then
    SPEED=$(awk -v d=$((BYTES - PREV_BYTES)) -v t="$DT" 'BEGIN { printf "%.2f", (d/t)/1048576 }')
    PREV_BYTES=$BYTES
    PREV_TIME=$NOW
  else
  SPEED="${SPEED:-0}"
  fi
  RUNNING=$(pgrep -fc "\.venv/bin/kaggle datasets download -d siavash93/freshness44" 2>/dev/null || echo 0)
  STATUS=running
  [[ "$RUNNING" -eq 0 ]] && STATUS=stopped
  CLEAR=$'\033[2K\r'
  printf '%s %6.1f%% %s  %s / 6.72 GiB  ~%s MiB/s  [%s]  ' \
    "$CLEAR" "$PCT" "$(bar "${PCT%.*}")" "$GIB" "$SPEED" "$STATUS"
  if [[ "$RUNNING" -eq 0 ]]; then
    echo
    echo "Download process not running. Check: tail -20 $ROOT/data/raw/freshness44/download.log"
    break
  fi
  sleep 3
done