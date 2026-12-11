#!/usr/bin/env bash
# Waits until Freshness44 Kaggle download finishes, then notifies and writes a flag file.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ZIP="$ROOT/data/raw/freshness44/freshness44.zip"
PARTIAL="$ROOT/data/raw/freshness44/freshness44.zip.kaggle-partial"
FLAG="$ROOT/data/raw/freshness44/DOWNLOAD_COMPLETE.txt"
LOG="$ROOT/data/raw/freshness44/notify_wait.log"
TARGET_BYTES=$((6720 * 1024 * 1024))
MIN_OK=$((6000 * 1024 * 1024))

echo "notify_wait_start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >>"$LOG"

while pgrep -f "\.venv/bin/kaggle datasets download -d siavash93/freshness44" >/dev/null 2>&1; do
  sleep 30
done

BYTES=0
[[ -f "$ZIP" ]] && BYTES=$(stat -c '%s' "$ZIP")
OK=no
if [[ "$BYTES" -ge "$MIN_OK" && ! -f "$PARTIAL" ]]; then
  OK=yes
fi

END=$(date -u +%Y-%m-%dT%H:%M:%SZ)
{
  echo "completed_at_utc=$END"
  echo "zip_bytes=$BYTES"
  echo "target_bytes_approx=$TARGET_BYTES"
  echo "partial_file_present=$([[ -f $PARTIAL ]] && echo yes || echo no)"
  echo "download_ok=$OK"
} >"$FLAG"

if command -v notify-send >/dev/null 2>&1; then
  if [[ "$OK" == yes ]]; then
    notify-send "FoodGuard AI" "Download Freshness44 selesai (~$(awk -v b="$BYTES" 'BEGIN{printf "%.1f", b/1073741824}') GiB)."
  else
    notify-send "FoodGuard AI" "Unduhan Freshness44 berhenti — belum lengkap. Cek download.log."
  fi
fi

echo "notify_wait_end_utc=$END ok=$OK" >>"$LOG"