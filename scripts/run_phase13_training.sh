#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
LOG_DIR="$ROOT/reports/experiments/logs"
mkdir -p "$LOG_DIR"
MAIN_LOG="$LOG_DIR/phase13_train_all.log"

log() { echo "[$(date -Iseconds)] $*" | tee -a "$MAIN_LOG"; }

for model in custom_cnn resnet18 efficientnet_b0; do
  log "START $model"
  "$PY" -u -m foodguard.train \
    --model "$model" \
    --output-dir outputs/experiments \
    --batch-size 32 \
    --num-workers 4 \
    --epochs 20 \
    --patience 5 \
    2>&1 | tee -a "$LOG_DIR/${model}.log"
  log "DONE $model"
done

log "ALL MODELS COMPLETE"