#!/usr/bin/env bash
set -euo pipefail
SEED="${1:-7}"
python3 run_eval.py \
  --models all \
  --suites all \
  --conditions all \
  --seed "${SEED}" \
  --output-log "logs/all_models_seed${SEED}.jsonl"
