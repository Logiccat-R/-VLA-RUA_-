#!/usr/bin/env bash
set -euo pipefail
MODEL="${1:-openvla_oft_m}"
CONDITION="${2:-Light}"
SEED="${3:-7}"
python3 run_eval.py \
  --models "${MODEL}" \
  --suites all \
  --conditions "${CONDITION}" \
  --seed "${SEED}" \
  --output-log "logs/${MODEL}_${CONDITION}_seed${SEED}.jsonl"
