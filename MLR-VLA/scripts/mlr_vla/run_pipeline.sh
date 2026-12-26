#!/usr/bin/env bash
set -euo pipefail
scripts="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == "--help" ]]; then
    printf '%s\n' 'Usage: bash scripts/mlr_vla/run_pipeline.sh [--env /absolute/path/server.env]' \
        'Runs preflight, separate warm-start smoke, fresh formal training, and offline evaluation.'
    exit 0
fi
if [[ "$#" != 0 && ( "$#" != 2 || "$1" != "--env" ) ]]; then
    printf '%s\n' 'Expected --env PATH or no arguments.' >&2
    exit 2
fi
bash "$scripts/preflight.sh" "$@"
bash "$scripts/smoke_test.sh" "$@"
bash "$scripts/train.sh" "$@"
bash "$scripts/evaluate.sh" "$@"
