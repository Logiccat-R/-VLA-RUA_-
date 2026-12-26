#!/usr/bin/env bash
set -euo pipefail
mlr_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd -- "$mlr_root"
export PYTHONPATH="$mlr_root/src:$mlr_root/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${MLR_PYTHON:-}" ]]; then
    mlr_python=("$MLR_PYTHON")
elif [[ -x .venv/bin/python ]]; then
    mlr_python=(.venv/bin/python)
elif command -v uv >/dev/null; then
    mlr_python=(uv run --no-sync python)
else
    mlr_python=(python3)
fi
