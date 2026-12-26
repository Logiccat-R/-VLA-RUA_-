#!/usr/bin/env bash
set -euo pipefail
if [[ "$#" != 1 ]]; then
    printf '%s\n' 'Usage: bash check_compatibility.sh /path/to/mlr_vla.patch (run from OpenPI repository root)' >&2
    exit 2
fi
patch="$(realpath -- "$1")"
git rev-parse --show-toplevel
git rev-parse HEAD
git status --short
git apply --check "$patch"
printf '%s\n' 'Patch can apply cleanly. Verify V2-specific transforms and runtime before training.'
