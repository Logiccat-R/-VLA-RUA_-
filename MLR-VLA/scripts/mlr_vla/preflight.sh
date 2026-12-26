#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
exec "${mlr_python[@]}" scripts/mlr_vla/run.py "$@" preflight
