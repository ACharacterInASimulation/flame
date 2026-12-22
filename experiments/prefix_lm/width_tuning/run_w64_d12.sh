#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [[ -z "${PYTHON:-}" && -x .venv/bin/python ]]; then PYTHON=.venv/bin/python; fi
exec "${PYTHON:-python3}" -m experiments.prefix_lm.width_tuning.sweep "$@" --depth 12
