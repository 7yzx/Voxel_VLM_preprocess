#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
exec "${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/Matterport/run_matterport3d_eqa_pipeline.py" "$@"
