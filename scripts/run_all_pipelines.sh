#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

SMALL=0
INSTALL_DEPS=0
DRY_RUN=0
SKIP_VERIFY=0
RUN_MATTERPORT=1
RUN_NUSCENES=1
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run_all_pipelines.sh [options]

This is only a final organizer. Dataset-specific logic lives in:
  scripts/Matterport/run_matterport3d_eqa_pipeline.py
  scripts/NuScenes/run_nuscenes_qa_pipeline.py

Options:
  --small             Run small smoke tests for selected datasets.
  --install-deps      Let each Python pipeline install its lightweight deps.
  --dry-run           Print commands without executing them.
  --skip-verify       Skip processed layout verification.
  --dataset NAME      all | matterport | nuscenes. Default: all.
  --                  Pass remaining args to both dataset Python pipelines.

Examples:
  bash scripts/run_all_pipelines.sh --small
  bash scripts/run_all_pipelines.sh --dataset matterport --small
  bash scripts/run_all_pipelines.sh --dataset nuscenes --small -- --download-mini
EOF
}

print_cmd() {
  printf '$'
  for arg in "$@"; do
    printf ' %q' "$arg"
  done
  printf '\n'
}

run_cmd() {
  print_cmd "$@"
  "$@"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --help|-h)
      usage
      exit 0
      ;;
    --small)
      SMALL=1
      ;;
    --install-deps)
      INSTALL_DEPS=1
      ;;
    --dry-run)
      DRY_RUN=1
      ;;
    --skip-verify)
      SKIP_VERIFY=1
      ;;
    --dataset)
      case "$2" in
        all)
          RUN_MATTERPORT=1
          RUN_NUSCENES=1
          ;;
        matterport)
          RUN_MATTERPORT=1
          RUN_NUSCENES=0
          ;;
        nuscenes)
          RUN_MATTERPORT=0
          RUN_NUSCENES=1
          ;;
        *)
          echo "Unknown dataset: $2" >&2
          exit 2
          ;;
      esac
      shift
      ;;
    --)
      shift
      EXTRA_ARGS+=("$@")
      break
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 2
      ;;
  esac
  shift
done

COMMON_ARGS=()
[[ "${SMALL}" == "1" ]] && COMMON_ARGS+=(--small)
[[ "${INSTALL_DEPS}" == "1" ]] && COMMON_ARGS+=(--install-deps)
[[ "${DRY_RUN}" == "1" ]] && COMMON_ARGS+=(--dry-run)
[[ "${SKIP_VERIFY}" == "1" ]] && COMMON_ARGS+=(--skip-verify)
COMMON_ARGS+=("${EXTRA_ARGS[@]}")

cd "${PROJECT_ROOT}"

if [[ "${RUN_MATTERPORT}" == "1" ]]; then
  run_cmd "${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/Matterport/run_matterport3d_eqa_pipeline.py" "${COMMON_ARGS[@]}"
fi

if [[ "${RUN_NUSCENES}" == "1" ]]; then
  run_cmd "${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/NuScenes/run_nuscenes_qa_pipeline.py" "${COMMON_ARGS[@]}"
fi
