#!/bin/bash
#$ -cwd
#$ -l cpu_8=1
#$ -l h_rt=01:00:00
#$ -N vaspkit_postprocess

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${SGE_O_WORKDIR:-$SCRIPT_DIR}"
POST_DIR="$WORK_DIR/postprocess"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RUNNER_PY="$POST_DIR/run_all_postprocess.py"

RESULTS_ROOT_DEFAULT="$WORK_DIR/results"
RESULTS_ROOT="${1:-${RESULTS_ROOT:-$RESULTS_ROOT_DEFAULT}}"

EXTRA_ARGS=()
if [[ $# -gt 0 ]]; then
    shift
fi
if [[ "${OVERWRITE:-0}" == "1" ]]; then
    EXTRA_ARGS+=("--overwrite")
fi
if [[ $# -gt 0 ]]; then
    EXTRA_ARGS+=("$@")
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "[ERROR] python not found: $PYTHON_BIN"
    exit 1
fi

if [[ ! -f "$RUNNER_PY" ]]; then
    echo "[ERROR] Runner not found: $RUNNER_PY"
    exit 1
fi

echo "[INFO] Work dir     : $WORK_DIR"
echo "[INFO] Script dir   : $SCRIPT_DIR"
echo "[INFO] Post dir     : $POST_DIR"
echo "[INFO] Results root : $RESULTS_ROOT"
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    echo "[INFO] Extra args   : ${EXTRA_ARGS[*]}"
fi

"$PYTHON_BIN" "$RUNNER_PY" "$RESULTS_ROOT" "${EXTRA_ARGS[@]}"

echo "[DONE] qsub postprocess finished."
echo "[USAGE] qsub -g tga-ishikawalab run_postprocess.sh [results_root]"
echo "[EXAMPLE] qsub -g tga-ishikawalab run_postprocess.sh"
echo "[EXAMPLE] OVERWRITE=1 qsub -g tga-ishikawalab run_postprocess.sh"
