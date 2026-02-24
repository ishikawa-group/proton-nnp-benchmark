#!/bin/bash
#$ -cwd
#$ -l h_rt=00:10:00
#$ -N ts_cleanup_env

set -euo pipefail

WORK_DIR="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/simulation/05_torch_sim_md"

echo "[CLEANUP] removing torch-sim temp env/cache under: $WORK_DIR"
rm -rf "$WORK_DIR/.conda" "$WORK_DIR/.cache" "$WORK_DIR/.tmp"
echo "[CLEANUP] done"
