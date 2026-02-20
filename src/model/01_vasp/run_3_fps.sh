#!/bin/bash
#$ -cwd
#$ -l cpu_40=1
#$ -l h_rt=12:00:00
#$ -N fps_sampling

set -euo pipefail

module purge

VENV_DIR="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/01_vasp/.venv_fps"
if [ ! -d "$VENV_DIR" ]; then
    echo "Error: temporary venv not found at $VENV_DIR"
    echo "Create it first, then submit this job."
    exit 1
fi

cleanup() {
    deactivate 2>/dev/null || true
    rm -rf "$VENV_DIR"
}
trap cleanup EXIT

source "$VENV_DIR/bin/activate"

# Run FPS sampling
echo "Running FPS sampling..."
python3 3_fps_soap.py \
    --ref '' \
    --cand 2_aimd_merged.extxyz \
    --n_jobs 160 \
    --batch_size 100 \
    --r_cut 6.0 \
    --n_max 8 \
    --l_max 6 \
    --threshold 0.94 \
    --max_fps_rounds 400 \
    --dynamic_species \
    --plot_2d \
    --plot_stride 20 \
    --save_dir 3_fps_results

echo "FPS sampling completed"
