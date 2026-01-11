#!/bin/bash
#$ -cwd
#$ -l h_rt=2:00:00
#$ -l cpu_40=1
#$ -N extract_dft
#$ -o extract_dft.out
#$ -e extract_dft.err

module purge

WORK_DIR="/gs/fs/tga-ishikawalab/yang/surface-diffusion-nnp/src/fine_tune"
OUTCAR_PATH="$WORK_DIR/results_modelA/03_vasp/tasks"
OUT_DIR="$WORK_DIR/results_modelA/04_dft"

cd "$WORK_DIR"
python 04_extract_dft_data.py "$OUTCAR_PATH" "train.xyz"
mkdir -p "$OUT_DIR"
mv train.xyz "$OUT_DIR/"
