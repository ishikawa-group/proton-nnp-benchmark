#!/bin/bash
#$ -cwd
#$ -l cpu_4=1
#$ -l h_rt=01:00:00
#$ -N fairchem_get_dataset

module purge

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/model/05_fairchem"

# Reuse the same extxyz dataset as MACE (same format)
python3 "$WORK_DIR/00_get_fairchem_dataset.py" \
  --input "$ROOT/src/model/01_vasp/4_single_point_tasks" \
  --pattern task_* \
  --output_dir "$WORK_DIR/data" \
  --sample_interval 1 \
  --train_ratio 0.9 \
  --test_ratio 0.1
