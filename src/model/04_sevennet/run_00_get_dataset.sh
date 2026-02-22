#!/bin/bash
#$ -cwd
#$ -l cpu_4=1
#$ -l h_rt=01:00:00
#$ -N sevennet_get_dataset

module purge
module load python/3.11

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/model/04_sevennet"

# Reuse MACE dataset generator for extxyz split
python "$ROOT/src/model/03_mace/00_get_mace_dataset.py" \
  --input "$ROOT/src/model/01_vasp/4_single_point_tasks" \
  --pattern task_* \
  --output_dir "$WORK_DIR/data" \
  --sample_interval 1 \
  --train_ratio 0.9 \
  --valid_ratio 0.0 \
  --test_ratio 0.1
