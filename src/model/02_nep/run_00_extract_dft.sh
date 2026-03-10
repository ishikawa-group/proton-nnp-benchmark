#!/bin/bash
#$ -cwd
#$ -l h_rt=01:00:00
#$ -l cpu_4=1
#$ -N extract_dft

module purge

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/model/02_nep"
DATA_DIR="$WORK_DIR/data"
OUTCAR_PATH="$ROOT/src/model/01_vasp/4_single_point_tasks"

mkdir -p "$DATA_DIR"
cd "$WORK_DIR" || exit 1

echo "Extracting DFT data from VASP OUTCAR files..."
python3 00_get_nep_dataset.py "$OUTCAR_PATH" "$DATA_DIR/train.xyz" "$DATA_DIR/test.xyz"

echo "Extraction completed."
echo "train.xyz: $DATA_DIR/train.xyz"
echo "test.xyz : $DATA_DIR/test.xyz"
