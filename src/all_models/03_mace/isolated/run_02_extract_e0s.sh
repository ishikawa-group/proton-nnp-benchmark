#!/bin/bash
#$ -cwd
#$ -l cpu_4=1
#$ -l h_rt=00:30:00
#$ -N extract_iso_e0
#$ -j y
#$ -o extract_iso_e0.log

set -euo pipefail

module purge
module load miniconda/24.1.2

WORK_DIR="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/03_mace/isolated"
TASKS_DIR="$WORK_DIR/tasks"
OUT_JSON="$WORK_DIR/e0s.json"

if [ ! -d "$TASKS_DIR" ]; then
  echo "Error: tasks directory not found: $TASKS_DIR"
  exit 1
fi

OUTCAR_COUNT=$(find "$TASKS_DIR" -maxdepth 2 -name OUTCAR | wc -l | tr -d ' ')
if [ "$OUTCAR_COUNT" -lt 5 ]; then
  echo "Error: expected 5 OUTCAR files, found $OUTCAR_COUNT"
  echo "Run isolated VASP jobs first: qsub -g tga-takuetsu run_01_isolated_sp.sh"
  exit 1
fi

python3 "$WORK_DIR/extract_e0s.py" --tasks-dir "$TASKS_DIR" --output "$OUT_JSON"
echo "Done: $OUT_JSON"

