#!/bin/bash
#$ -cwd
#$ -l cpu_80=1
#$ -l h_rt=12:00:00
#$ -N vasp_iso_e0_2cells
#$ -t 1-10
#$ -tc 10

module purge
module load intel/2024.0.2 intel-mpi/2021.11

VASP_BIN="/gs/fs/tga-ishikawalab/vasp/vasp.6.4.3/bin/vasp_std"
POTCAR_DIR="/home/2/uf03782/vasp_potentials/potpaw_PBE"
WORK_DIR="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/03_mace/isolated"

# Task 1 prepares both 20A and 25A inputs.
if [ "$SGE_TASK_ID" = "1" ]; then
  python3 "$WORK_DIR/prepare_isolated.py" --cell 20 --tasks-dir tasks_20A
  python3 "$WORK_DIR/prepare_isolated.py" --cell 25 --tasks-dir tasks_25A
fi

sleep 5

TASK_DIRS=("$WORK_DIR"/tasks_20A/atom_* "$WORK_DIR"/tasks_25A/atom_*)
TASK_DIR="${TASK_DIRS[$((SGE_TASK_ID - 1))]}"

if [ ! -d "$TASK_DIR" ]; then
  echo "Error: task directory not found for SGE_TASK_ID=$SGE_TASK_ID"
  exit 1
fi

ELEMENT=$(basename "$TASK_DIR" | awk -F'_' '{print $3}')
case "$ELEMENT" in
  Ba) POTCAR_SUBDIR="Ba_sv" ;;
  Zr) POTCAR_SUBDIR="Zr_sv" ;;
  Y)  POTCAR_SUBDIR="Y_sv" ;;
  O)  POTCAR_SUBDIR="O" ;;
  H)  POTCAR_SUBDIR="H" ;;
  *)
    echo "Error: unknown element $ELEMENT"
    exit 1
    ;;
esac

cd "$TASK_DIR" || exit 1
cat "$POTCAR_DIR/$POTCAR_SUBDIR/POTCAR" > POTCAR

echo "Running isolated atom SP in $(basename "$(dirname "$TASK_DIR")") / $ELEMENT"
mpirun -np 160 "$VASP_BIN" > vasp.log 2>&1

