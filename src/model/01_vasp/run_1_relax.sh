#!/bin/bash
#$ -cwd
#$ -l cpu_80=1
#$ -l h_rt=24:00:00
#$ -N vasp_relax
#$ -t 1-4
#$ -tc 4

module purge
module load intel/2024.0.2 intel-mpi/2021.11 python/3.11

VASP_BIN="/gs/fs/tga-ishikawalab/vasp/vasp.6.4.3/bin/vasp_std"
POTCAR_DIR="/home/2/uf03782/vasp_potentials/potpaw_PBE"
TASK_ID=$(printf "task_%03d" $SGE_TASK_ID)
TASK_DIR="1_relax_tasks/$TASK_ID"

# Task 1 generates all directories
if [ "$SGE_TASK_ID" = "1" ]; then
    python 1_relax.py
fi

# Wait for task directories to be created
while [ ! -d "$TASK_DIR" ]; do sleep 2; done

cd "$TASK_DIR"

# Generate POTCAR - Order: Ba Zr Y O H (matches POSCAR)
cat "$POTCAR_DIR/Ba_sv/POTCAR" \
    "$POTCAR_DIR/Zr_sv/POTCAR" \
    "$POTCAR_DIR/Y_sv/POTCAR" \
    "$POTCAR_DIR/O/POTCAR" \
    "$POTCAR_DIR/H/POTCAR" > POTCAR

# Run VASP
mpirun -np 160 "$VASP_BIN" > vasp.log 2>&1

echo "Task $TASK_ID completed"
