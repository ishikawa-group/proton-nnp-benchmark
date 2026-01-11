#!/bin/bash
#$ -cwd
#$ -l cpu_80=1
#$ -l h_rt=24:00:00
#$ -N vasp_single_point
#$ -t 1-NTASKS
#$ -tc 10

module purge
module load intel/2024.0.2 intel-mpi/2021.11 python/3.11

VASP_BIN="/gs/fs/tga-ishikawalab/vasp/vasp.6.4.3/bin/vasp_std"
POTCAR_DIR="/home/2/uf03782/vasp_potentials/potpaw_PBE"

# Task 1 generates all directories
if [ "$SGE_TASK_ID" = "1" ]; then
    python 4_single_point.py
fi

# Wait for task directories to be created
sleep 10

# Map task ID to directory
TASK_DIRS=(4_single_point_tasks/task_*)
TASK_DIR=${TASK_DIRS[$((SGE_TASK_ID - 1))]}

if [ ! -d "$TASK_DIR" ]; then
    echo "Error: Task directory $TASK_DIR not found"
    exit 1
fi

cd "$TASK_DIR"

# Generate POTCAR - Order: Ba Zr Y O H (matches POSCAR)
cat "$POTCAR_DIR/Ba_sv/POTCAR" \
    "$POTCAR_DIR/Zr_sv/POTCAR" \
    "$POTCAR_DIR/Y_sv/POTCAR" \
    "$POTCAR_DIR/O/POTCAR" \
    "$POTCAR_DIR/H/POTCAR" > POTCAR

# Run VASP single point
echo "Starting single point calculation in $TASK_DIR"
mpirun -np 160 "$VASP_BIN" > vasp.log 2>&1

echo "Task completed: $(basename $TASK_DIR)"
