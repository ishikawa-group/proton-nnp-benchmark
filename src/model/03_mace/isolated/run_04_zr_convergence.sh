#!/bin/bash
#$ -cwd
#$ -l cpu_80=1
#$ -l h_rt=12:00:00
#$ -N vasp_zr_conv
#$ -t 1-3
#$ -tc 3

module purge
module load intel/2024.0.2 intel-mpi/2021.11

VASP_BIN="/gs/fs/tga-ishikawalab/vasp/vasp.6.4.3/bin/vasp_std"
POTCAR_DIR="/home/2/uf03782/vasp_potentials/potpaw_PBE"
WORK_DIR="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/03_mace/isolated"

if [ "$SGE_TASK_ID" = "1" ]; then
  TASKS_DIR="$WORK_DIR/tasks_zr_conv"
  mkdir -p "$TASKS_DIR"
  for spec in "01 25" "02 30" "03 35"; do
    idx=$(echo "$spec" | awk '{print $1}')
    cell=$(echo "$spec" | awk '{print $2}')
    d="$TASKS_DIR/zr_${idx}_${cell}A"
    mkdir -p "$d"
    cat > "$d/INCAR" <<'EOF'
SYSTEM = Zr_isolated_convergence
ENCUT  = 520
PREC   = Accurate
EDIFF  = 1E-6
ISMEAR = 0
SIGMA  = 0.05
ISPIN  = 2
MAGMOM = 1
ALGO   = Normal
LASPH  = .TRUE.
LREAL  = .FALSE.
ISYM   = 0
NSW    = 0
IBRION = -1
ISIF   = 2
LWAVE  = .FALSE.
LCHARG = .FALSE.
EOF
    cat > "$d/KPOINTS" <<'EOF'
Gamma
0
Gamma
1 1 1
0 0 0
EOF
    cat > "$d/POSCAR" <<EOF
Zr_isolated_${cell}A
1.0
${cell}.000000 0.000000 0.000000
0.000000 ${cell}.000000 0.000000
0.000000 0.000000 ${cell}.000000
Zr
1
Direct
0.500000 0.500000 0.500000
EOF
  done
fi

sleep 5
TASK_DIRS=("$WORK_DIR"/tasks_zr_conv/zr_*)
TASK_DIR="${TASK_DIRS[$((SGE_TASK_ID - 1))]}"

if [ ! -d "$TASK_DIR" ]; then
  echo "Error: task directory not found for SGE_TASK_ID=$SGE_TASK_ID"
  exit 1
fi

cd "$TASK_DIR" || exit 1
cat "$POTCAR_DIR/Zr_sv/POTCAR" > POTCAR

echo "Running Zr convergence SP in $(basename "$TASK_DIR")"
mpirun -np 160 "$VASP_BIN" > vasp.log 2>&1
