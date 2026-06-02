#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=08:00:00
#$ -N nep_nve_1ns_9rep
#$ -t 1-9

set -euo pipefail

module purge
module load cuda/11.8.0 gcc/14.2.0

PROJECT_ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src"
GPUMD_ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/02_nep/GPUMD"
BIN="${BIN:-$GPUMD_ROOT/src/gpumd}"
NEP_POTENTIAL="$PROJECT_ROOT/model/02_nep/results/latest/nep.txt"
MODEL_XYZ="$PROJECT_ROOT/data/mlmd_structures/model.xyz"

TEMP=1000
NATOMS=328
TIMESTEP_FS=0.5
EQUIL_STEPS=100000      # 50 ps
CONTROL_STEPS=2000000   # 1 ns

RESULTS_DIR="$PROJECT_ROOT/simulation/02_nep_gpumd/results"
RUN_TAG="${RUN_TAG:-nve_validation_${JOB_ID:-$(date "+%Y%m%d_%H%M%S")}}"
OUT_DIR="$RESULTS_DIR/$RUN_TAG"
REP_DIR="$OUT_DIR/rep${SGE_TASK_ID}"
mkdir -p "$REP_DIR"

if [ ! -f "$NEP_POTENTIAL" ]; then
    echo "ERROR: NEP potential not found at $NEP_POTENTIAL"; exit 1
fi
if [ ! -f "$MODEL_XYZ" ]; then
    echo "ERROR: model.xyz not found at $MODEL_XYZ"; exit 1
fi
if [ ! -x "$BIN" ]; then
    echo "ERROR: GPUMD binary not executable at $BIN"; exit 1
fi

echo "Host: $(hostname)"
nvidia-smi
echo "RUN_TAG      : $RUN_TAG"
echo "Replica      : ${SGE_TASK_ID}"
echo "Temperature  : ${TEMP} K"
echo "Time step    : ${TIMESTEP_FS} fs"
echo "Equil length : ${EQUIL_STEPS} steps"
echo "Control len. : ${CONTROL_STEPS} steps"

extract_last_xyz_frame() {
    local source_xyz="$1"
    local target_xyz="$2"
    local lines_per_frame=$((NATOMS + 2))
    if [ ! -s "$source_xyz" ]; then
        echo "ERROR: cannot find trajectory file $source_xyz"
        exit 1
    fi
    tail -n "$lines_per_frame" "$source_xyz" > "$target_xyz"
}

extract_last_xyz_frame_with_groups() {
    local source_xyz="$1"
    local group_xyz="$2"
    local target_xyz="$3"
    local lines_per_frame=$((NATOMS + 2))
    local tmp_xyz
    tmp_xyz="$(mktemp)"

    if [ ! -s "$source_xyz" ]; then
        echo "ERROR: cannot find trajectory file $source_xyz"
        exit 1
    fi
    if [ ! -s "$group_xyz" ]; then
        echo "ERROR: cannot find grouped structure file $group_xyz"
        exit 1
    fi

    tail -n "$lines_per_frame" "$source_xyz" > "$tmp_xyz"
    awk '
        NR == FNR {
            if (FNR == 2) {
                header = $0
            } else if (FNR > 2) {
                group[FNR - 2] = $NF
            }
            next
        }
        FNR == 1 {
            print $0
            next
        }
        FNR == 2 {
            print header
            next
        }
        {
            i = FNR - 2
            printf "%-2s %18.10f %18.10f %18.10f %4d\n", $1, $2, $3, $4, group[i]
        }
    ' "$group_xyz" "$tmp_xyz" > "$target_xyz"
    rm -f "$tmp_xyz"
}

run_gpumd_dir() {
    local run_dir="$1"
    mkdir -p "$run_dir"
    cd "$run_dir"
    "$BIN" > gpumd.log 2>&1
}

cd "$REP_DIR"

# Step 1: short optimization from the production structure.
mkdir -p opt
cp "$MODEL_XYZ" opt/model.xyz
cp "$NEP_POTENTIAL" opt/nep.txt
cat > opt/run.in <<EOF_IN
potential nep.txt
minimize fire 0.01 1000
dump_position 1
EOF_IN
run_gpumd_dir "$REP_DIR/opt"

# Step 2: NVT equilibration. The final frame is used as a common position
# starting point for both the NVT and NVE validation trajectories.
mkdir -p "$REP_DIR/equil_nvt"
cp "$REP_DIR/opt/model.xyz" "$REP_DIR/equil_nvt/model.xyz"
cp "$NEP_POTENTIAL" "$REP_DIR/equil_nvt/nep.txt"
cat > "$REP_DIR/equil_nvt/run.in" <<EOF_IN
potential nep.txt
velocity ${TEMP}
time_step ${TIMESTEP_FS}
ensemble nvt_nhc ${TEMP} ${TEMP} 100
dump_thermo 1000
dump_position ${EQUIL_STEPS}
run ${EQUIL_STEPS}
EOF_IN
run_gpumd_dir "$REP_DIR/equil_nvt"

# Step 3: NVT control for thermostat comparison.
mkdir -p "$REP_DIR/nvt_control"
extract_last_xyz_frame_with_groups "$REP_DIR/equil_nvt/movie.xyz" "$MODEL_XYZ" "$REP_DIR/nvt_control/model.xyz"
cp "$NEP_POTENTIAL" "$REP_DIR/nvt_control/nep.txt"
cat > "$REP_DIR/nvt_control/run.in" <<EOF_IN
potential nep.txt
velocity ${TEMP}
time_step ${TIMESTEP_FS}
ensemble nvt_nhc ${TEMP} ${TEMP} 100
compute_msd 100 2000 group 0 4 save_every 200000
dump_thermo 1000
dump_position 1000
run ${CONTROL_STEPS}
EOF_IN
run_gpumd_dir "$REP_DIR/nvt_control"

# Step 4: NVE control for energy conservation.
mkdir -p "$REP_DIR/nve_control"
extract_last_xyz_frame_with_groups "$REP_DIR/equil_nvt/movie.xyz" "$MODEL_XYZ" "$REP_DIR/nve_control/model.xyz"
cp "$NEP_POTENTIAL" "$REP_DIR/nve_control/nep.txt"
cat > "$REP_DIR/nve_control/run.in" <<EOF_IN
potential nep.txt
velocity ${TEMP}
time_step ${TIMESTEP_FS}
ensemble nve
compute_msd 100 2000 group 0 4 save_every 200000
dump_thermo 1000
dump_position 1000
run ${CONTROL_STEPS}
EOF_IN
run_gpumd_dir "$REP_DIR/nve_control"

cat > "$REP_DIR/README.txt" <<EOF_TXT
NEP/GPUMD 1 ns NVE validation 9-replica run ${SGE_TASK_ID}

Purpose:
- Validate representative NVE energy conservation for the fine-tuned NEP production setup.
- Compare 1 ns NVT and NVE proton MSD behavior at 1000 K using the production MSD correlation setting.

Directories:
- opt/          : short geometry optimization
- equil_nvt/    : 50 ps NVT equilibration
- nvt_control/  : 1 ns NVT control with H MSD
- nve_control/  : 1 ns NVE control with H MSD and total-energy drift

Important:
- These are NEP representative 1 ns validation trajectories only.
- Do not use these trajectories as MACE or SevenNet NVE validation data.
EOF_TXT

echo "NEP NVE validation completed: $REP_DIR"

# Usage:
#   qsub -g tga-ishikawalab -v RUN_TAG=nve_nep_1ns_9rep_01 src/simulation/02_nep_gpumd/run_nep_gpumd_nve_1ns_9rep_validation.sh
