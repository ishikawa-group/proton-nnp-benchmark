#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N sevennet_lammps

set -euo pipefail

module purge
module load gcc/14.2.0
module load openmpi/5.0.7-gcc || module load openmpi

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
LMP_BIN="$ROOT/src/simulation/04_sevennet_md/lammps_sevennet_build/lammps_sevennet/build/lmp"
RUN_TAG="${RUN_TAG:-latest}"
RUN_DIR="$ROOT/src/simulation/04_sevennet_md/results/$RUN_TAG"
MODEL_FILE_FIXED="$ROOT/src/simulation/04_sevennet_md/model/serial.pt"
STRUCTURE_DATA="${STRUCTURE_DATA:-$ROOT/src/simulation/04_sevennet_md/model/structure.data}"
NP="${NP:-1}"
MD_TEMP="${MD_TEMP:-1000.0}"

if [ ! -x "$LMP_BIN" ]; then
	echo "Error: LAMMPS binary not found: $LMP_BIN"
	echo "Run run_00_build_lammps_sevennet.sh first."
	exit 1
fi

mkdir -p "$RUN_DIR"

if [ ! -f "$STRUCTURE_DATA" ]; then
	echo "Error: structure file not found: $STRUCTURE_DATA"
	exit 1
fi

cd "$RUN_DIR" || exit 1

if [ ! -f "$MODEL_FILE_FIXED" ]; then
	echo "Error: SevenNet model not found: $MODEL_FILE_FIXED"
	echo "Run run_00_get_model.sh first."
	exit 1
fi

ln -sfn "$STRUCTURE_DATA" structure.data
ln -sfn "$MODEL_FILE_FIXED" serial.pt
echo "Using MPI ranks: NP=$NP"
echo "Using temperature: MD_TEMP=$MD_TEMP K"

mpirun -np "$NP" "$LMP_BIN" \
  -var md_temp "$MD_TEMP" \
  -in "$ROOT/src/simulation/04_sevennet_md/in.sevennet"
