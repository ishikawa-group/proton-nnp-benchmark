#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N mace_lammps
#$ -t 1-4

set -euo pipefail

module purge
module load gcc/14.2.0
module load openmpi/5.0.7-gcc || module load openmpi

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
LMP_BIN="$ROOT/src/simulation/03_mace_md/lammps_mace_gpu_build/lammps/build-gpu/lmp"
RUN_TAG="${RUN_TAG:-latest}"
RUN_DIR="$ROOT/src/simulation/03_mace_md/results/$RUN_TAG"
MODEL_FILE_FIXED="$ROOT/src/simulation/03_mace_md/model/model-lammps.pt"
STRUCTURE_DATA="${STRUCTURE_DATA:-$ROOT/src/simulation/03_mace_md/model/structure.data}"
RDF_O_TYPE="${RDF_O_TYPE:-4}"
RDF_H_TYPE="${RDF_H_TYPE:-5}"
GPU_COUNT="${GPU_COUNT:-1}"
NP="${NP:-1}"
MD_TEMP="${MD_TEMP:-1000.0}"
TEMPERATURES=(700 850 1000 1150)

if [ ! -x "$LMP_BIN" ]; then
	echo "Error: LAMMPS binary not found: $LMP_BIN"
	echo "Run build_00_lammps_mliap.sh first."
	exit 1
fi

mkdir -p "$RUN_DIR"

if [ ! -f "$STRUCTURE_DATA" ]; then
	echo "Error: structure file not found: $STRUCTURE_DATA"
	echo "Run run_01_prepare_structure.sh first."
	exit 1
fi

cd "$RUN_DIR" || exit 1

if [ ! -f "$MODEL_FILE_FIXED" ]; then
	echo "Error: converted model not found: $MODEL_FILE_FIXED"
	echo "Run run_01_convert_mliap.sh first to refresh model/model-lammps.pt."
	exit 1
fi

echo "Using RDF types: O=$RDF_O_TYPE, H=$RDF_H_TYPE"
echo "Using MPI ranks: NP=$NP"
echo "Using GPUs: GPU_COUNT=$GPU_COUNT"
echo "Run directory (base): $RUN_DIR"

# If launched as array job, map task id to temperature; otherwise fallback to MD_TEMP.
if [ -n "${SGE_TASK_ID:-}" ]; then
	TASK_INDEX=$((SGE_TASK_ID-1))
	if [ "$TASK_INDEX" -lt 0 ] || [ "$TASK_INDEX" -ge "${#TEMPERATURES[@]}" ]; then
		echo "Error: SGE_TASK_ID=$SGE_TASK_ID out of range (1-${#TEMPERATURES[@]})"
		exit 1
	fi
	T="${TEMPERATURES[$TASK_INDEX]}"
else
	T="$MD_TEMP"
fi

	SUBDIR="$RUN_DIR/T${T}K"
	mkdir -p "$SUBDIR"
	cd "$SUBDIR" || exit 1

	ln -sfn "$STRUCTURE_DATA" structure.data
	ln -sfn "$MODEL_FILE_FIXED" model-lammps.pt

echo "=== Running T=${T} K in $SUBDIR ==="
export OMP_NUM_THREADS=1
mpirun -np "$NP" "$LMP_BIN" \
	-k on g "$GPU_COUNT" t 1 -sf kk \
	-pk kokkos neigh half newton on \
	-var rdf_o_type "$RDF_O_TYPE" \
	-var rdf_h_type "$RDF_H_TYPE" \
	-var model_file "model-lammps.pt" \
	-var md_temp "$T" \
	-in "$ROOT/src/simulation/03_mace_md/in.mace" | tee "lammps_T${T}K.log"
