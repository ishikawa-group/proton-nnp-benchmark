#!/bin/bash
#$ -cwd
#$ -l node_f=1
#$ -l h_rt=2:00:00
#$ -N sevennet_lammps

module purge
module load openmpi

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
LMP_BIN="$ROOT/src/simulation/04_sevennet_md/lammps_sevennet_build/lammps_sevennet/build/lmp"
RUN_TAG="${RUN_TAG:-latest}"
RUN_DIR="$ROOT/src/simulation/04_sevennet_md/results/lammps/$RUN_TAG"
STRUCTURE_DATA="${STRUCTURE_DATA:-$ROOT/src/data/mlmd_structures/structure.data}"

if [ ! -d "$RUN_DIR" ]; then
	echo "Error: run directory not found: $RUN_DIR"
	exit 1
fi

if [ ! -f "$STRUCTURE_DATA" ]; then
	echo "Error: structure file not found: $STRUCTURE_DATA"
	exit 1
fi

cd "$RUN_DIR" || exit 1
ln -sfn "$STRUCTURE_DATA" structure.data

mpirun -np 4 "$LMP_BIN" -in "$ROOT/src/simulation/04_sevennet_md/in.sevennet"
