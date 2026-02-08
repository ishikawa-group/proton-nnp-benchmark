#!/bin/bash
#$ -cwd
#$ -l node_f=1
#$ -l h_rt=2:00:00
#$ -N mace_lammps

module purge
module load openmpi

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
LMP_BIN="$ROOT/src/simulation/03_mace_md/lammps_mliap_build/lammps/build/lmp"
RUN_DIR="$ROOT/result/mace/lammps/<timestamp>"

cd "$RUN_DIR" || exit 1

mpirun -np 4 "$LMP_BIN" -in "$ROOT/src/simulation/03_mace_md/in.mace"
