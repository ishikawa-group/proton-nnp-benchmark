#!/bin/bash
#$ -cwd
#$ -l cpu_4=1
#$ -l h_rt=00:15:00
#$ -N mace_prepare_structure

set -euo pipefail

module purge
module load miniconda/24.1.2

eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-mace_env}"
if ! conda info --envs | grep -q "${CONDA_ENV_NAME}"; then
    echo "Error: conda env '${CONDA_ENV_NAME}' not found."
    exit 1
fi
conda activate "${CONDA_ENV_NAME}"

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/simulation/03_mace_md"
MODEL_DIR="$WORK_DIR/model"
MODEL_XYZ="${MODEL_XYZ:-$ROOT/src/data/mlmd_structures/model.xyz}"
STRUCTURE_DATA_OUT="${STRUCTURE_DATA_OUT:-$MODEL_DIR/structure.data}"

if [ ! -f "$MODEL_XYZ" ]; then
    echo "Error: model xyz not found: $MODEL_XYZ"
    exit 1
fi

mkdir -p "$MODEL_DIR"

python - <<PY
from ase.io import read, write
atoms = read("${MODEL_XYZ}")
# Force stable element/type order and explicit Masses section in data file.
write(
    "${STRUCTURE_DATA_OUT}",
    atoms,
    format="lammps-data",
    atom_style="atomic",
    specorder=["Ba", "Zr", "Y", "O", "H"],
    masses=True,
)
PY

echo "Source xyz: $MODEL_XYZ"
echo "LAMMPS structure written: $STRUCTURE_DATA_OUT"
