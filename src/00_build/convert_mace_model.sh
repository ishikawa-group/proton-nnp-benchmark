#!/bin/bash
# Convert a fine-tuned (or pre-trained) MACE model for the LAMMPS ML-MACE pair style.
# Usage: bash convert_mace_model.sh path/to/MACE.model out_dir
set -euo pipefail
MODEL="$1"; OUT="${2:-.}"
mkdir -p "$OUT"
python -m mace.cli.create_lammps_model "$MODEL"
mv -f "${MODEL}-lammps.pt" "$OUT/model-lammps.pt"
echo "$OUT/model-lammps.pt"
