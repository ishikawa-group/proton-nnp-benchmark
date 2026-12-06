#!/bin/bash
# Build LAMMPS patched with the SevenNet e3gnn pair style, used for SevenNet MD.
# Requires an environment with torch and sevenn installed.
# Usage: bash build_lammps_sevennet.sh [build_dir]
set -euo pipefail
DIR="${1:-lammps_sevennet}"
[ -d "$DIR" ] || git clone https://github.com/lammps/lammps.git --branch stable_2Aug2023_update3 --depth=1 "$DIR"
sevenn patch_lammps "$DIR"
TORCH_PREFIX="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
mkdir -p "$DIR/build" && cd "$DIR/build"
cmake ../cmake -D CMAKE_BUILD_TYPE=Release -D CMAKE_PREFIX_PATH="$TORCH_PREFIX"
make -j
echo "LAMMPS (SevenNet): $PWD/lmp"
