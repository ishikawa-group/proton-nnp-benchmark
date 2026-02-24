#!/bin/bash
# Install TorchSim and required MLIP model packages.
# Run once on the login node before submitting jobs.
#
# Usage:
#   bash install_deps.sh              # install mace/fairchem/sevennet
#   bash install_deps.sh mace sevennet  # install specific models only

set -euo pipefail

PYTHON="python3"
PIP_CMD="$PYTHON -m pip"

MODELS=("${@:-all}")

$PIP_CMD install --upgrade pip
$PIP_CMD install "torch"
$PIP_CMD install "torch-sim-atomistic"

install_mace() {
    $PIP_CMD install "mace-torch"
}

install_fairchem() {
    $PIP_CMD install "fairchem-core"
}

install_sevennet() {
    $PIP_CMD install "sevenn"
}

if [ "${MODELS[0]}" = "all" ]; then
    install_mace
    install_fairchem
    install_sevennet
else
    for m in "${MODELS[@]}"; do
        case "$m" in
            mace)      install_mace ;;
            fairchem)  install_fairchem ;;
            sevennet)  install_sevennet ;;
            *) echo "Unknown model: $m"; exit 1 ;;
        esac
    done
fi

echo "All done. Verify with:"
echo "  python3 -c 'import torch, torch_sim; print(torch.__version__, torch_sim.__version__)'"
