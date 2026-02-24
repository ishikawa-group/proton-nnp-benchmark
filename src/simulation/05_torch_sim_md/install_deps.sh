#!/bin/bash
# Install TorchSim and required MLIP model packages.
# Run once on the login node before submitting jobs.
#
# Usage:
#   bash install_deps.sh              # install mace/fairchem/sevennet
#   bash install_deps.sh mace sevennet  # install specific models only

set -euo pipefail

MODELS=("${@:-all}")

pip install --upgrade "torch-sim-atomistic"

install_mace() {
    pip install "mace-torch"
}

install_fairchem() {
    pip install "fairchem-core"
}

install_sevennet() {
    pip install "sevenn"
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

echo "All done. Verify with: python -c 'import torch_sim; print(torch_sim.__version__)'"
