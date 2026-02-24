#!/bin/bash
# Install TorchSim and all supported MLIP model packages.
# Run once on the login node before submitting jobs.
#
# Usage:
#   bash install_deps.sh              # install all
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

install_orb() {
    pip install "orb-models"
}

install_mattersim() {
    pip install "mattersim"
}

install_graphpes() {
    pip install "graph-pes"
}

install_metatomic() {
    pip install "metatomic-torch"
}

if [ "${MODELS[0]}" = "all" ]; then
    install_mace
    install_fairchem
    install_sevennet
    install_orb
    install_mattersim
    install_graphpes
    install_metatomic
else
    for m in "${MODELS[@]}"; do
        case "$m" in
            mace)      install_mace ;;
            fairchem)  install_fairchem ;;
            sevennet)  install_sevennet ;;
            orb)       install_orb ;;
            mattersim) install_mattersim ;;
            graph-pes) install_graphpes ;;
            metatomic) install_metatomic ;;
            *) echo "Unknown model: $m"; exit 1 ;;
        esac
    done
fi

echo "All done. Verify with: python -c 'import torch_sim; print(torch_sim.__version__)'"
