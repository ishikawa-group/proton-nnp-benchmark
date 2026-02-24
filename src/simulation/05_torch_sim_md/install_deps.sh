#!/bin/bash
#$ -cwd
#$ -l cpu_4=1
#$ -l h_rt=02:00:00
#$ -N ts_install_deps

# Install TorchSim and required MLIP model packages via qsub.
#
# Usage:
#   qsub -g tga-takuetsu install_deps.sh
#   qsub -g tga-takuetsu install_deps.sh mace sevennet

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="python3"
VENV_DIR="$SCRIPT_DIR/.venv_torchsim"

"$PYTHON" -m venv "$VENV_DIR"
PYTHON="$VENV_DIR/bin/python"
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
echo "  $PYTHON -c 'import torch, torch_sim; print(torch.__version__, torch_sim.__version__)'"
