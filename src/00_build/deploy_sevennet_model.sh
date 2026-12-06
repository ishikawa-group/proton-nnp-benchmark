#!/bin/bash
# Deploy a SevenNet checkpoint for the LAMMPS e3gnn pair style with the `mpa` modality.
# Usage: bash deploy_sevennet_model.sh checkpoint_fine_tuned.pth out_dir
#        (use the name SevenNet-Omni instead of a checkpoint for the pre-trained model)
set -euo pipefail
CKPT="$1"; OUT="${2:-.}"
mkdir -p "$OUT"
sevenn get_model "$CKPT" --modal mpa -o "$OUT/deployed_serial.pt"
echo "$OUT/deployed_serial.pt"
