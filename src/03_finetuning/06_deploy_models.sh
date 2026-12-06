#!/usr/bin/env bash
# Convert the MACE and SevenNet checkpoints into LAMMPS models
# (MD_MODELS in parameters.py). Run from the repository root after fine-tuning.
set -euo pipefail
B=src/00_build
R=runs/03_finetuning

bash $B/convert_mace_model.sh   models/mace-mpa-0-medium.model models/mace_pt
bash $B/deploy_sevennet_model.sh SevenNet-Omni                models/sevennet_pt

for k in 1 2 3; do                                  # production seed and two additional seeds
  tag=$([ $k = 1 ] && echo "" || echo "_s$k")
  m=$((122 + k))
  bash $B/convert_mace_model.sh   $R/mace/seed$m/MACE_FT_seed$m.model          models/mace_ft$tag
  bash $B/deploy_sevennet_model.sh $R/sevennet/seed$k/checkpoint_fine_tuned.pth models/sevennet_ft$tag
done
