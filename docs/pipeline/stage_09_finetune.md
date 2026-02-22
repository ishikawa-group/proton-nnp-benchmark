# Stage 09: Finetune

Status: TODO

This stage reuses existing finetune scripts; no new code is added here.

## Inputs
- `04_datasets/train.extxyz`
- `04_datasets/val.extxyz`

## Existing Scripts (do not modify)
- NEP: `src/model/02_nep/01_nep_finetune.py`
- MACE: `src/model/03_mace/run_01_mace_finetune.sh`
- SevenNet: `src/model/04_sevennet/01_sevennet_finetune.py`

## Required Outputs (record per model)
- Checkpoint / potential file
- `metrics.json` (energy/force RMSE)
- `plots/` (parity plots)

## Notes
- Keep element order: `Ba Zr Y O H`
- Record training seed and dataset size
