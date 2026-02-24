# MACE Fine-tuning Workflow

This directory contains scripts to build MACE datasets from VASP outputs, run finetuning, and evaluate using official MACE CLI outputs only.

## Step 0: Dataset Construction (from VASP)

Script:

- `00_get_mace_dataset.py`

This script reads `vasprun.xml` or `OUTCAR` and writes MACE-compatible extxyz datasets.

Typical usage:

```bash
python 00_get_mace_dataset.py \
  --input ../01_vasp/4_single_point_tasks \
  --pattern task_* \
  --output_dir ./data \
  --sample_interval 1 \
  --train_ratio 0.9 \
  --valid_ratio 0.0 \
  --test_ratio 0.1
```

Outputs:

- `data/train.xyz`
- `data/valid.xyz`
- `data/test.xyz`

---

## Step 1: Finetune (mace_run_train)

MACE official CLI:

- `mace_run_train` for training

Example (see `run_01_mace_finetune.sh`, timestamped output dir, no validation set):

```bash
mace_run_train \
  --name="MACE_finetuned" \
  --foundation_model="path/to/pretrained.model" \
  --train_file="data/train.xyz" \
  --valid_fraction=0.0 \
  --test_file="data/test.xyz" \
  --config_type_weights='{"Default":1.0}' \
  --E0s="average" \
  --model="MACE" \
  --hidden_irreps='128x0e + 128x1o' \
  --r_max=5.0 \
  --energy_weight=1.0 \
  --forces_weight=1.0 \
  --lr=0.01 \
  --scaling="rms_forces_scaling" \
  --batch_size=32 \
  --max_num_epochs=100 \
  --stage_two \
  --start_stage_two=60 \
  --ema \
  --ema_decay=0.99 \
  --amsgrad \
  --restart_latest \
  --device=cuda \
  --plot_frequency=10
```

`run_01_mace_finetune.sh` also updates:

```bash
/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/result/mace/finetune/latest
```

Notes:

- `mace_run_train` can produce plots automatically; disable with `--plot False`.
- `--plot_frequency N` updates plots every N epochs.
- Use `--valid_file` if you prefer a fixed validation set instead of `--valid_fraction`.

---

## Step 2: Evaluate (mace_eval_configs)

MACE official evaluation CLI:

```bash
mace_eval_configs \
  --configs="data/test.xyz" \
  --model="path/to/model.model" \
  --output="metrics/test_predictions.xyz"
```

This produces predicted structures and per-config outputs for further analysis.
