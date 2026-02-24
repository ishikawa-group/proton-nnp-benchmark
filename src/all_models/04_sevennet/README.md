# SevenNet Fine-tuning and Evaluation

This directory aligns with the official SevenNet CLI workflow: dataset (graph_build) → finetune (train) → evaluate (inference).

## Installation

```bash
pip install sevenn
```

## Step 0: Dataset (from VASP OUTCAR)

We reuse the dataset generator in `03_mace` to create extxyz splits:

```bash
qsub run_00_get_dataset.sh
```

Outputs:

- `data/train.xyz`
- `data/test.xyz`

## Step 1: Finetune + Evaluate (single script)

This repo combines training and inference in one job:

```bash
qsub run_01_sevennet_finetune.sh
```

Outputs are saved under:

```
result/sevennet/finetune/<timestamp>/
  checkpoints/
  sevenn_data/
  logs/
  input.yaml
  inference_results/
```

And a stable link is refreshed every run:

```
result/sevennet/finetune/latest
```

## Scripts in this repo

- `run_00_get_dataset.sh` (OUTCAR → train/test extxyz)
- `run_01_sevennet_finetune.sh` (preset → graph_build → train → inference, timestamped output)
