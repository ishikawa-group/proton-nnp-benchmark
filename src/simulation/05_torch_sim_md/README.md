# 05_torch_sim_md — TorchSim MD (MACE / FairChem / SevenNet)

Use [TorchSim](https://github.com/TorchSim/torch-sim) to run NVT-MD and compute
proton MSD for three torch models used in this benchmark.

## Supported models

| Key        | Package         | Notes                      |
| ---------- | --------------- | -------------------------- |
| `mace`     | `mace-torch`    | MACE-MP-0 foundation model |
| `fairchem` | `fairchem-core` | eSEN / UMA                 |
| `sevennet` | `sevenn`        | SevenNet-0                 |

## Output layout

```
results/
  mace/
    T700K/   msd.out  thermo.out  gpumd_msd.log
    T850K/
    T1000K/
    T1150K/
  fairchem/
    T700K/ ...
```

## Quick start

```bash
# Install
pip install torch-sim-atomistic mace-torch

# Single run (test)
python run_torch_sim_msd.py --model mace --temp 700 --steps 1000

# Production — 3 models × 4 temperatures (SGE array job)
qsub -g tga-takuetsu run_torch_sim_msd.sh

# Production — split by model
qsub -g tga-takuetsu run_mace_msd.sh
qsub -g tga-takuetsu run_fairchem_msd.sh
qsub -g tga-takuetsu run_sevennet_msd.sh

Notes:
- `run_mace_msd.sh` first tries `model/03_mace/results/latest/*.model` as finetuned checkpoint.
- If no checkpoint is found, it falls back to the MACE foundation model.
```

## Key environment variables

| Variable    | Default                                | Description                    |
| ----------- | -------------------------------------- | ------------------------------ |
| `MODEL`     | (required)                             | One of: mace/fairchem/sevennet |
| `TEMP`      | (required)                             | Temperature in K               |
| `N_STEPS`   | `4000000`                              | MD steps (0.5 fs → 2 ns)       |
| `MODEL_XYZ` | `../../data/mlmd_structures/model.xyz` | Input structure                |
