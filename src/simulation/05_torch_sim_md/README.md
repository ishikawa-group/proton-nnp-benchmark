# 05_torch_sim_md — Universal MLIP Benchmark via TorchSim

Use [TorchSim](https://github.com/TorchSim/torch-sim) to run NVT-MD and compute
proton MSD for multiple MLIP models under a unified Python API.

## Supported models

| Key         | Package           | Notes                      |
| ----------- | ----------------- | -------------------------- |
| `mace`      | `mace-torch`      | MACE-MP-0 foundation model |
| `fairchem`  | `fairchem-core`   | eSEN / UMA                 |
| `sevennet`  | `sevenn`          | SevenNet-0                 |
| `orb`       | `orb-models`      | ORB v2                     |
| `mattersim` | `mattersim`       | MatterSim-v1-1M            |
| `graph-pes` | `graph-pes`       | graph-PES                  |
| `metatomic` | `metatomic-torch` | metatomic                  |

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
  ...
```

## Quick start

```bash
# Install
pip install torch-sim-atomistic mace-torch

# Single run (test)
python run_torch_sim_msd.py --model mace --temp 700 --steps 1000

# Production — all models × 4 temperatures (SGE array job)
qsub -g tga-takuetsu run_torch_sim_msd.sh
```

## Key environment variables

| Variable    | Default                                | Description                |
| ----------- | -------------------------------------- | -------------------------- |
| `MODEL`     | (required)                             | Model key from table above |
| `TEMP`      | (required)                             | Temperature in K           |
| `N_STEPS`   | `4000000`                              | MD steps (0.5 fs → 2 ns)   |
| `MODEL_XYZ` | `../../data/mlmd_structures/model.xyz` | Input structure            |
