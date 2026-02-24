# 05_torch_sim_md — TorchSim MD (MACE / FairChem / SevenNet / ORB)

Use [TorchSim](https://github.com/TorchSim/torch-sim) to run NVT-MD and compute
proton MSD for torch models used in this benchmark.

## Supported models

| Key        | Package         | Notes                      |
| ---------- | --------------- | -------------------------- |
| `mace`     | `mace-torch`    | MACE-MP-0 foundation model |
| `fairchem` | `fairchem-core` | eSEN / UMA                 |
| `sevennet` | `sevenn`        | SevenNet-0                 |
| `orb`      | `orb-models`    | ORB-v3 family              |

## Output layout

```text
results/
  mace/
    T700K/   msd.out  thermo.out  gpumd_msd.log
    T850K/
    T1000K/
    T1150K/
  fairchem/
    T700K/ ...
```

Default outputs per run:

- `optimized.xyz` (pre-MD FIRE optimization result)
- `opt.log` (FIRE optimization log)
- `trajectory.extxyz` (default `--traj-format extxyz`)
- `msd.out`, `diffusion.out`

## Quick start

```bash
# Single run (test)
python run_torch_sim_msd.py --model mace --temp 700 --steps 1000 --timestep 0.0005 --traj-format extxyz

# Disable pre-optimization (if needed)
python run_torch_sim_msd.py --model mace --temp 700 --preopt-steps 0

# (Default) output extxyz trajectory only
python run_torch_sim_msd.py --model mace --temp 700

# Production — split by model
qsub -g tga-takuetsu run_mace_msd.sh
qsub -g tga-takuetsu run_fairchem_msd.sh
qsub -g tga-takuetsu run_sevennet_msd.sh
qsub -g tga-takuetsu run_orb_msd.sh
```

Notes:

- Run scripts auto-create a shared local conda prefix and install missing dependencies on first run.
- `run_mace_msd.sh` first tries `model/03_mace/results/latest/*.model` as finetuned checkpoint.
- `run_fairchem_msd.sh` first tries checkpoint files under `model/05_fairchem/results/latest`.
- `run_sevennet_msd.sh` first tries `model/04_sevennet/results/latest/run/checkpoint_best.pth`.
- If no checkpoint is found (or checkpoint load fails), it falls back to the package pretrained model.
- MD now performs a FIRE pre-optimization by default before dynamics.
- Default pre-optimization threshold is `--preopt-fmax 0.01` eV/Å.
- Qsub scripts use `--traj-freq 200` and `--thermo-freq 50`.
