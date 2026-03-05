# MACE LAMMPS (GPU, ML-MACE) Workflow

This folder contains scripts to build GPU-enabled LAMMPS (ACEsuit `mace` branch) and run MACE in LAMMPS using `pair_style mace`.

## Run Order

1. Build GPU LAMMPS with ML-MACE + KOKKOS/CUDA:

```bash
qsub build_00_lammps_mliap.sh
```

2. Export finetuned MACE model for LAMMPS:

```bash
qsub run_01_convert_mliap.sh
```

3. Run LAMMPS on GPU:

```bash
qsub run_02_lammps_mace.sh
```

## Files

- `build_00_lammps_mliap.sh` (compile GPU LAMMPS with ML-MACE)
- `run_01_convert_mliap.sh` (export `model-lammps.pt`)
- `run_02_lammps_mace.sh` (LAMMPS GPU run)
- `in.mace` (LAMMPS input template)

## Output rule

- Converted model output: `src/simulation/03_mace_md/results/lammps/<RUN_TAG>/`

## Naming control

- `FINETUNE_TAG` selects the source finetune folder under `src/model/03_mace/results/` (default: `latest`).
- `RUN_TAG` controls the output folder name (default: `latest`).

Example:

`RUN_TAG` controls output folder under `src/simulation/03_mace_md/results/lammps/<RUN_TAG>/`.

Run LAMMPS with the same tag:

```bash
qsub -v RUN_TAG=mace_md_test_01,GPU_COUNT=1,NP=1,TEMP_LIST="700 850 1000 1150" run_02_lammps_mace.sh
```

## Recommended practice

- Use a new `RUN_TAG` for each rerun to keep results isolated.
- Keep `STRUCTURE_DATA` fixed to `src/data/mlmd_structures/structure.data` unless testing another structure.
- Ensure LAMMPS is built with ML-MACE GPU support before running `run_02_lammps_mace.sh`.
- If needed, pin MACE package in conversion step with `MACE_TORCH_VERSION` (default `0.3.14`).
- Build script requests `gpu_1=1` because KOKKOS CUDA compile uses GPU-node toolchain/modules.
- Current run script uses single-GPU mode (`-k on g 1 -sf kk`) which is the recommended stable setting.
- Multi-temperature runs are supported via `TEMP_LIST` (default: `700 850 1000 1150`).
