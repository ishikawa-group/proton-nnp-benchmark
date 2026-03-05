# MACE LAMMPS (ML-IAP) Workflow

This folder contains scripts to build LAMMPS with ML-IAP and run MACE models in LAMMPS.

## Run Order

1. Build LAMMPS with ML-IAP:

```bash
qsub build_00_lammps_mliap.sh
```

2. Convert MACE model to MLIAP format:

```bash
qsub run_01_convert_mliap.sh
```

3. Run LAMMPS with MACE model:

```bash
qsub run_02_lammps_mace.sh
```

## Files

- `build_00_lammps_mliap.sh` (compile LAMMPS with ML-IAP)
- `run_01_convert_mliap.sh` (MACE -> MLIAP conversion)
- `run_02_lammps_mace.sh` (LAMMPS run)
- `in.mace` (LAMMPS input template)

## Output rule

- Converted model output: `src/simulation/03_mace_md/results/lammps/<RUN_TAG>/`

## Naming control

- `FINETUNE_TAG` selects the source finetune folder under `src/model/03_mace/results/` (default: `latest`).
- `RUN_TAG` controls the output folder name (default: `latest`).

Example:

```bash
qsub -v FINETUNE_TAG=latest,RUN_TAG=mace_md_test_01 run_01_convert_mliap.sh
```

Run LAMMPS with the same tag:

```bash
qsub -v RUN_TAG=mace_md_test_01,NP=4 run_02_lammps_mace.sh
```

## Recommended practice

- Use a new `RUN_TAG` for each rerun to keep results isolated.
- Keep `STRUCTURE_DATA` fixed to `src/data/mlmd_structures/structure.data` unless testing another structure.
- Ensure LAMMPS is built with ML-IAP before running `run_02_lammps_mace.sh`.
- If needed, pin MACE package in conversion step with `MACE_TORCH_VERSION` (default `0.3.14`).
