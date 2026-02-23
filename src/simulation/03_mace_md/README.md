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

## Notes

- Scripts default to the newest model via `src/model/03_mace/results/latest` and `src/simulation/03_mace_md/results/lammps/latest`.
- Optional override: set `FINETUNE_TAG=<timestamp>` for conversion and `RUN_TAG=<tag>` for LAMMPS run.
- Default structure path is `src/data/mlmd_structures/structure.data` (override with `STRUCTURE_DATA=/path/to/structure.data`).
- Ensure LAMMPS was built with ML-IAP.
