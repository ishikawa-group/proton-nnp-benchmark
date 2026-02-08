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

- Update `<timestamp>` in scripts to your actual finetune output directory.
- Update `structure.data` with your LAMMPS data file.
- Ensure LAMMPS was built with ML-IAP.
