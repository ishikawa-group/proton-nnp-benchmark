# SevenNet LAMMPS Workflow

This folder provides scripts to build LAMMPS with SevenNet support and run MD.

## Run Order

1. Build LAMMPS with SevenNet patch:

```bash
qsub run_00_build_lammps_sevennet.sh
```

2. Convert checkpoint to LAMMPS model:

```bash
qsub run_00_get_model.sh
```

3. Run LAMMPS:

```bash
qsub run_01_lammps_sevennet.sh
```

## Files

- `run_00_build_lammps_sevennet.sh` (build LAMMPS with SevenNet patch)
- `run_00_get_model.sh` (checkpoint → serial/parallel models)
- `run_01_lammps_sevennet.sh` (LAMMPS run)
- `in.sevennet` (LAMMPS input template)

## Notes

- Scripts default to latest via `src/model/04_sevennet/results/latest` and `src/simulation/04_sevennet_md/results/lammps/latest`.
- Optional override: set `FINETUNE_TAG=<timestamp>` in `run_00_get_model.sh`, and `RUN_TAG=<tag>` in `run_01_lammps_sevennet.sh`.
- Default structure path is `src/data/mlmd_structures/structure.data` (override with `STRUCTURE_DATA=/path/to/structure.data`).
- If you want parallel model, edit `in.sevennet` to use `pair_style e3gnn/parallel`.
