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

3. Prepare fixed LAMMPS structure data:

```bash
qsub run_00_prepare_structure.sh
```

4. Run LAMMPS:

```bash
qsub run_01_lammps_sevennet.sh
```

## Files

- `run_00_build_lammps_sevennet.sh` (build LAMMPS with SevenNet patch)
- `run_00_get_model.sh` (checkpoint → serial/parallel models)
- `run_00_prepare_structure.sh` (convert `model.xyz` -> `model/structure.data`)
- `run_01_lammps_sevennet.sh` (LAMMPS run)
- `in.sevennet` (LAMMPS input template)

## Output rule

- Exported model output: `src/simulation/04_sevennet_md/results/<RUN_TAG>/`
- Fixed model path used by MD: `src/simulation/04_sevennet_md/model/serial.pt`
- Fixed structure path used by MD: `src/simulation/04_sevennet_md/model/structure.data`

## Naming control

- `FINETUNE_TAG` selects the source finetune folder under `src/model/04_sevennet/results/` (default: `latest`).
- `RUN_TAG` controls the output folder name (default: `latest`).

Example:

```bash
qsub -v FINETUNE_TAG=latest,RUN_TAG=sevennet_md_test_01 run_00_get_model.sh
```

## Recommended practice

- Use a new `RUN_TAG` for each rerun to keep results isolated.
- Keep `STRUCTURE_DATA` fixed to `src/simulation/04_sevennet_md/model/structure.data` unless testing another structure.
- If you need parallel deployment, edit `in.sevennet` to use `pair_style e3gnn/parallel`.
- Build script assumes `sevennet_env` already exists and contains `sevenn` + `torch`.
- Build step follows official patch path (`sevenn patch_lammps`) with compatibility fallback.
