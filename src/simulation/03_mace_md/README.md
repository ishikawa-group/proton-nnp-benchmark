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

3. Prepare fixed LAMMPS structure data:

```bash
qsub run_01_prepare_structure.sh
```

4. Run LAMMPS on GPU:

```bash
qsub run_02_lammps_mace.sh
```

## Files

- `build_00_lammps_mliap.sh` (compile GPU LAMMPS with ML-MACE)
- `run_01_convert_mliap.sh` (export `model-lammps.pt`)
- `run_01_prepare_structure.sh` (convert `model.xyz` -> `model/structure.data`)
- `run_02_lammps_mace.sh` (LAMMPS GPU run)
- `in.mace` (LAMMPS input template)

## Output rule

- Converted model output: `src/simulation/03_mace_md/results/<RUN_TAG>/`
- Fixed model path used by MD: `src/simulation/03_mace_md/model/model-lammps.pt`
- Fixed structure path used by MD: `src/simulation/03_mace_md/model/structure.data`

## Naming control

- `FINETUNE_TAG` selects the source finetune folder under `src/model/03_mace/results/` (default: `latest`).
- `RUN_TAG` controls the output folder name (default: `latest`).

Example:

`RUN_TAG` controls output folder under `src/simulation/03_mace_md/results/<RUN_TAG>/`.

Run LAMMPS with the same tag:

```bash
qsub -g tga-takuetsu -v RUN_TAG=md6 run_02_lammps_mace.sh
```

`run_02_lammps_mace.sh` always reads model from:
`src/simulation/03_mace_md/model/model-lammps.pt`
so you only need to set `RUN_TAG` for output folders.

## Recommended practice

- Use a new `RUN_TAG` for each rerun to keep results isolated.
- Keep `STRUCTURE_DATA` fixed to `src/simulation/03_mace_md/model/structure.data` unless testing another structure.
- Ensure LAMMPS is built with ML-MACE GPU support before running `run_02_lammps_mace.sh`.
- If needed, pin MACE package in conversion step with `MACE_TORCH_VERSION` (default `0.3.14`).
- Build script requests `gpu_1=1` because KOKKOS CUDA compile uses GPU-node toolchain/modules.
- Current run script uses single-GPU mode (`-k on g 1 -sf kk`) which is the recommended stable setting.
- `run_02_lammps_mace.sh` is an array job (`-t 1-4`) mapped to `700/850/1000/1150 K`.
