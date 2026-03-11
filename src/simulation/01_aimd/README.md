# 01_aimd Analysis Deployment

This folder contains a unified **VASPKIT** setup+analysis script for AIMD outputs.

## Files

- `run_vaspkit_analysis.sh` — auto-setup VASPKIT + run analyses over AIMD task directories
- `vaspkit.in.template` — generic template for custom analyses

## 1) Setup behavior (automatic)

`run_vaspkit_analysis.sh` prepares VASPKIT in this priority:

1. `VASPKIT_BIN` (if provided and executable)
2. local `./vaspkit` link
3. system `vaspkit`
4. local `tools/VASPKIT/vaspkit`
5. auto-download tarball and install to `tools/VASPKIT`

## 2) Benchmark analyses (official VASPKIT tasks)

Default benchmark set in `run_vaspkit_analysis.sh`:

- `msd` → task `722` (Mean Squared Displacement Using FFT)
- `rdf` → task `725` (Pair Correlation Function from `PCDAT`)
- `vacf` → task `727` (Velocity Autocorrelation Function)
- `diffusion` → task `723` (Diffusion Coefficient & Ion Mobility from `MSD.dat`)

Task IDs above follow the current VASPKIT feature list (Molecular-Dynamics Kit).

## 3) Run batch analysis (qsub)

```bash
# default benchmark set: msd rdf vacf diffusion
qsub -g tga-ishikawalab run_vaspkit_analysis.sh

# single task directory (positional scope)
qsub -g tga-ishikawalab run_vaspkit_analysis.sh task_001

# custom AIMD root + benchmark set + task pattern
qsub -g tga-ishikawalab \
  -v AIMD_ROOT=/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/01_vasp/2_aimd_tasks,BENCHMARK_SET='msd rdf',TASK_GLOB=task_* \
  run_vaspkit_analysis.sh

# custom VASPKIT binary or tarball
qsub -g tga-ishikawalab \
  -v VASPKIT_BIN=/abs/path/to/vaspkit \
  run_vaspkit_analysis.sh

qsub -g tga-ishikawalab \
  -v VASPKIT_TARBALL=/abs/path/to/vaspkit.tar.gz \
  run_vaspkit_analysis.sh
```

Each task directory writes:

- `benchmark_vaspkit/<analysis>/vaspkit.log`

If `diffusion` is selected and `MSD.dat` is missing, the script automatically runs `msd` first.

## Key environment variables

- `AIMD_ROOT` (AIMD task root)
- `TASK_GLOB` (default: `task_*`)
- `RUN_SCOPE` (optional one-folder scope; positional arg has same effect)
- `BENCHMARK_SET` (default: `msd rdf vacf diffusion`)
- `VASPKIT_TASK_MSD` / `VASPKIT_TASK_RDF` / `VASPKIT_TASK_VACF` / `VASPKIT_TASK_DIFFUSION`
- `VASPKIT_BIN` / `VASPKIT_TARBALL` / `VASPKIT_DOWNLOAD_URL`

## qsub scripts

- `run_vaspkit_analysis.sh`
