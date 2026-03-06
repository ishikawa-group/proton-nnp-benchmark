# 02_nep_gpumd Usage

This folder runs NEP-based GPUMD MD jobs and provides GPUMDkit analysis scripts.

## MD output layout

Current output folder is:

- `src/simulation/02_nep_gpumd/results/<RUN_TAG>/`

For array jobs (`-t 1-4`), all tasks of the same submission are grouped under the same `RUN_TAG`.

## Submit examples

```bash
qsub -g tga-ishikawalab run_nep_gpumd_msd.sh
qsub -g tga-ishikawalab -v RUN_TAG=md1 run_nep_gpumd_msd.sh
qsub -g tga-ishikawalab -v RUN_TAG=md2 run_nep_gpumd_msd.sh
```

RDF-only production (same folder layout as MSD):

```bash
qsub -g tga-ishikawalab -v RUN_TAG=md_rdf_oh_01 run_nep_gpumd_rdf_oh.sh
qsub -g tga-ishikawalab -v RUN_TAG=md_rdf_yh_01 run_nep_gpumd_rdf_yh.sh
```

`run_nep_gpumd_rdf.sh` is kept as a compatibility wrapper and currently maps to OH.

## GPUMDkit setup behavior

`run_gpumdkit_analysis.sh` auto-prepares GPUMDkit in this priority:

1. `GPUMDKIT_BIN` (if provided and executable)
2. local `tools/GPUMDkit/gpumdkit.sh` (if exists)
3. temporary clone from GitHub for this job

## Run GPUMDkit analysis (qsub)

```bash
# default benchmark mode
# temp-level:  msd msd_all msd_conv sdc thermo
# global-level: arrhenius_d arrhenius_sigma
qsub -g tga-ishikawalab run_gpumdkit_analysis.sh md1

# RUN_TAG env is also supported
qsub -g tga-ishikawalab -v RUN_TAG=md1 run_gpumdkit_analysis.sh

# positional arg is also supported
qsub -g tga-ishikawalab run_gpumdkit_analysis.sh md1

# custom plot sets (when GPUMDKIT_ARGS is empty)
qsub -g tga-ishikawalab -v RUN_TAG=md1,TEMP_PLOT_SET='msd sdc rdf',GLOBAL_PLOT_SET='arrhenius_d' run_gpumdkit_analysis.sh

# custom gpumdkit args
qsub -g tga-ishikawalab -v RUN_TAG=md1,GPUMDKIT_ARGS='-plt train_test save' run_gpumdkit_analysis.sh
```

By default this script directly uses official GPUMDkit plot commands in each `T*K` folder (prefers `T*K/msd/` if present):

- `gpumdkit.sh -plt msd save`
- `gpumdkit.sh -plt msd_all save`
- `gpumdkit.sh -plt msd_conv save`
- `gpumdkit.sh -plt sdc save`
- `gpumdkit.sh -plt thermo save`

At `results/<RUN_TAG>/` level it also runs:

- `gpumdkit.sh -plt arrhenius_d save`
- `gpumdkit.sh -plt arrhenius_sigma save`

Generated figures are centrally collected to:

- `results/<RUN_TAG>/gpumdkit_plots/`

The script iterates over all `T*K` subfolders under `results/<RUN_TAG>/` and writes `gpumdkit_*.log` files.

## Key environment variables

- `RUN_TAG` (optional, overridden by positional arg)
- `GPUMDKIT_BIN` (optional override path to `gpumdkit.sh`)
- `GPUMD_path` (optional, required for some GPUMDkit operations)
- `TEMP_PLOT_SET` (default: `msd msd_all msd_conv sdc thermo`)
- `GLOBAL_PLOT_SET` (default: `arrhenius_d arrhenius_sigma`)
- `GPUMDKIT_ARGS` (optional custom args; if set, overrides default plot-set mode)
- `GPUMDKIT_REPO_URL` (optional clone URL for auto-setup)
- `GPUMDKIT_BRANCH` (optional branch, default: `main`)

## qsub scripts

- `run_gpumdkit_analysis.sh`
