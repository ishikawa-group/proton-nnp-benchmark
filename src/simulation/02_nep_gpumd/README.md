# 02_nep_gpumd Usage

This folder runs NEP-based GPUMD MD jobs.

## Output rule

Default output folder is:

- `src/simulation/02_nep_gpumd/results/md/job_<JOB_ID>/`

For array jobs (`-t 1-4`), all tasks of the same submission share the same `JOB_ID` output folder.

## Naming control

You can override the output folder name by setting `RUN_TAG`.

Example:

```bash
qsub -v RUN_TAG=msd_test_01 run_nep_gpumd_msd.sh
```

Then output goes to:

- `src/simulation/02_nep_gpumd/results/md/msd_test_01/`

## Recommended practice

- For routine runs: do not set `RUN_TAG` (use `JOB_ID` default).
- For manual reruns: use a new `RUN_TAG` each time to avoid accidental overwrite.
- If reusing the same `RUN_TAG`, clean old folder first.

## Key environment variables

- `FINETUNE_TAG` (default: `latest`)
- `MODEL_XYZ` (default: `src/data/mlmd_structures/model.xyz`)
- `RUN_TAG` (default: `job_<JOB_ID>`)
