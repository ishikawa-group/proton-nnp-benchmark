#!/bin/bash
#$ -cwd
#$ -l cpu_4=1
#$ -l h_rt=01:00:00
#$ -N gpumd_plots

# Usage: qsub run_00_gpumd_plots.sh /path/to/gpumd/output
# If no arg is given, uses current directory.

if [ -n "$1" ]; then
  TARGET_DIR="$1"
else
  TARGET_DIR="$(pwd)"
fi

# GPUMDkit must be in PATH
if ! command -v gpumdkit.sh >/dev/null 2>&1; then
  echo "gpumdkit.sh not found in PATH. Activate your GPUMDkit environment."
  exit 1
fi

cd "$TARGET_DIR" || exit 1

gpumdkit.sh -plt thermo save
gpumdkit.sh -plt msd save
gpumdkit.sh -plt rdf save
gpumdkit.sh -plt arrhenius_d save
