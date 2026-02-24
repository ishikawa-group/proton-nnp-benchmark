#!/bin/bash
#$ -cwd
#$ -l h_rt=00:10:00
#$ -N ts_cleanup_env

set -euo pipefail

WORK_DIR="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/simulation/05_torch_sim_md"
CONDA_ENVS_DIR="$WORK_DIR/.conda/envs"

ENV_NAMES=(
	ts312_mace
	ts312_fairchem
	ts312_sevennet
	ts312
)

echo "[CLEANUP] removing torch-sim envs/cache under: $WORK_DIR"
for env_name in "${ENV_NAMES[@]}"; do
	env_path="$CONDA_ENVS_DIR/$env_name"
	if [ -d "$env_path" ]; then
		echo "[CLEANUP] remove env: $env_name"
		rm -rf "$env_path"
	fi
done

rm -rf "$WORK_DIR/.cache" "$WORK_DIR/.tmp"

if [ -d "$CONDA_ENVS_DIR" ] && [ -z "$(ls -A "$CONDA_ENVS_DIR" 2>/dev/null)" ]; then
	rm -rf "$WORK_DIR/.conda"
fi

echo "[CLEANUP] done"
