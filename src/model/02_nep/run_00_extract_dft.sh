#!/bin/bash
#$ -cwd
#$ -l h_rt=01:00:00
#$ -l cpu_4=1
#$ -N extract_dft

module purge
module load python/3.11

# Paths
OUTCAR_PATH="../01_vasp/4_single_point_tasks"

echo "Extracting DFT data from VASP OUTCAR files..."
python 00_get_nep_dataset.py "$OUTCAR_PATH" "train.xyz"

echo "Extraction completed. train.xyz created in current directory."
