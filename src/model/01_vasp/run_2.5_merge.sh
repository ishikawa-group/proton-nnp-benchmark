#!/bin/bash
#$ -cwd
#$ -l cpu_4=1
#$ -l h_rt=00:30:00
#$ -N merge_aimd

module purge
module load python/3.11

echo "Merging AIMD trajectories..."
python3 2.5_merge_aimd.py

echo "Merge completed"
