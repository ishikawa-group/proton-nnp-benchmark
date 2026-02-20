#!/bin/bash
#$ -cwd
#$ -l cpu_40=1
#$ -l h_rt=12:00:00
#$ -N fps_sampling

module purge

python3 -m venv .venv_fps
source .venv_fps/bin/activate
python -m pip install -U pip
python -m pip install numpy scipy numba scikit-learn matplotlib ase dscribe psutil h5py

# Run FPS sampling
echo "Running FPS sampling..."
python3 3_fps_soap.py \
    --ref '' \
    --cand 2_aimd_merged.extxyz \
    --n_jobs 160 \
    --batch_size 100 \
    --r_cut 6.0 \
    --n_max 8 \
    --l_max 6 \
    --threshold 0.94 \
    --max_fps_rounds 400 \
    --dynamic_species \
    --plot_2d \
    --plot_stride 20 \
    --save_dir 3_fps_results

echo "FPS sampling completed"
deactivate
rm -rf .venv_fps
