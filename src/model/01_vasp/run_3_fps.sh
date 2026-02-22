#!/bin/bash
#$ -cwd
#$ -l cpu_80=1
#$ -l h_rt=24:00:00
#$ -N fps_sampling

module purge

python3 -m venv .venv_fps
source .venv_fps/bin/activate
python -m pip install -U pip
python -m pip install numpy scipy scikit-learn matplotlib ase dscribe psutil h5py

# Run FPS sampling
echo "Running FPS sampling..."
python3 3_fps_soap.py \
    --ref '' \
    --cand 2_aimd_merged.extxyz \
    --n_jobs 80 \
    --batch_size 100 \
    --r_cut 6.0 \
    --n_max 8 \
    --l_max 6 \
    --threshold 0.94 \
    --adaptive_temp_quota \
    --target_total_k 500 \
    --quota_alpha 0.7 \
    --dynamic_species \
    --plot_2d \
    --plot_stride 20 \
    --save_dir 3_fps_results

echo "FPS sampling completed"
deactivate
rm -rf .venv_fps
