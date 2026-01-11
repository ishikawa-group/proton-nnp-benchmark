# SevenNet Fine-tuning and Deployment

This directory contains scripts for fine-tuning SevenNet models and deploying them for LAMMPS simulations.

## Overview

Based on the SevenNet tutorial, this workflow includes:

1. **Fine-tuning** - Transfer learning from pretrained SevenNet-0
2. **Evaluation** - Model validation with parity plots
3. **EOS Calculation** - Equation of state analysis
4. **LAMMPS Deployment** - Model conversion for MD simulations

## Installation

```bash
pip install sevenn
```

## Scripts

### 1. Fine-tuning (`train_finetune.py`)

Fine-tune SevenNet-0 on your dataset with trainable shift/scale for faster convergence.

**Usage:**

```bash
python train_finetune.py \
    --data_files data1.extxyz data2.extxyz \
    --work_dir ./output \
    --pretrained 7net-0 \
    --train_ratio 0.25 \
    --valid_size 10 \
    --batch_size 4 \
    --lr 0.004 \
    --epochs 10
```

**Or use shell script:**

```bash
chmod +x run_finetune.sh
./run_finetune.sh
```

**Arguments:**

- `--data_files`: Training data files (extxyz, OUTCAR, etc.)
- `--work_dir`: Output directory for checkpoints
- `--pretrained`: Pretrained model (`7net-0` or checkpoint path)
- `--train_ratio`: Fraction of data for training (default: 0.25)
- `--valid_size`: Number of validation samples (default: 10)
- `--batch_size`: Batch size (default: 4)
- `--lr`: Learning rate (default: 0.004)
- `--epochs`: Number of training epochs (default: 10)

**Output:**

- `checkpoint_fine_tuned.pth` - Fine-tuned model checkpoint
- `sevenn_data/train.pt` - Preprocessed graph data
- Training logs with error metrics

### 2. Evaluation (`evaluate_model.py`)

Evaluate model on test trajectory and generate parity plots.

**Usage:**

```bash
python evaluate_model.py \
    --trajectory test_md.extxyz \
    --checkpoint checkpoint_fine_tuned.pth \
    --output_dir ./evaluation
```

**Or use shell script:**

```bash
chmod +x run_evaluate.sh
./run_evaluate.sh
```

**Arguments:**

- `--trajectory`: Test trajectory file (extxyz format)
- `--checkpoint`: Model checkpoint path
- `--output_dir`: Output directory

**Output:**

- `metrics.txt` - RMSE values for energy, force, stress
- `*_parity.png` - Parity plots (energy/force/stress)

### 3. EOS Calculation (`calculate_eos.py`)

Calculate equation of state curve.

**Usage:**

```bash
python calculate_eos.py \
    --structure eos.extxyz \
    --checkpoint checkpoint_fine_tuned.pth \
    --output_dir ./eos_results \
    --fmax 0.02 \
    --strain_range -0.05 0.05 \
    --num_points 11
```

**Or use shell script:**

```bash
chmod +x run_eos.sh
./run_eos.sh
```

**Arguments:**

- `--structure`: Structure file with DFT EOS data
- `--checkpoint`: Model checkpoint path
- `--output_dir`: Output directory
- `--fmax`: Force convergence criterion (default: 0.02)
- `--strain_range`: Strain range for EOS (default: -0.05 0.05)
- `--num_points`: Number of EOS points (default: 11)

**Output:**

- `eos_curve.png` - EOS curve comparison (DFT vs NNP)
- `eos_structures.extxyz` - Strained structures
- `eos_data.npz` - Numerical EOS data

### 4. LAMMPS Deployment (`deploy_lammps.sh`)

Deploy fine-tuned model for LAMMPS simulations.

**Usage:**

```bash
chmod +x deploy_lammps.sh
./deploy_lammps.sh
```

This creates:

- **Serial model** - For single-GPU MD
- **Parallel model** - For multi-GPU MD

**Output:**

```
deployed_models/
├── serial/
│   └── deployed_serial.pt
└── parallel/
    ├── 0.pt
    ├── 1.pt
    ├── 2.pt
    ├── 3.pt
    └── 4.pt
```

## LAMMPS Usage

### Single-GPU MD

```lammps
units       metal
atom_style  atomic
pair_style  e3gnn
pair_coeff  * * deployed_models/serial/deployed_serial.pt Ba Zr O Y H
```

### Multi-GPU MD

```lammps
units       metal
atom_style  atomic
pair_style  e3gnn/parallel
pair_coeff  * * 5 deployed_models/parallel Ba Zr O Y H
```

Replace `Ba Zr O Y H` with your chemical species in order.

### With D3 Dispersion Correction

```lammps
pair_style hybrid/overlay e3gnn d3 9000 1600 damp_bj pbe
pair_coeff * * e3gnn deployed_models/serial/deployed_serial.pt Ba Zr O Y H
pair_coeff * * d3 Ba Zr O Y H
```

## LAMMPS Build Instructions

### Requirements

- LAMMPS version: `stable_2Aug2023_update3`
- CUDA-aware OpenMPI (optional but recommended)

### Build Steps

```bash
# Clone LAMMPS
git clone https://github.com/lammps/lammps.git lammps_sevenn \
    --branch stable_2Aug2023_update3 --depth=1

# Patch LAMMPS with SevenNet
sevenn patch_lammps ./lammps_sevenn

# Optional: Add GPU-D3 support
sevenn patch_lammps ./lammps_sevenn --d3

# Build
cd ./lammps_sevenn
mkdir build && cd build
cmake ../cmake -DCMAKE_PREFIX_PATH=`python -c 'import torch;print(torch.utils.cmake_prefix_path)'`
make -j4

# Create symlink
ln -s $(pwd)/lmp $HOME/.local/bin/lmp
```

## Example Workflow

```bash
# 1. Fine-tune model
./run_finetune.sh

# 2. Evaluate model
./run_evaluate.sh

# 3. Calculate EOS
./run_eos.sh

# 4. Deploy for LAMMPS
./deploy_lammps.sh

# 5. Run LAMMPS simulation
mpirun -np 4 lmp -in input.lammps
```

## Data Format

Training data should include:

- **Structures**: Atomic positions and cell parameters
- **DFT energy**: Total energy (stored in `info['DFT_energy']` for extxyz)
- **DFT forces**: Atomic forces (stored in `arrays['DFT_forces']`)
- **DFT stress**: Stress tensor (stored in `info['DFT_stress']`)

Example extxyz format:

```
416
Lattice="10.0 0.0 0.0 0.0 10.0 0.0 0.0 0.0 10.0" Properties=species:S:1:pos:R:3 DFT_energy=-1732.5 DFT_stress="0.1 0.2 0.3 0.0 0.0 0.0" pbc="T T T"
Ba 0.0 0.0 0.0
...
```

## Key Features

### Fine-tuning Advantages

- **Data efficiency**: Only 25% of data needed compared to training from scratch
- **Trainable shift/scale**: Faster convergence by making energy shifts trainable
- **Transfer learning**: Leverages SevenNet-0's knowledge from MPtraj dataset

### Performance Metrics

The tutorial shows fine-tuning achieves:

- Energy RMSE: ~0.001 eV/atom
- Force RMSE: ~0.1 eV/Å
- Stress RMSE: ~1 kbar

After 10 epochs with only 42 training samples.

## Troubleshooting

### LAMMPS Build Issues

**MKL_INCLUDE_DIR NOT-FOUND:**

```bash
cmake ../cmake -DMKL_INCLUDE_DIR=/tmp ...
```

**Undefined reference errors:**

- Check `$LD_LIBRARY_PATH` includes PyTorch libraries
- Verify ABI compatibility between LAMMPS and PyTorch

**Parallel MD subdomain error:**
Use LAMMPS `processors` and `fix balance` commands to ensure all subdomains contain atoms.

### Training Issues

**Out of memory:**

- Reduce `--batch_size`
- Use gradient accumulation
- Reduce cutoff radius

**Poor convergence:**

- Increase `--epochs`
- Adjust `--lr`
- Check data quality

## References

- [SevenNet Paper](https://arxiv.org/abs/2305.05577)
- [SevenNet GitHub](https://github.com/MDIL-SNU/SevenNet)
- [SevenNet Documentation](https://sevenn.readthedocs.io/)

## Citation

If you use SevenNet, please cite:

```bibtex
@article{park2023sevennet,
  title={SevenNet: Scalable EquiVariance-Enabled Neural Network},
  author={Park, Yutack and Kim, Jaesun and Han, Seungwu},
  journal={arXiv preprint arXiv:2305.05577},
  year={2023}
}
```
