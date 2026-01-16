#!/usr/bin/env python3
"""Prepare NEP training files: train.xyz(no split) and nep.in."""
import sys
import shutil
from pathlib import Path
from ase.io import read, write


def create_nep_in(nep_model_path):
    """Create nep.in for fine-tuning."""
    restart_file = "nep.restart"
    nep_in = f"""# Fine-tuning NEP89 for BaZrO3+H surface
fine_tune  {nep_model_path} {restart_file}
type       5 Ba Zr Y O H
#type       4 Ba Zr O H

# Fixed parameters from NEP89 (cannot be changed)
version    4
zbl        2
cutoff     6 5
n_max      4 4
basis_size 8 8
l_max      4 2 1
neuron     80

# Training parameters (can be adjusted)
lambda_1   0.1
lambda_e   1
lambda_f   4
lambda_v   0.05
batch      5000
population 50
generation 30000
save_potential 5000 0 1
"""
    Path("nep.in").write_text(nep_in)


def copy_train(train_xyz):
    """Write all structures to train.xyz without splitting."""
    structures = read(train_xyz, ":", format="extxyz")
    write("train.xyz", structures, format="extxyz")


def main():
    train_xyz = sys.argv[1] if len(sys.argv) > 1 else "train.xyz"
    nep_model = sys.argv[2] if len(sys.argv) > 2 else "nep89_20250409.txt"
    nep_restart = sys.argv[3] if len(sys.argv) > 3 else "nep89_20250409.restart"

    copy_train(train_xyz)
    create_nep_in(nep_model)

    if Path(nep_restart).exists():
        shutil.copy(nep_restart, "nep.restart")


if __name__ == "__main__":
    main()