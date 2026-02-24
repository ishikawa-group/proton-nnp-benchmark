#!/usr/bin/env python3
"""
Build MatterSim dataset from VASP outputs.
MatterSim expects extxyz with keys:
  energy (info), forces (arrays), stress (info, Voigt 6-component or 3x3)
"""
import argparse
import glob
import os
import random
import numpy as np
from ase.io import read, write


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input",           required=True)
    p.add_argument("--pattern",         default="task_*")
    p.add_argument("--output_dir",      default="data")
    p.add_argument("--sample_interval", type=int,   default=1)
    p.add_argument("--train_ratio",     type=float, default=0.9)
    p.add_argument("--test_ratio",      type=float, default=0.1)
    p.add_argument("--seed",            type=int,   default=42)
    return p.parse_args()


def to_mattersim_keys(atoms):
    """Map MACE-style REF_* labels to plain names expected by MatterSim."""
    if "REF_energy" in atoms.info:
        atoms.info["energy"] = atoms.info["REF_energy"]
    if "REF_stress" in atoms.info:
        # MatterSim expects stress in eV/Å³ as a 3×3 or 6-component array
        stress = np.array(atoms.info["REF_stress"])
        atoms.info["stress"] = stress
    if "REF_forces" in atoms.arrays:
        atoms.arrays["forces"] = atoms.arrays["REF_forces"]
    return atoms


def main():
    args = parse_args()
    random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    dirs = sorted(glob.glob(os.path.join(args.input, args.pattern)))
    if not dirs:
        raise SystemExit(f"No directories found: {args.input}/{args.pattern}")

    all_frames = []
    for d in dirs:
        vasprun = os.path.join(d, "vasprun.xml")
        outcar  = os.path.join(d, "OUTCAR")
        if os.path.exists(vasprun):
            frames = read(vasprun, index=":")
        elif os.path.exists(outcar):
            frames = read(outcar, index=":")
        else:
            continue
        all_frames.extend(frames[:: args.sample_interval])

    if not all_frames:
        raise SystemExit("No frames extracted.")

    all_frames = [to_mattersim_keys(a) for a in all_frames]
    random.shuffle(all_frames)

    n = len(all_frames)
    n_train = int(n * args.train_ratio)
    train_frames = all_frames[:n_train]
    test_frames  = all_frames[n_train:]

    write(os.path.join(args.output_dir, "train.xyz"), train_frames)
    write(os.path.join(args.output_dir, "test.xyz"),  test_frames)
    print(f"Total: {n}  Train: {len(train_frames)}  Test: {len(test_frames)}")
    print(f"Output: {args.output_dir}")


if __name__ == "__main__":
    main()
