#!/usr/bin/env python3
"""
Build metatomic dataset from VASP outputs.
Metatomic uses the MACE backend for training, so the dataset format
is the same as MACE: extxyz with REF_energy / REF_forces / REF_stress keys.
"""
import argparse
import glob
import os
import random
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

    # Keep MACE-compatible REF_* keys — metatomic finetune uses mace_run_train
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
