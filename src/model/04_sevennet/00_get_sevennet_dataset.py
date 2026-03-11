#!/usr/bin/env python3
import argparse
import glob
import os
import random

from ase.io import read, write


def parse_args():
    p = argparse.ArgumentParser(description="Build SevenNet dataset from VASP outputs")
    p.add_argument("--input", required=True, help="Base directory containing VASP task_* dirs")
    p.add_argument("--pattern", default="task_*", help="Directory glob pattern")
    p.add_argument("--output_dir", default="data", help="Output directory")
    p.add_argument("--sample_interval", type=int, default=1, help="Sampling interval")
    p.add_argument("--train_ratio", type=float, default=0.9, help="Train ratio")
    p.add_argument("--test_ratio", type=float, default=0.1, help="Test ratio")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    return p.parse_args()


def to_sevennet_keys(atoms):
    # Prefer explicit REF_* labels if present.
    if "REF_energy" in atoms.info:
        atoms.info["energy"] = float(atoms.info["REF_energy"])
    if "REF_stress" in atoms.info:
        atoms.info["stress"] = atoms.info["REF_stress"]
    if "REF_forces" in atoms.arrays:
        atoms.arrays["forces"] = atoms.arrays["REF_forces"]

    # Fallback to calculator results if labels are missing.
    if "energy" not in atoms.info:
        try:
            atoms.info["energy"] = float(atoms.get_potential_energy())
        except Exception:
            pass
    if "forces" not in atoms.arrays:
        try:
            atoms.arrays["forces"] = atoms.get_forces()
        except Exception:
            pass
    if "stress" not in atoms.info:
        try:
            atoms.info["stress"] = atoms.get_stress(voigt=True)
        except Exception:
            pass
    # Avoid extxyz key collision with calculator results during write.
    atoms.calc = None
    return atoms


def validate_labeled(frames):
    missing_e, missing_f = 0, 0
    for a in frames:
        if "energy" not in a.info:
            missing_e += 1
        if "forces" not in a.arrays:
            missing_f += 1
    return missing_e, missing_f


def main():
    args = parse_args()
    random.seed(args.seed)

    dirs = sorted(glob.glob(os.path.join(args.input, args.pattern)))
    if not dirs:
        raise SystemExit(f"No directories found: {args.input}/{args.pattern}")

    all_frames = []
    for d in dirs:
        vasprun = os.path.join(d, "vasprun.xml")
        outcar = os.path.join(d, "OUTCAR")
        if os.path.exists(vasprun):
            frames = read(vasprun, index=":")
        elif os.path.exists(outcar):
            frames = read(outcar, index=":")
        else:
            continue
        all_frames.extend(frames[:: args.sample_interval])

    if not all_frames:
        raise SystemExit("No frames were extracted from input directories.")

    all_frames = [to_sevennet_keys(a) for a in all_frames]

    missing_e, missing_f = validate_labeled(all_frames)
    if missing_e > 0 or missing_f > 0:
        raise SystemExit(
            f"Generated unlabeled dataset: missing energy in {missing_e}/{len(all_frames)} "
            f"and forces in {missing_f}/{len(all_frames)} frames. "
            "Check input source; it must come from labeled DFT outputs (OUTCAR/vasprun)."
        )

    n_total = len(all_frames)
    n_train = int(n_total * args.train_ratio)
    train_frames = all_frames[:n_train]
    test_frames = all_frames[n_train:]

    os.makedirs(args.output_dir, exist_ok=True)
    train_path = os.path.join(args.output_dir, "train.extxyz")
    test_path = os.path.join(args.output_dir, "valid.extxyz")
    write(train_path, train_frames, format="extxyz")
    write(test_path, test_frames, format="extxyz")

    print(f"Saved train: {train_path} ({len(train_frames)} frames)")
    print(f"Saved valid: {test_path} ({len(test_frames)} frames)")

    # Quick sanity check of in-memory keys.
    if train_frames:
        sample = train_frames[0]
        print(f"Sample info keys: {sorted(sample.info.keys())}")
        print(f"Sample array keys: {sorted(sample.arrays.keys())}")

    # Critical sanity check: read back from disk as extxyz and verify labels exist.
    test0 = read(test_path, index=0, format="extxyz")
    print(f"Readback test info keys: {sorted(test0.info.keys())}")
    print(f"Readback test array keys: {sorted(test0.arrays.keys())}")


if __name__ == "__main__":
    main()
