"""Random 50-configuration held-out set; the other 450 form the common training pool.

Input:  runs/02_dft_dataset/dft_labels.extxyz
Output: runs/02_dft_dataset/{train_pool, holdout}.extxyz
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse

import numpy as np
from ase.io import read, write

from parameters import DATASET, FILES


def split_holdout(labels: Path, train_out: Path, holdout_out: Path, n_holdout: int, seed: int):
    """Held-out set drawn without replacement; the rest is the training pool."""
    frames = read(labels, ":")
    hold = set(np.random.default_rng(seed).choice(len(frames), size=n_holdout, replace=False).tolist())
    write(train_out, [a for i, a in enumerate(frames) if i not in hold], format="extxyz")
    write(holdout_out, [a for i, a in enumerate(frames) if i in hold], format="extxyz")
    return len(frames) - len(hold), len(hold)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=str(FILES["dft_labels"]))
    ap.add_argument("--train-out", default=str(FILES["train_pool"]))
    ap.add_argument("--holdout-out", default=str(FILES["holdout"]))
    args = ap.parse_args(argv)
    sp = DATASET["split"]
    n_train, n_hold = split_holdout(Path(args.labels), Path(args.train_out), Path(args.holdout_out),
                                    sp["n_holdout"], sp["seed"])
    print(f"training pool {n_train}, held-out {n_hold}")


if __name__ == "__main__":
    main()
