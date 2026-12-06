"""VASP single-point inputs for the 500 FPS-selected structures.

Input:  runs/02_dft_dataset/selected.extxyz
Output: runs/02_dft_dataset/single_point/sp_00001 ... sp_00500
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse

from ase.io import read

from parameters import DATASET, FILES
from vasp_files import write_task


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selected", default=str(FILES["selected"]))
    ap.add_argument("--out", default="runs/02_dft_dataset/single_point")
    args = ap.parse_args(argv)
    incar = {**DATASET["common"], **DATASET["single_point"]}
    for i, atoms in enumerate(read(args.selected, ":"), 1):
        write_task(Path(args.out) / f"sp_{i:05d}", atoms, incar, DATASET["kpoints"], "single-point label")
    print(f"single-point inputs written to {args.out}")


if __name__ == "__main__":
    main()
