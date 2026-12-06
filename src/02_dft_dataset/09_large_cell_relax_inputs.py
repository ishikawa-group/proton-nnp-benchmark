"""VASP inputs for the fixed-cell relaxation of the two 328-atom arrangements.

Production and alternative Y/H arrangements, Ba64Zr56Y8O192H8 in the
16.768 A cell; same PBE settings as the small cells, Gamma point.
Input:  runs/01_structures/md_{production,alt_arrangement}/model_H
Output: runs/02_dft_dataset/large_cell_relax/{production,alt_arrangement}/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse

from ase.io import read

from parameters import DATASET
from vasp_files import write_task


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--structures", default="runs/01_structures")
    ap.add_argument("--out", default="runs/02_dft_dataset/large_cell_relax")
    args = ap.parse_args(argv)
    incar = {**DATASET["common"], **DATASET["relax"]}
    for which in ("production", "alt_arrangement"):
        atoms = read(Path(args.structures) / f"md_{which}" / "model_H", format="vasp")
        write_task(Path(args.out) / which, atoms, incar, DATASET["large_cell_relax"]["kpoints"],
                   f"fixed-cell relaxation, 328-atom {which} arrangement")
    print(f"large-cell relaxation inputs written to {args.out}")


if __name__ == "__main__":
    main()
