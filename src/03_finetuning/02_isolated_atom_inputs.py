"""VASP inputs for the isolated-atom reference energies (E0s) used by MACE.

One spin-polarized atom of each element in a cubic box, with the PBE settings of
the DFT dataset (FINETUNE["mace"]["isolated_atoms"] in parameters.py).
Output: runs/03_finetuning/mace/isolated_atoms/atom_0x_<element>/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse

from ase import Atoms

from constants import ELEMENTS
from parameters import DATASET, FINETUNE
from vasp_files import write_task


def main(argv=None):
    p = FINETUNE["mace"]["isolated_atoms"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/03_finetuning/mace/isolated_atoms")
    args = ap.parse_args(argv)
    incar = {**DATASET["common"], **p["incar"]}
    L = p["cell"]
    for i, element in enumerate(ELEMENTS, start=1):
        atoms = Atoms(element, positions=[[L / 2] * 3], cell=[L, L, L], pbc=True)
        write_task(Path(args.out) / f"atom_{i:02d}_{element}", atoms, incar, p["kpoints"],
                   f"isolated {element} atom")
    print(f"isolated-atom inputs written to {args.out}")


if __name__ == "__main__":
    main()
