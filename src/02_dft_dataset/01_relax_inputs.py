"""VASP inputs for the position-only relaxation of the four 41-atom cells.

Input:  runs/01_structures/aimd_initial/POSCAR_00[1-4]
Output: runs/02_dft_dataset/relax/cfg_00[1-4]/{POSCAR, INCAR, KPOINTS}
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
    ap.add_argument("--cells", default=str(FILES["aimd_initial"]))
    ap.add_argument("--out", default="runs/02_dft_dataset/relax")
    args = ap.parse_args(argv)
    incar = {**DATASET["common"], **DATASET["relax"]}
    for poscar in sorted(Path(args.cells).glob("POSCAR_???")):
        write_task(Path(args.out) / poscar.name.replace("POSCAR_", "cfg_"), read(poscar), incar,
                   DATASET["kpoints"], "position-only relaxation, fixed cell")
    print(f"relaxation inputs written to {args.out}")


if __name__ == "__main__":
    main()
