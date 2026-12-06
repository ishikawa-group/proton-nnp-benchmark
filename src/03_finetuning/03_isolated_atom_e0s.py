"""Collect the isolated-atom energies into e0s.json (keyed by atomic number, for MACE).

Input:  runs/03_finetuning/mace/isolated_atoms/atom_*/OUTCAR
Output: runs/03_finetuning/mace/e0s.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import json

from ase.data import atomic_numbers
from ase.io import read

from parameters import FILES


def collect_e0s(tasks: Path):
    e0s = {}
    for d in sorted(tasks.glob("atom_*_*")):
        element = d.name.split("_")[-1]
        atoms = read(d / "OUTCAR", format="vasp-out")
        e0s[str(atomic_numbers[element])] = atoms.get_potential_energy(force_consistent=True)   # TOTEN
    return e0s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="runs/03_finetuning/mace/isolated_atoms")
    ap.add_argument("--out", default=str(FILES["e0s"]))
    args = ap.parse_args(argv)
    e0s = collect_e0s(Path(args.tasks))
    Path(args.out).write_text(json.dumps(e0s, indent=2) + "\n")
    print(e0s)


if __name__ == "__main__":
    main()
