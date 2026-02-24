#!/usr/bin/env python3
import argparse
from pathlib import Path

ELEMENTS = ["Ba", "Zr", "Y", "O", "H"]

INCAR = """SYSTEM = isolated_atom
ENCUT  = 520
PREC   = Accurate
EDIFF  = 1E-6
ISMEAR = 0
SIGMA  = 0.05
ISPIN  = 2
MAGMOM = 1
ALGO   = Normal
LASPH  = .TRUE.
LREAL  = .FALSE.
ISYM   = 0
NSW    = 0
IBRION = -1
ISIF   = 2
LWAVE  = .FALSE.
LCHARG = .FALSE.
"""

KPOINTS = """Gamma
0
Gamma
1 1 1
0 0 0
"""


def poscar(element: str, cell: float) -> str:
    return f"""{element}_isolated
1.0
{cell:.6f} 0.000000 0.000000
0.000000 {cell:.6f} 0.000000
0.000000 0.000000 {cell:.6f}
{element}
1
Direct
0.500000 0.500000 0.500000
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", type=float, default=25.0, help="Cubic cell length in Angstrom")
    parser.add_argument("--tasks-dir", default="tasks", help="Output tasks directory")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    tasks = root / args.tasks_dir
    tasks.mkdir(parents=True, exist_ok=True)

    for i, element in enumerate(ELEMENTS, start=1):
        d = tasks / f"atom_{i:02d}_{element}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "INCAR").write_text(INCAR)
        (d / "KPOINTS").write_text(KPOINTS)
        (d / "POSCAR").write_text(poscar(element, args.cell))

    print(f"Prepared {len(ELEMENTS)} isolated-atom tasks in: {tasks} (cell={args.cell:.1f} A)")


if __name__ == "__main__":
    main()
