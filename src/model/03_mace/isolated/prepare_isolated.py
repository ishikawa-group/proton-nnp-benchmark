#!/usr/bin/env python3
from pathlib import Path

ELEMENTS = ["Ba", "Zr", "Y", "O", "H"]
CELL = 20.0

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


def poscar(element: str) -> str:
    return f"""{element}_isolated
1.0
{CELL:.6f} 0.000000 0.000000
0.000000 {CELL:.6f} 0.000000
0.000000 0.000000 {CELL:.6f}
{element}
1
Direct
0.500000 0.500000 0.500000
"""


def main() -> None:
    root = Path(__file__).resolve().parent
    tasks = root / "tasks"
    tasks.mkdir(parents=True, exist_ok=True)

    for i, element in enumerate(ELEMENTS, start=1):
        d = tasks / f"atom_{i:02d}_{element}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "INCAR").write_text(INCAR)
        (d / "KPOINTS").write_text(KPOINTS)
        (d / "POSCAR").write_text(poscar(element))

    print(f"Prepared {len(ELEMENTS)} isolated-atom tasks in: {tasks}")


if __name__ == "__main__":
    main()

