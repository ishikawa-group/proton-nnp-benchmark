#!/usr/bin/env python3
"""Setup VASP relaxation tasks."""
from pathlib import Path
from ase.io import read, write

# Paths
POSCAR_DIR = Path("../../data/aimd_structures")
OUTPUT_DIR = Path("1_relax_tasks")

# INCAR content
INCAR_CONTENT = """# Geometry optimization for Y-doped BaZrO3 (+H)
PREC = Accurate
ENCUT = 520
EDIFF = 1E-6
EDIFFG = -0.02

IBRION = 2
NSW = 200
ISIF = 2 
ISYM = 0

ALGO = Normal
ISMEAR = 0
SIGMA = 0.05

LREAL = .FALSE.
LWAVE = .FALSE.
LCHARG = .FALSE.

NCORE = 4
"""

# KPOINTS content
KPOINTS_CONTENT = """Automatic mesh
0
Gamma
2 2 2
0 0 0
"""

def setup_task(poscar: Path, task_dir: Path):
    """Setup single VASP task with POSCAR, INCAR, KPOINTS."""
    task_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy POSCAR
    atoms = read(poscar, format='vasp')
    write(task_dir / 'POSCAR', atoms, format='vasp', vasp5=True, direct=False)
    
    # Write INCAR
    with open(task_dir / 'INCAR', 'w') as f:
        f.write(INCAR_CONTENT)
    
    # Write KPOINTS
    with open(task_dir / 'KPOINTS', 'w') as f:
        f.write(KPOINTS_CONTENT)
    
    print(f"✓ {task_dir.name}")

def main():
    # Ignore metadata sidecars such as POSCAR_001.json
    poscar_files = sorted(p for p in POSCAR_DIR.glob("POSCAR_*") if p.suffix == "")
    print(f"Found {len(poscar_files)} structures in {POSCAR_DIR}")
    
    for i, poscar in enumerate(poscar_files, 1):
        setup_task(poscar, OUTPUT_DIR / f"task_{i:03d}")
    
    print(f"\nCreated {len(poscar_files)} tasks in {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
