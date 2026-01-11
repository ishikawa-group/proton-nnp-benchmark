#!/usr/bin/env python3
"""Setup VASP single point calculations from FPS selected structures."""
from pathlib import Path
from ase.io import read, write
import glob

# Paths
FPS_RESULTS_DIR = Path("3_fps_results")
OUTPUT_DIR = Path("4_single_point_tasks")

# INCAR for single point calculation
INCAR_CONTENT = """# Single point calculation for training dataset
PREC = Accurate
ENCUT = 520
EDIFF = 1E-6

IBRION = -1
NSW = 0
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

def setup_single_point_task(atoms, task_dir: Path):
    """Setup single VASP single point calculation."""
    task_dir.mkdir(parents=True, exist_ok=True)
    
    # Write POSCAR
    write(task_dir / 'POSCAR', atoms, format='vasp', vasp5=True, direct=False)
    
    # Write INCAR
    with open(task_dir / 'INCAR', 'w') as f:
        f.write(INCAR_CONTENT)
    
    # Write KPOINTS
    with open(task_dir / 'KPOINTS', 'w') as f:
        f.write(KPOINTS_CONTENT)
    
    print(f"✓ {task_dir.name}")

def main():
    # Find FPS selected structures
    fps_xyz_files = list(FPS_RESULTS_DIR.glob("*/updated_ref_structures_*.xyz"))
    
    if not fps_xyz_files:
        print("Error: No FPS selected structures found")
        print(f"Looking in: {FPS_RESULTS_DIR}")
        return
    
    print(f"Found {len(fps_xyz_files)} FPS result files")
    
    # Read all selected structures
    all_structures = []
    for fps_file in fps_xyz_files:
        structures = read(fps_file, index=':')
        all_structures.extend(structures)
        print(f"Read {len(structures)} structures from {fps_file.name}")
    
    print(f"\nTotal structures for single point calculation: {len(all_structures)}")
    print("=" * 60)
    
    # Setup tasks
    for i, atoms in enumerate(all_structures, 1):
        task_name = f"task_{i:05d}"
        task_dir = OUTPUT_DIR / task_name
        setup_single_point_task(atoms, task_dir)
    
    print("=" * 60)
    print(f"Created {len(all_structures)} single point tasks in {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
