#!/usr/bin/env python3
"""Setup VASP AIMD tasks from relaxed structures."""
from pathlib import Path
from ase.io import read, write

# Paths
RELAX_DIR = Path("1_relax_tasks")
OUTPUT_DIR = Path("2_aimd_tasks")

# AIMD temperatures (K)
TEMPERATURES = [700, 800, 900, 1000, 1100, 1200]

# INCAR template (TEBEG/TEEND will be replaced)
INCAR_TEMPLATE = """# Y-doped BaZrO3 proton diffusion AIMD 
PREC = Normal
ENCUT = 400
EDIFF = 1E-4
NELM = 40
ALGO = VeryFast
LREAL = Auto

GGA = PE

IBRION = 0
NSW = 20000
POTIM = 0.5
TEBEG = TEMP_VALUE
TEEND = TEMP_VALUE
MDALGO = 2
SMASS = 0.5

AMIX = 0.4
BMIX = 1.0
MAXMIX = 20

LCHARG = .FALSE.
LWAVE = .FALSE.
LVTOT = .FALSE.
NWRITE = 1
NBLOCK = 1
KBLOCK = 100

ISYM = 0
ISIF = 2
IWAVPR = 11

NCORE = 4
"""

# KPOINTS content
KPOINTS_CONTENT = """Gamma
0
Gamma
1 1 1
0 0 0
"""

def setup_aimd_task(contcar: Path, task_dir: Path, temperature: int):
    """Setup single AIMD task from relaxed CONTCAR."""
    task_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy CONTCAR as POSCAR
    atoms = read(contcar, format='vasp')
    write(task_dir / 'POSCAR', atoms, format='vasp', vasp5=True, direct=False)
    
    # Write INCAR with temperature
    incar_content = INCAR_TEMPLATE.replace('TEMP_VALUE', str(temperature))
    with open(task_dir / 'INCAR', 'w') as f:
        f.write(incar_content)
    
    # Write KPOINTS
    with open(task_dir / 'KPOINTS', 'w') as f:
        f.write(KPOINTS_CONTENT)
    
    print(f"✓ {task_dir.name}")

def main():
    contcar_files = sorted(RELAX_DIR.glob("task_*/CONTCAR"))
    
    if not contcar_files:
        print("Error: No CONTCAR files found in relax/tasks/")
        print("Run relaxation calculations first")
        return
    
    print(f"Found {len(contcar_files)} relaxed structures")
    print(f"Temperatures: {TEMPERATURES}")
    print(f"Total tasks: {len(contcar_files) * len(TEMPERATURES)}")
    print("=" * 60)
    
    task_count = 0
    for contcar in contcar_files:
        struct_id = contcar.parent.name.replace("task_", "")
        
        for temp in TEMPERATURES:
            task_count += 1
            task_name = f"task_{struct_id}_{temp}K"
            task_dir = OUTPUT_DIR / task_name
            
            setup_aimd_task(contcar, task_dir, temp)
    
    print("=" * 60)
    print(f"Created {task_count} AIMD tasks in {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
