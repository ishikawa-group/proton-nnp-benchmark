# VASP Geometry Relaxation

Geometry optimization for Y-doped BaZrO3 (+H) structures.

## Files

- `INCAR`: Relaxation parameters
- `KPOINTS`: 2×2×2 Γ-centered mesh for 2×2×2 supercell (~8.4 Å)
- `setup_tasks.py`: Generate task directories from POSCAR files
- `run_relax.sh`: Grid Engine batch script

## Usage

```bash
# Submit to cluster
qsub run_relax.sh

# Check status
qstat

# Monitor progress
tail -f tasks/task_001/vasp.log
```

## Parameters

**Cell**: 2×2×2 supercell of BaZrO3, ~41 atoms  
**K-points**: 2×2×2 Γ-centered  
**ENCUT**: 520 eV  
**Convergence**: EDIFFG = -0.02 eV/Å  
**Smearing**: Gaussian (ISMEAR=0, SIGMA=0.05)

## Structure

```
relax/
├── INCAR
├── KPOINTS
├── setup_tasks.py
├── run_relax.sh
└── tasks/
    ├── task_001/
    │   ├── POSCAR
    │   ├── INCAR
    │   ├── KPOINTS
    │   └── POTCAR (generated)
    └── ...
```
