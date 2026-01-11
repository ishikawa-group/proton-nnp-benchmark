# VASP Ab Initio Molecular Dynamics (AIMD)

10 ps NVT simulations at multiple temperatures for Y-doped BaZrO3 (+H).

## Workflow

1. **Relaxation** → Obtain CONTCAR from `relax/tasks/`
2. **AIMD Setup** → Copy CONTCAR → POSCAR, generate tasks for each temperature
3. **Run AIMD** → 10 ps NVT at 700, 800, 900, 1000, 1100, 1200 K

## Files

- `INCAR`: AIMD parameters (NVT, Nosé-Hoover)
- `KPOINTS`: Γ-point only (sufficient for large supercell MD)
- `setup_aimd_tasks.py`: Generate AIMD tasks from relaxed structures
- `run_aimd.sh`: Grid Engine batch script

## Usage

```bash
# After relaxation is complete
cd src/model/01_vasp/aimd
qsub run_aimd.sh

# Check status
qstat

# Monitor
tail -f tasks/task_001_700K/vasp.log
```

## Parameters

**Temperature**: 700, 800, 900, 1000, 1100, 1200 K  
**Duration**: 10 ps (20,000 steps × 0.5 fs)  
**Time step**: 0.5 fs  
**Thermostat**: Nosé-Hoover (MDALGO=2)  
**K-points**: Γ-point only  
**ENCUT**: 400 eV (relaxed for MD efficiency)

## Task Structure

```
aimd/
├── INCAR
├── KPOINTS
├── setup_aimd_tasks.py
├── run_aimd.sh
└── tasks/
    ├── task_001_700K/
    ├── task_001_800K/
    ├── ...
    ├── task_004_1200K/
    └── ...
```

**Total tasks**: 4 structures × 6 temperatures = 24 tasks
