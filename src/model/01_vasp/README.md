# VASP Workflow for DFT Training Dataset Generation

Complete workflow for Y-doped BaZrO3 (+H) system: relaxation → AIMD → FPS sampling → single point calculations.

## Workflow Overview

```
1_relax → 2_aimd → 2.5_merge → 3_fps_soap → 4_single_point
   ↓         ↓         ↓            ↓            ↓
 CONTCAR   XDATCAR  merged.extxyz  selected    DFT dataset
                                structures
```

## Files Structure

```
01_vasp/
├── 1_relax.py                  # Setup relaxation tasks
├── run_1_relax.sh              # Run relaxation
├── 2_aimd.py                   # Setup AIMD tasks from CONTCAR
├── run_2_aimd.sh               # Run AIMD
├── 3_fps_soap.py               # FPS sampling with SOAP descriptors
├── run_3_fps.sh                # Run FPS sampling
├── 4_single_point.py           # Setup single point calculations
├── run_4_single_point.sh       # Run single point calculations
└── README.md                   # This file

# Output directories (created automatically)
├── 1_relax_tasks/              # Relaxation tasks
│   ├── task_001/
│   ├── task_002/
│   └── ...
├── 2_aimd_tasks/               # AIMD tasks
│   ├── task_001_700K/
│   ├── task_001_800K/
│   └── ...
├── 2_aimd_merged.extxyz        # Merged AIMD trajectories
├── 3_fps_results/              # FPS selected structures
│   └── YYYY-MM-DD-HH-MM-SS/
│       └── BaZrYOH/
│           └── updated_ref_structures_*.xyz
└── 4_single_point_tasks/       # Single point calculations
    ├── task_00001/
    ├── task_00002/
    └── ...
```

## Step-by-Step Usage

### Step 1: Geometry Relaxation

**Purpose**: Optimize initial structures  
**Input**: `../../data/aimd_structures/POSCAR_*`  
**Output**: `1_relax_tasks/task_*/CONTCAR`

```bash
qsub run_1_relax.sh
```

**Parameters**:

- 4 structures
- 4 parallel tasks
- ENCUT = 520 eV
- EDIFFG = -0.02 eV/Å
- K-points: 2×2×2 Γ-centered

---

### Step 2: Ab Initio Molecular Dynamics (AIMD)

**Purpose**: Generate MD trajectories at multiple temperatures  
**Input**: `1_relax_tasks/task_*/CONTCAR`  
**Output**: `2_aimd_tasks/task_*_XXXK/XDATCAR`

```bash
qsub run_2_aimd.sh
```

**Config-driven options**:

`2_aimd.py` can read `configs/metadata.yaml` for temperatures, timestep, duration, and save interval:

```bash
python 2_aimd.py --config ../../configs/metadata.yaml
```

**Parameters**:

- 8 temperatures: 500, 600, 700, 800, 900, 1000, 1100, 1200 K
- 32 tasks total (4 structures × 8 temperatures)
- 10 ps per simulation (20,000 steps × 0.5 fs)
- NVT ensemble (Nosé-Hoover thermostat)
- ENCUT = 400 eV
- K-points: Γ-point only

**Trajectory save interval**:

- 5 fs (via `NBLOCK`, derived from `POTIM`)

---

### Step 2.5: Merge AIMD Trajectories

**Purpose**: Combine all AIMD trajectories into single file  
**Input**: `2_aimd_tasks/task_*/XDATCAR`  
**Output**: `2_aimd_merged.extxyz`

```bash
qsub run_2.5_merge.sh
```

Or run directly:

```bash
python 2.5_merge_aimd.py
```

```

**Details**:

- Reads all XDATCAR files from AIMD tasks
- Merges into single XYZ file
- Reports statistics (total frames, file size)
- Fast execution (~1-2 minutes, 4 cores)

---

### Step 3: Farthest Point Sampling (FPS)

**Purpose**: Select diverse structures from merged AIMD trajectories  
**Input**: `2_aimd_merged.extxyz`  
**Output**: `3_fps_results/*/updated_ref_structures_*.xyz`

```bash
qsub run_3_fps.sh
```

**Process**:

1. Load merged trajectory file
2. Compute SOAP descriptors for all structures
3. FPS sampling with similarity threshold < 0.95

**Parameters**:

- SOAP: r_cut=6.0 Å, n_max=8, l_max=6
- Threshold: 0.95
- CPU cores: 160

---

### Step 4: Single Point Calculations

**Purpose**: Calculate accurate energies and forces for training dataset  
**Input**: `selected.extxyz` (recommended) or `3_fps_results/*/updated_ref_structures_*.xyz`  
**Output**: `4_single_point_tasks/task_*/OUTCAR`

```bash
# Use selected.extxyz if present (preferred), otherwise FPS results
python 4_single_point.py

# Then update NTASKS in run_4_single_point.sh and submit
qsub run_4_single_point.sh
```

**Parameters**:

- IBRION = -1 (single point)
- NSW = 0 (no ionic steps)
- ENCUT = 520 eV
- K-points: 2×2×2 Γ-centered

**Extract labeled dataset**:

(To be added when model-specific extraction is finalized)

---

## POTCAR Configuration

All scripts use consistent POTCAR order matching POSCAR:

```bash
Ba_sv → Zr_sv → Y_sv → O → H
```

This matches the element order in POSCAR files from `data/aimd_structures/`.

---

## Output Data Format

### Training Dataset Structure

After Step 4, extract training data from OUTCAR files:

```python
from ase.io import read

# Read structure with energy and forces
atoms = read('4_single_point_tasks/task_00001/OUTCAR')
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
```

---

## Resource Requirements

| Step            | CPU       | Time   | Memory | Notes         |
| --------------- | --------- | ------ | ------ | ------------- |
| 1. Relax        | 160 cores | 24 hrs | -      | 4 parallel    |
| 2. AIMD         | 160 cores | 48 hrs | -      | 6 parallel    |
| 3. FPS          | 160 cores | 12 hrs | ~32 GB | CPU intensive |
| 4. Single Point | 160 cores | 24 hrs | -      | 10 parallel   |

**Total estimated time**: ~5-7 days (depending on queue)

---

## Monitoring Progress

```bash
# Check job status
qstat

# Monitor specific task
tail -f 1_relax_tasks/task_001/vasp.log
tail -f 2_aimd_tasks/task_001_700K/vasp.log
tail -f 4_single_point_tasks/task_00001/vasp.log

# Check FPS progress
tail -f 3_fps_results/YYYY-MM-DD-HH-MM-SS/total.log
```

---

## Notes

1. **AIMD trajectory merge**: Automatically done in `run_3_fps.sh`
2. **FPS utils.py**: Required for FPS script (logging, HDF5 functions)
3. **Task numbering**:
   - Relax: task_001 to task_004
   - AIMD: task_001_700K to task_004_1200K
   - Single point: task_00001 to task_NNNNN (depends on FPS)
4. **NTASKS placeholder**: Update in `run_4_single_point.sh` after running `4_single_point.py`

---

## Troubleshooting

**Problem**: No CONTCAR files found in Step 2  
**Solution**: Ensure Step 1 completed successfully. Check `1_relax_tasks/task_*/CONTCAR` exist.

**Problem**: FPS finds no structures  
**Solution**: Check XDATCAR files exist in `2_aimd_tasks/`. Verify AIMD completed.

**Problem**: POTCAR error  
**Solution**: Element order must be Ba Zr Y O H. Check POSCAR header.

**Problem**: Memory issues in FPS  
**Solution**: Reduce batch_size in `run_3_fps.sh` (default: 100 → 50)
