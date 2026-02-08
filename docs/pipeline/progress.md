# Pipeline Progress Tracker

This file records stage-by-stage implementation status and decisions. Update after each stage.

---

## Stage 0: Initial Structures

Status: DONE

Outputs:
- `src/data/aimd_structures/POSCAR_###`
- `src/data/aimd_structures/POSCAR_###.json`

Notes:
- Supercell: 2x2x2
- Y doping: 12.5% (1 Y in 2x2x2)
- Proton count equals Y count
- Config source: `configs/metadata.yaml`

---

## Stage 1: VASP Relaxation

Status: TODO

Inputs:
- `src/data/aimd_structures/POSCAR_*`

Outputs:
- `src/model/01_vasp/1_relax_tasks/task_*/CONTCAR`

Notes:
- INCAR/KPOINTS in `src/model/01_vasp/1_relax.py`

---

## Stage 2: VASP AIMD

Status: IN_PROGRESS

Inputs:
- `src/model/01_vasp/1_relax_tasks/task_*/CONTCAR`

Outputs:
- `src/model/01_vasp/2_aimd_tasks/task_*_TK/XDATCAR`

Notes:
- Temperatures: 500-1200 K
- 10 ps, 0.5 fs, NVT
- Save interval: 5 fs (NBLOCK)
- Config: `configs/metadata.yaml`

---

## Stage 3: AIMD Merge to extxyz

Status: DONE

Inputs:
- `src/model/01_vasp/2_aimd_tasks/task_*/XDATCAR`

Outputs:
- `src/model/01_vasp/2_aimd_merged.extxyz`

Notes:
- Tool: `src/model/01_vasp/aimd_to_extxyz.py`

---

## Stage 4: Event Detection

Status: DONE

Inputs:
- `src/model/01_vasp/2_aimd_merged.extxyz`

Outputs:
- `02_selection/events.csv`
- `02_selection/event_pool.extxyz`

Notes:
- Transfer: nearest O changes
- Reorientation: angle >= 60 deg
- Window: +/- 100 fs
- Tool: (not used; FPS-only path)

---

## Stage 5: FPS + Selection

Status: READY

Inputs:
- `2_aimd_merged.extxyz`
- `event_pool.extxyz`

Outputs:
- `selected.extxyz` (<= 500 frames)

Notes:
- 60 frames per temperature
- 40 FPS + 20 event
- FPS tool: `src/model/01_vasp/3_fps_soap.py`
- Merge tool: (not used; FPS-only path)

---

## Stage 6: DFT Single Point

Status: READY

Inputs:
- `selected.extxyz`

Outputs:
- `labeled.extxyz`

Notes:
- Energies + forces
- Tools: (to be added when model-specific extraction is finalized)

---

## Stage 7: Dataset Split

Status: READY

Inputs:
- `labeled.extxyz`

Outputs:
- `train.extxyz`, `val.extxyz`

Notes:
- 9:1 split
- block-based per temperature
- Tool: (to be added when model-specific extraction is finalized)

---

## Stage 8: Model Export

Status: READY

Inputs:
- `train.extxyz`, `val.extxyz`

Outputs:
- NEP: `train.xyz`, `test.xyz`
- MACE: `train.xyz`, `val.xyz`
- SevenNet: `train.extxyz`, `val.extxyz`

Tools:
- (to be added when model-specific extraction is finalized)

---

## Stage 9: Finetune

Status: READY

Notes:
- NEP/MACE/SevenNet

---

## Stage 10: MLMD + Benchmark

Status: READY

Outputs:
- Diffusion metrics
- Arrhenius
- RDF/MSD/VAF
