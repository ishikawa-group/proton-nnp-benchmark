# proton-nnp-benchmark

Benchmarking workflow for proton diffusion in Y-doped BaZrO3 (BYZ/BZY), comparing VASP-DFT data with finetuned NNPs (NEP, SevenNet, MACE). The core pipeline is:

```
bulk/proton structures → VASP relax → AIMD → merge trajectories
→ FPS+SOAP selection → VASP single-point (DFT dataset)
→ finetune NEP/SevenNet/MACE → MD simulations → benchmark analysis
```

---

## Repository Layout

```
src/
  data/                    # Structure generation and CIF/POSCAR inputs
  model/
    01_vasp/              # DFT workflow: relax → AIMD → FPS+SOAP → single-point
    02_nep/               # NEP dataset extraction + finetune
    03_mace/              # MACE dataset extraction + finetune
    04_sevennet/          # SevenNet finetune + evaluation + LAMMPS deploy
  simulation/
    03_mace_md/           # MD analysis scripts
    04_sevennet_md/       # LAMMPS deploy helper
result/                   # Outputs, plots, analyses
docs/manuscript/          # Paper draft and figures
```

---

## Pipeline (Concrete Steps)

### 0. Build Doped Bulk Structures

Use CIF/POSCAR templates under `src/data/` to construct doped/protonated bulk.

Entry points:

- `src/data/build_bulk_doped.py`
- `src/data/generate_bulk_doped_structures.py`
- `src/data/build_initial_structures.py` (config-driven, recommended)

### 1. VASP DFT Dataset Generation

All DFT tasks live in `src/model/01_vasp/`.

Run order:

1. Relaxation
2. AIMD at multiple temperatures
3. Merge AIMD trajectories
4. FPS+SOAP selection
5. Single-point DFT for training labels

Details and scripts: `src/model/01_vasp/README.md`

### 2. Extract DFT Dataset

Convert VASP outputs to model-specific datasets.

- NEP: `src/model/02_nep/00_get_nep_dataset.py`
- MACE: `src/model/03_mace/00_get_mace_dataset.py`
- Dataset split: (to be added when model-specific extraction is finalized)
- SevenNet: use extxyz/OUTCAR directly as needed

### 3. Finetune NNPs

Model-specific finetuning scripts:

- NEP: `src/model/02_nep/01_nep_finetune.py`
- MACE: `src/model/03_mace/run_01_mace_finetune.sh`
- SevenNet: `src/model/04_sevennet/01_sevennet_finetune.py`

### 4. MD Simulations

Use finetuned models for MD runs (LAMMPS or native).

Helpers:

- SevenNet deploy: `src/simulation/04_sevennet_md/deploy_lammps.sh`
- MACE analysis: `src/simulation/03_mace_md/analyze_proton_diffusion.py`

### 5. Benchmark Analysis

Compare across VASP/NEP/SevenNet/MACE:

- Energy/force parity
- Diffusion coefficients and Arrhenius fits
- MSD/VACF/RDF and microscopic transport analysis
- Temperature dependence and model-to-model ranking

Outputs are stored under `result/`.

---

## Protocol Documents

- `docs/pipeline/data_protocol.md`
- `docs/pipeline/dataset_split.md`
- `docs/pipeline/benchmark_protocol.md`

Configs:

- `configs/metadata.yaml`

Progress log:

- `docs/pipeline/progress.md`

---

## Notes

- POSCAR element order used across the pipeline: `Ba Zr Y O H`
- AIMD sampling uses FPS+SOAP to reduce bias and ensure structure diversity.
- Scripts expect a VASP-like cluster environment (qsub), adapt if running locally.

---

## Contact

Maintainer: Long Yang  
Supervisor: Prof. Atsushi Ishikawa
