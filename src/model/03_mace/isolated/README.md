# Isolated-Atom E0 Workflow (Ba/Zr/Y/O/H)

This folder prepares and runs isolated-atom VASP single-point calculations
to build `e0s.json` for MACE training.

## Files

- `prepare_isolated.py`: generate `tasks/atom_*` input folders.
- `run_01_isolated_sp.sh`: SGE array job to run 5 isolated calculations.
- `extract_e0s.py`: parse `OUTCAR` and write `e0s.json`.

## 1) Prepare tasks

```bash
cd /gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/03_mace/isolated
python3 prepare_isolated.py
```

## 2) Run VASP

```bash
qsub -g tga-takuetsu run_01_isolated_sp.sh
```

## 3) Extract E0s

```bash
python3 extract_e0s.py --tasks-dir tasks --output e0s.json
```

This writes:
- `e0s.json`

Use in MACE:

```bash
--E0s=/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/03_mace/isolated/e0s.json
```

