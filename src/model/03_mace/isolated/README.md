# Isolated-Atom E0 Workflow (Ba/Zr/Y/O/H)

This folder prepares and runs isolated-atom VASP single-point calculations
to build `e0s.json` for MACE training.

## Files

- `prepare_isolated.py`: generate `tasks/atom_*` input folders.
- `run_01_isolated_sp.sh`: SGE array job to run 5 isolated calculations.
- `extract_e0s.py`: parse `OUTCAR` and write `e0s.json`.
- `run_02_extract_e0s.sh`: one-command extraction wrapper.
- `run_03_check_e0s_convergence.sh`: compare 20A vs 25A E0 values.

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
./run_02_extract_e0s.sh
```

This writes:
- `e0s.json`

Use in MACE:

```bash
--E0s=/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/03_mace/isolated/e0s.json
```

## 4) E0 Convergence Check (20A vs 25A)

Prepare two task sets:

```bash
python3 prepare_isolated.py --cell 20 --tasks-dir tasks_20A
python3 prepare_isolated.py --cell 25 --tasks-dir tasks_25A
```

Run VASP for both sets (same INCAR/POTCAR settings), then run:

```bash
./run_03_check_e0s_convergence.sh
```

Outputs:
- `e0s_20A.json`
- `e0s_25A.json`
- `e0s_convergence_report.txt`

## 4) E0 Convergence Check (20A vs 25A)

Prepare two task sets:

```bash
python3 prepare_isolated.py --cell 20 --tasks-dir tasks_20A
python3 prepare_isolated.py --cell 25 --tasks-dir tasks_25A
```

Run VASP for both sets (same INCAR/POTCAR settings), then run:

```bash
./run_03_check_e0s_convergence.sh
```

Outputs:
- `e0s_20A.json`
- `e0s_25A.json`
- `e0s_convergence_report.txt`

### Optional: Run 20A+25A in one array job

```bash
qsub -g tga-takuetsu run_01_isolated_sp_2cells.sh
```

This launches 10 tasks total:
- 5 tasks from `tasks_20A` (Ba, Zr, Y, O, H)
- 5 tasks from `tasks_25A` (Ba, Zr, Y, O, H)

## 5) Zr-only convergence (25/30/35A)

Run Zr-only array job (auto-generates tasks_25/30/35A internally):

```bash
qsub -g tga-takuetsu run_04_zr_convergence.sh
```

Extract report:

```bash
./run_05_extract_zr_convergence.sh
```

Output:
- `zr_convergence_report.txt`
