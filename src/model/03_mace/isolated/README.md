# Isolated-Atom E0 Workflow (Ba/Zr/Y/O/H)

Minimal workflow only:
- `run_01_isolated_sp.sh`
- `run_02_extract_e0s.sh`

Default isolated box is `25A` (configured in `prepare_isolated.py`).

## Run

```bash
cd /gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/03_mace/isolated
qsub -g tga-takuetsu run_01_isolated_sp.sh
./run_02_extract_e0s.sh
```

Output:
- `e0s.json`

Use in MACE:

```bash
--E0s=/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/03_mace/isolated/e0s.json
```
