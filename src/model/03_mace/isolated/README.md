# Isolated-Atom E0 Workflow (Ba/Zr/Y/O/H)

Minimal workflow only:

- `run_01_isolated_sp.sh`
- `run_02_extract_e0s.sh`

Default isolated box is `25A` (configured in `prepare_isolated.py`).

## Run

```bash
cd /gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/03_mace/isolated
qsub -g tga-takuetsu run_01_isolated_sp.sh
qsub -g tga-ishikawalab run_02_extract_e0s.sh
```

Output:

- `e0s.json` (MACE-compatible: atomic-number keys, e.g. `"56"` for Ba)

Use in MACE:

```bash
--E0s=/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/03_mace/isolated/e0s.json
```

Note: `mace_run_train` expects atomic-number keys in the E0 JSON. This workflow writes that format directly.
