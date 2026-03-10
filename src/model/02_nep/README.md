# NEP (Neuroevolution Potential) Training

Fine-tune NEP potential using DFT data from VASP calculations.

## Workflow

```
01_vasp/4_single_point_tasks → 00_extract → 01_finetune → 02_plot
         OUTCAR files           train.xyz      nep.txt      results
```

## Prerequisites

1. Complete VASP single point calculations (01_vasp Step 4)
2. GPUMD installed (for NEP training)
3. Pretrained NEP model (e.g., NEP89)

## Files

- `00_get_nep_dataset.py` - Extract DFT data from OUTCAR to XYZ format
- `run_00_extract_dft.sh` - Run extraction
- `01_nep_finetune.py` - Prepare NEP training files (nep.in, train.xyz)
- `run_01_nep_finetune.sh` - Run NEP fine-tuning (timestamped output)
- `run_02_plot_results.sh` - Plot with GPUMDkit (takes result dir)
- `run_00_bulid_gpumd.sh` - Build GPUMD from source (optional)

## Usage

### Step 0: Extract DFT Data

```bash
qsub run_00_extract_dft.sh
```

**Input**: `../01_vasp/4_single_point_tasks/task_*/OUTCAR`  
**Output**: `train.xyz` (NEP-compatible format with energy, forces, virial)

---

### Step 1: NEP Fine-tuning (timestamped)

```bash
qsub run_01_nep_finetune.sh
```

This creates:

```
/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/02_nep/results/<timestamp>/
  train.xyz
  nep.in
  nep.restart
  nep.log
  nep.txt
```

Also updates a stable link:

```
/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/02_nep/results/latest
```

---

### Step 2: Plot Results

```bash
qsub run_02_plot_results.sh /gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/02_nep/results/<timestamp>
```

You can also pass `.../results/latest` directly.

Plots are saved under:

```
<timestamp>/plots/
```

---

## Configuration

### Extraction Settings

In `00_get_nep_dataset.py`:

```python
dataset = vasp2nep(
    criterion="OUTCAR",          # File to search for
    test_data_frames=0,          # No test set (use all for training)
    path="../01_vasp/4_single_point_tasks",
    config_type=True,            # Include configuration type
    include_VDW=True,            # Include van der Waals
    if_virial=True,              # Include stress/virial
    if_weight=True,              # Use weights
    weight_value=1.0,            # Weight value
    seed=1000                    # Random seed
)
```

### NEP Fine-tuning Settings

In `01_nep_finetune.py`:

```python
fine_tune  nep89_20250409.txt nep.restart
type       5 Ba Zr Y O H
version    4
zbl        2
cutoff     6 5
n_max      4 4
basis_size 8 8
l_max      4 2 1
neuron     80

lambda_1   0.1
lambda_e   1
lambda_f   4              # Higher weight on forces
lambda_v   0.05
batch      5000
population 50
generation 30000
```

---

## Output Structure (per run)

```
src/model/02_nep/results/<timestamp>/
├── train.xyz
├── nep.in
├── nep.txt
├── nep.restart
├── nep.log
└── plots/
    ├── train_energy.png
    ├── train_force.png
    └── train_virial.png
```

---

## Notes

1. **Element Order**: Must match POSCAR order: Ba Zr Y O H
2. **GPU Required**: NEP training requires CUDA-capable GPU
3. **Training Time**: ~几小时 depending on dataset size and generations
4. **Pretrained Model**: NEP89 or other compatible NEP models

---

## References

- GPUMD: https://github.com/brucefan1983/GPUMD
- NEP Paper: https://doi.org/10.1063/5.0106617
- Examples: https://github.com/brucefan1983/GPUMD/tree/master/examples
