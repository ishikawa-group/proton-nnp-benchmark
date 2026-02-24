#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N fairchem_finetune
#$ -j y
#$ -o fairchem_ft_output.log

set -euo pipefail

module purge
module load cuda/12.8.0 gcc/14.2.0 miniconda/24.1.2
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/model/05_fairchem"
TRAIN_FILE="$WORK_DIR/data/train.xyz"
TEST_FILE="$WORK_DIR/data/test.xyz"
LOCAL_RESULTS_DIR="$WORK_DIR/results"
BASE_MODEL_NAME="${BASE_MODEL_NAME:-esen-md-direct-all-omol}"
FAIRCHEM_CORE_VERSION="${FAIRCHEM_CORE_VERSION:-2.14.0}"
TORCH_VERSION="${TORCH_VERSION:-2.8.0}"
CONDA_ROOT="$WORK_DIR/.conda"
CONDA_ENV_PREFIX="$CONDA_ROOT/envs/fairchem312"
CONDA_PKGS_DIR="$CONDA_ROOT/pkgs"
LOCK_DIR="$CONDA_ROOT/locks/fairchem312.lock"

if [ ! -f "$TRAIN_FILE" ] || [ ! -f "$TEST_FILE" ]; then
  echo "Error: dataset files missing. Run run_00_get_dataset.sh first."
  exit 1
fi

mkdir -p "$CONDA_PKGS_DIR" "$CONDA_ROOT/envs" "$CONDA_ROOT/locks" "$WORK_DIR/.tmp"
export CONDA_PKGS_DIRS="$CONDA_PKGS_DIR"
export TMPDIR="$WORK_DIR/.tmp"
export XDG_CACHE_HOME="$WORK_DIR/.cache"
export PIP_CACHE_DIR="$WORK_DIR/.cache/pip"
mkdir -p "$XDG_CACHE_HOME" "$PIP_CACHE_DIR"

while ! mkdir "$LOCK_DIR" 2>/dev/null; do sleep 5; done
trap 'rmdir "$LOCK_DIR" 2>/dev/null || true' EXIT

if [ ! -x "$CONDA_ENV_PREFIX/bin/python" ]; then
  conda create -p "$CONDA_ENV_PREFIX" python=3.12 -y --solver classic
fi

MISSING_MODULES=$(conda run -p "$CONDA_ENV_PREFIX" python -c "import importlib.util; mods=['numpy','ase','torch','fairchem']; print(' '.join([m for m in mods if importlib.util.find_spec(m) is None]))")
if [ -n "$MISSING_MODULES" ]; then
  conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir --upgrade pip
  conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 "torch==${TORCH_VERSION}"
  conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir "fairchem-core==${FAIRCHEM_CORE_VERSION}" ase
fi

# fairchem-core imports torch_scatter at runtime but does not always install it.
# Install torch-scatter from official PyG wheel index matched to torch/cuda.
TORCH_INFO_RAW=$(conda run -p "$CONDA_ENV_PREFIX" python -c "import torch; c=torch.version.cuda; print('torch', torch.__version__, 'cuda', c)")
TORCH_BASE_VERSION=$(printf '%s\n' "$TORCH_INFO_RAW" | grep -Eo '[0-9]+\.[0-9]+\.[0-9]+' | head -n 1)
TORCH_CUDA_TAG=$(printf '%s\n' "$TORCH_INFO_RAW" | grep -Eo 'cu[0-9]+' | head -n 1)

if [ -z "$TORCH_BASE_VERSION" ] || [ -z "$TORCH_CUDA_TAG" ]; then
  echo "Error: failed to detect torch/cuda version in conda env."
  conda run -p "$CONDA_ENV_PREFIX" python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
  exit 1
fi

PYG_WHL_INDEX="https://data.pyg.org/whl/torch-${TORCH_BASE_VERSION}+${TORCH_CUDA_TAG}.html"
conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir torch-scatter -f "$PYG_WHL_INDEX"
conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir torch-sparse -f "$PYG_WHL_INDEX"

conda run -p "$CONDA_ENV_PREFIX" python - <<'PY'
import torch
import torch_scatter
import torch_sparse
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "torch_scatter: ok", "torch_sparse: ok")
PY
echo "Using FairChem pretrained base model: $BASE_MODEL_NAME"

TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
OUT_DIR="$LOCAL_RESULTS_DIR/$TIMESTAMP"
mkdir -p "$OUT_DIR"
ln -sfn "$OUT_DIR" "$LOCAL_RESULTS_DIR/latest"

TRAIN_DB="$OUT_DIR/train.db"
VAL_DB="$OUT_DIR/val.db"
conda run -p "$CONDA_ENV_PREFIX" python - <<PY
from ase.io import read
from ase.db import connect

train_src = "$TRAIN_FILE"
val_src = "$TEST_FILE"
train_db = "$TRAIN_DB"
val_db = "$VAL_DB"

def to_db(src, dst):
    frames = read(src, index=":")
    db = connect(dst)
    for atoms in frames:
        db.write(atoms)

to_db(train_src, train_db)
to_db(val_src, val_db)
print("Converted:", train_src, "->", train_db)
print("Converted:", val_src, "->", val_db)
PY

# Write YAML config for FairChem v2 UMA finetune
cat > "$OUT_DIR/config.yaml" <<'EOF'
base_model_name: __BASE_MODEL_NAME__
max_neighbors: 300
epochs: 100
steps: null
batch_size: 8
lr: 1.0e-4
weight_decay: 1.0e-3
evaluate_every_n_steps: 200
checkpoint_every_n_steps: 1000

data:
  dataset_name: bzy_local
  normalizer_rmsd: 1.0
  regress_stress: false
  pass_through_head_outputs: true
  heads:
    efs:
      module: fairchem.core.models.uma.escn_md.MLP_EFS_Head
  tasks_list:
    - _target_: fairchem.core.units.mlip_unit.mlip_unit.Task
      name: forces
      level: atom
      property: forces
      train_on_free_atoms: true
      eval_on_free_atoms: true
      loss_fn:
        _target_: fairchem.core.modules.loss.DDPMTLoss
        loss_fn:
          _target_: fairchem.core.modules.loss.L2NormLoss
        reduction: mean
        coefficient: 1.0
      out_spec:
        dim: [3]
        dtype: float32
      normalizer:
        _target_: fairchem.core.modules.normalization.normalizer.Normalizer
        mean: 0.0
        rmsd: ${data.normalizer_rmsd}
      datasets:
        - ${data.dataset_name}
      metrics:
        - mae
        - cosine_similarity
        - magnitude_error

train_dataset:
  _target_: fairchem.core.datasets.mt_concat_dataset.create_concat_dataset
  dataset_configs:
    DATASET_NAME:
      splits:
        train:
          src: __TRAIN_DB__
      format: ase_db
      transforms:
        common_transform:
          dataset_name: ${data.dataset_name}
  combined_dataset_config: { sampling: {type: temperature, temperature: 1.0} }

val_dataset:
  _target_: fairchem.core.datasets.mt_concat_dataset.create_concat_dataset
  dataset_configs:
    DATASET_NAME:
      splits:
        val:
          src: __VAL_DB__
      format: ase_db
      transforms:
        common_transform:
          dataset_name: ${data.dataset_name}
  combined_dataset_config: { sampling: {type: temperature, temperature: 1.0} }

train_dataloader:
  _target_: fairchem.core.components.common.dataloader_builder.get_dataloader
  dataset: ${train_dataset}
  batch_sampler_fn:
    _target_: fairchem.core.common.data_parallel.BalancedBatchSampler
    _partial_: true
    batch_size: ${batch_size}
    shuffle: true
    seed: 0
  num_workers: 4
  collate_fn:
    _target_: fairchem.core.units.mlip_unit.mlip_unit.mt_collater_adapter
    tasks: ${data.tasks_list}

eval_dataloader:
  _target_: fairchem.core.components.common.dataloader_builder.get_dataloader
  dataset: ${val_dataset}
  batch_sampler_fn:
    _target_: fairchem.core.common.data_parallel.BalancedBatchSampler
    _partial_: true
    batch_size: ${batch_size}
    shuffle: false
    seed: 0
  num_workers: 4
  collate_fn:
    _target_: fairchem.core.units.mlip_unit.mlip_unit.mt_collater_adapter
    tasks: ${data.tasks_list}

runner:
  _target_: fairchem.core.components.train.train_runner.TrainEvalRunner
  train_dataloader: ${train_dataloader}
  eval_dataloader: ${eval_dataloader}
  train_eval_unit:
    _target_: fairchem.core.units.mlip_unit.mlip_unit.MLIPTrainEvalUnit
    job_config: ${job}
    tasks: ${data.tasks_list}
    model:
      _target_: fairchem.core.units.mlip_unit.mlip_unit.initialize_finetuning_model
      checkpoint_location:
        _target_: fairchem.core.calculate.pretrained_mlip.pretrained_checkpoint_path_from_name
        model_name: ${base_model_name}
      overrides:
        backbone:
          otf_graph: true
          max_neighbors: ${max_neighbors}
          regress_stress: ${data.regress_stress}
          always_use_pbc: false
        pass_through_head_outputs: ${data.pass_through_head_outputs}
      heads: ${data.heads}
    optimizer_fn:
      _target_: torch.optim.AdamW
      _partial_: true
      lr: ${lr}
      weight_decay: ${weight_decay}
    cosine_lr_scheduler_fn:
      _target_: fairchem.core.units.mlip_unit.mlip_unit._get_consine_lr_scheduler
      _partial_: true
      warmup_factor: 0.2
      warmup_epochs: 0.01
      lr_min_factor: 0.01
      epochs: ${epochs}
      steps: ${steps}
    print_every: 10
    clip_grad_norm: 100
  max_epochs: ${epochs}
  max_steps: ${steps}
  evaluate_every_n_steps: ${evaluate_every_n_steps}
  callbacks:
    - _target_: fairchem.core.components.train.train_runner.TrainCheckpointCallback
      checkpoint_every_n_steps: ${checkpoint_every_n_steps}
      max_saved_checkpoints: 5
    - _target_: torchtnt.framework.callbacks.TQDMProgressBar

job:
  device_type: CUDA
  scheduler:
    mode: LOCAL
    ranks_per_node: 1
    num_nodes: 1
  debug: false
  run_dir: __OUT_DIR__
  run_name: fairchem_bzy_finetune
EOF

conda run -p "$CONDA_ENV_PREFIX" python - <<PY
from pathlib import Path

config_path = Path("$OUT_DIR/config.yaml")
text = config_path.read_text()
text = text.replace("__BASE_MODEL_NAME__", "$BASE_MODEL_NAME")
text = text.replace("__TRAIN_DB__", "$TRAIN_DB")
text = text.replace("__VAL_DB__", "$VAL_DB")
text = text.replace("__OUT_DIR__", "$OUT_DIR")
config_path.write_text(text)
print("Config written:", config_path)
PY

conda run -p "$CONDA_ENV_PREFIX" python - <<PY
import yaml

with open("$OUT_DIR/config.yaml", "r") as f:
  cfg = yaml.safe_load(f)

print("Config top-level keys:", sorted(cfg.keys()))
required = {"job", "runner", "train_dataset", "val_dataset"}
missing = sorted(required - set(cfg.keys()))
if missing:
  raise SystemExit(f"Error: generated config missing required keys: {missing}")
PY

# Run finetune (official CLI)
conda run -p "$CONDA_ENV_PREFIX" fairchem \
  -c "$OUT_DIR/config.yaml" \
  2>&1 | tee "$OUT_DIR/training.log"

rmdir "$LOCK_DIR" 2>/dev/null || true
trap - EXIT

echo "Finetune output: $OUT_DIR"
echo "Updated latest link: $LOCAL_RESULTS_DIR/latest"
