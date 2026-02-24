#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N orb_finetune
#$ -j y
#$ -o orb_ft_output.log

set -euo pipefail

module purge
module load cuda/12.8.0 gcc/14.2.0 miniconda/24.1.2
eval "$(/apps/t4/rhel9/free/miniconda/24.1.2/bin/conda shell.bash hook)"

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/all_models/06_orb"
TRAIN_FILE="$WORK_DIR/data/train.xyz"
TEST_FILE="$WORK_DIR/data/test.xyz"
LOCAL_RESULTS_DIR="$WORK_DIR/results"
TORCH_VERSION="${TORCH_VERSION:-2.8.0}"
BASE_MODEL="${BASE_MODEL:-orb_v3_conservative_inf_omat}"
CONDA_ROOT="$WORK_DIR/.conda"
CONDA_ENV_PREFIX="$CONDA_ROOT/envs/orb312"
CONDA_PKGS_DIR="$CONDA_ROOT/pkgs"
LOCK_DIR="$CONDA_ROOT/locks/orb312.lock"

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

MISSING_MODULES=$(conda run -p "$CONDA_ENV_PREFIX" python -c "import importlib.util; mods=['numpy','ase','torch','orb_models','orb_models.common','pynanoflann']; print(' '.join([m for m in mods if importlib.util.find_spec(m) is None]))")
if [ -n "$MISSING_MODULES" ]; then
  conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir --upgrade pip
  conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 "torch==${TORCH_VERSION}"
  conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir numpy ase orb-models pynanoflann
fi

# Some orb-models builds don't include finetune/common training modules.
# Force-upgrade from official repo if training modules are unavailable.
if ! conda run -p "$CONDA_ENV_PREFIX" python -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('orb_models.common') else 1)"; then
    echo "[WARN] orb_models.common missing. Reinstalling orb-models from official GitHub..."
    conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir --upgrade "git+https://github.com/orbital-materials/orb-models.git"
    conda run -p "$CONDA_ENV_PREFIX" python -m pip install --no-cache-dir pynanoflann
fi

if ! conda run -p "$CONDA_ENV_PREFIX" python -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('orb_models.common') else 1)"; then
    echo "[ERROR] orb_models.common still missing after reinstall."
    echo "[ERROR] Please verify network/PyPI/GitHub access on compute node."
    exit 1
fi

TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
OUT_DIR="$LOCAL_RESULTS_DIR/$TIMESTAMP"
TRAINING_LOG="$OUT_DIR/training.log"
mkdir -p "$OUT_DIR"
ln -sfn "$OUT_DIR" "$LOCAL_RESULTS_DIR/latest"

exec > >(tee -a "$TRAINING_LOG") 2>&1
echo "[INFO] ORB finetune job started: $(date '+%F %T')"
echo "[INFO] WORK_DIR=$WORK_DIR"
echo "[INFO] OUT_DIR=$OUT_DIR"
echo "[INFO] BASE_MODEL=$BASE_MODEL"

PY_SCRIPT="$OUT_DIR/run_orb_finetune.py"
cat > "$PY_SCRIPT" <<PYEOF
import os
from ase.db import connect
from ase.io import read

train_xyz = "$TRAIN_FILE"
test_xyz = "$TEST_FILE"
out_dir = "$OUT_DIR"
train_db = os.path.join(out_dir, "train.db")
val_db = os.path.join(out_dir, "val.db")

train_data = read(train_xyz, index=":")
test_data = read(test_xyz, index=":")
print(f"Train: {len(train_data)}  Test: {len(test_data)}", flush=True)
if len(train_data) == 0:
    raise RuntimeError("Empty dataset detected: train.xyz has 0 frames")

with connect(train_db) as db:
    for atoms in train_data:
        db.write(atoms)

with connect(val_db) as db:
    for atoms in test_data:
        db.write(atoms)

print(f"Prepared datasets: {train_db} (train), {val_db} (val)", flush=True)
PYEOF

# Prepare ORB finetune datasets
conda run --no-capture-output -p "$CONDA_ENV_PREFIX" python -u "$PY_SCRIPT"

# ORB finetune via official CLI entrypoint with fallback detection
FINETUNE_ARGS=(
  --data_path "$OUT_DIR/train.db"
  --base_model "$BASE_MODEL"
  --batch_size 8
  --max_epochs 100
  --lr 1e-4
  --num_steps 100
  --energy_loss_weight 1.0
  --forces_loss_weight 10.0
  --stress_loss_weight 1.0
  --checkpoint_path "$OUT_DIR/ckpts"
)

set +e
conda run --no-capture-output -p "$CONDA_ENV_PREFIX" python -u -m finetune "${FINETUNE_ARGS[@]}"
FT_STATUS=$?
set -e

if [ "$FT_STATUS" -ne 0 ]; then
  echo "[WARN] python -m finetune failed, falling back to direct ORB API training loop..."

  API_SCRIPT="$OUT_DIR/run_orb_finetune_api.py"
  cat > "$API_SCRIPT" <<PY
import os
import torch
from torch.utils.data import BatchSampler, DataLoader, RandomSampler

from orb_models.forcefield import pretrained
from orb_models.common.dataset import property_definitions
from orb_models.common.dataset.ase_sqlite_dataset import AseSqliteDataset
from orb_models.common.dataset.loaders import worker_init_fn

data_path = "$OUT_DIR/train.db"
base_model = "$BASE_MODEL"
checkpoint_dir = "$OUT_DIR/ckpts"
batch_size = 8
max_epochs = 100
num_steps = 100
lr = 1e-4

is_conservative = "conservative" in base_model
loss_weights = {
    "energy": 1.0,
    ("grad_forces" if is_conservative else "forces"): 10.0,
    ("grad_stress" if is_conservative else "stress"): 1.0,
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[API] device={device}", flush=True)
print(f"[API] base_model={base_model}", flush=True)
print(f"[API] data_path={data_path}", flush=True)

model, atoms_adapter = getattr(pretrained, base_model)(
    device=device,
    precision="float32-high",
    train=True,
    loss_weights=loss_weights,
)

graph_targets = ["energy", "stress"] if getattr(model, "has_stress", False) else ["energy"]
target_config = property_definitions.instantiate_property_config(
    {"graph": graph_targets, "node": ["forces"]}
)
dataset = AseSqliteDataset(
    "local-finetune",
    data_path,
    atoms_adapter=atoms_adapter,
    target_config=target_config,
)
if len(dataset) == 0:
    raise RuntimeError("Empty AseSqliteDataset")

sampler = RandomSampler(dataset)
batch_sampler = BatchSampler(sampler, batch_size=batch_size, drop_last=False)
loader = DataLoader(
    dataset,
    num_workers=0,
    worker_init_fn=worker_init_fn,
    collate_fn=atoms_adapter.batch,
    batch_sampler=batch_sampler,
)

optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
os.makedirs(checkpoint_dir, exist_ok=True)

for epoch in range(max_epochs):
    model.train()
    batch_it = iter(loader)
    for step in range(num_steps):
        try:
            batch = next(batch_it)
        except StopIteration:
            batch_it = iter(loader)
            batch = next(batch_it)

        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=False):
            output = model.loss(batch)
            loss = output.loss
        if torch.isnan(loss):
            raise RuntimeError("nan loss encountered")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()

        if step % 10 == 0:
            print(f"[API] epoch={epoch+1}/{max_epochs} step={step}/{num_steps} loss={float(loss):.6f}", flush=True)

    ckpt_path = os.path.join(checkpoint_dir, f"epoch_{epoch+1:04d}.pt")
    torch.save(model.state_dict(), ckpt_path)
    print(f"[API] saved {ckpt_path}", flush=True)

print("[API] ORB finetune complete", flush=True)
PY

  conda run --no-capture-output -p "$CONDA_ENV_PREFIX" python -u "$API_SCRIPT"
fi

CKPT_COUNT=$(find "$OUT_DIR" -type f \( -name "*.pt" -o -name "*.pth" -o -name "*.ckpt" \) | wc -l | tr -d ' ')
if [ "$CKPT_COUNT" -eq 0 ]; then
  echo "[ERROR] Finetune finished but no checkpoint file (*.pt/*.pth/*.ckpt) found in $OUT_DIR"
  exit 1
fi
echo "[INFO] Found $CKPT_COUNT checkpoint file(s) in $OUT_DIR"

echo "[INFO] ORB finetune job finished: $(date '+%F %T')"
echo "Finetune output: $OUT_DIR"
echo "Updated latest link: $LOCAL_RESULTS_DIR/latest"
