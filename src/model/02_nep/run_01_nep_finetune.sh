#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N nep_finetune

module purge
module load cuda/12.8.0 gcc/14.2.0

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
GPUMD_ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/02_nep/GPUMD"
GPUMD_ARCH="${GPUMD_ARCH:-sm_90}"
NEP_BIN="$GPUMD_ROOT/src/nep"
WORK_DIR="$ROOT/src/model/02_nep"
TRAIN_XYZ="$WORK_DIR/train.xyz"
MODEL_ROOT="/gs/fs/tga-ishikawalab/yang/interface-diffusion-nnp"
LOCAL_RESULTS_DIR="$WORK_DIR/results"

if [ ! -x "$NEP_BIN" ]; then
    echo "Error: NEP binary not found or not executable: $NEP_BIN"
    exit 1
fi

NEP_MODEL="${NEP_MODEL:-$(find "$MODEL_ROOT" -type f -name 'nep89*.txt' 2>/dev/null | head -1)}"
NEP_RESTART="${NEP_RESTART:-$(find "$MODEL_ROOT" -type f -name 'nep89*.restart' 2>/dev/null | head -1)}"

if [ ! -f "$TRAIN_XYZ" ]; then
    echo "Error: missing train.xyz at $TRAIN_XYZ"
    exit 1
fi
if [ -z "$NEP_MODEL" ] || [ ! -f "$NEP_MODEL" ]; then
    echo "Error: NEP_MODEL not found. Set NEP_MODEL=/abs/path/to/nep89_xxx.txt"
    exit 1
fi
if [ -z "$NEP_RESTART" ] || [ ! -f "$NEP_RESTART" ]; then
    echo "Error: NEP_RESTART not found. Set NEP_RESTART=/abs/path/to/nep89_xxx.restart"
    exit 1
fi

TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
OUT_DIR="$ROOT/result/nep/finetune/$TIMESTAMP"
LINK_DIR="$LOCAL_RESULTS_DIR/$TIMESTAMP"
mkdir -p "$OUT_DIR"
mkdir -p "$LOCAL_RESULTS_DIR"
ln -sfn "$OUT_DIR" "$LINK_DIR"
ln -sfn "$OUT_DIR" "$ROOT/result/nep/finetune/latest"
ln -sfn "$OUT_DIR" "$LOCAL_RESULTS_DIR/latest"
cp "$TRAIN_XYZ" "$OUT_DIR"/train.xyz
cd "$OUT_DIR" || exit 1

# Prepare train.xyz + nep.in
python3 "$ROOT/src/model/02_nep/01_nep_finetune.py" train.xyz "$NEP_MODEL" "$NEP_RESTART"

# Run NEP
"$NEP_BIN" > nep.log 2>&1

# Stop early if NEP did not produce training outputs.
if [ ! -f "loss.out" ]; then
    echo "Error: NEP run did not produce loss.out."
    echo "NEP_BIN=$NEP_BIN"
    echo "NEP_MODEL=$NEP_MODEL"
    echo "NEP_RESTART=$NEP_RESTART"
    echo "Check: $OUT_DIR/nep.log"
    exit 1
fi

# Plot results (GPUMDkit)
module load gcc/14.2.0
TMP_DIR=$(mktemp -d -p "$OUT_DIR" gpumdkit_XXXXXX)
cd "$TMP_DIR"
git clone --depth 1 https://github.com/zhyan0603/GPUMDkit.git
export GPUMD_path="$GPUMD_ROOT"
export GPUMDkit_path="$TMP_DIR/GPUMDkit"
export PATH="${GPUMDkit_path}:${PATH}"
chmod +x "${GPUMDkit_path}/gpumdkit.sh"

cd "$OUT_DIR" || exit 1
mkdir -p plots

gpumdkit.sh -plt train save
gpumdkit.sh -plt train_test save

if ls *.png >/dev/null 2>&1; then
    mv -f *.png plots/
fi
rm -rf "$TMP_DIR"

echo "Finetune output: $OUT_DIR"
echo "Updated latest link: $ROOT/result/nep/finetune/latest"
