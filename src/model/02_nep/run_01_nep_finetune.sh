#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N nep_finetune

module purge
module load cuda/12.8.0 gcc/14.2.0

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
GPUMD_ROOT="/gs/fs/tga-ishikawalab/yang/interface-diffusion-nnp/GPUMD"
GPUMD_ARCH="${GPUMD_ARCH:-sm_90}"
NEP_BIN="$GPUMD_ROOT/src/nep"

if [ ! -x "$NEP_BIN" ]; then
    echo "Error: NEP binary not found or not executable: $NEP_BIN"
    exit 1
fi

# Provide your pretrained NEP model paths here
NEP_MODEL="/path/to/nep_model.txt"
NEP_RESTART="/path/to/nep_model.restart"

TIMESTAMP=$(date "+%Y%m%d_%H%M%S")
OUT_DIR="$ROOT/result/nep/finetune/$TIMESTAMP"
mkdir -p "$OUT_DIR"
cp train.xyz "$OUT_DIR"/train.xyz
cd "$OUT_DIR" || exit 1

# Prepare train.xyz + nep.in
python3 "$ROOT/src/model/02_nep/01_nep_finetune.py" train.xyz "$NEP_MODEL" "$NEP_RESTART"

# Run NEP
"$NEP_BIN" > nep.log 2>&1

# Stop early if NEP did not produce training outputs.
if [ ! -f "loss.out" ]; then
    echo "Error: NEP run did not produce loss.out. Check nep.log and model paths."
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
