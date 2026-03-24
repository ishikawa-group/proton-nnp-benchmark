#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=08:00:00
#$ -N nep_pretrain_baseline
#$ -j y
#$ -o nep_pretrain_baseline.log

set -euo pipefail

module purge
module load cuda/12.8.0 gcc/14.2.0

ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark"
WORK_DIR="$ROOT/src/model/02_nep"
DATA_DIR="$WORK_DIR/data"
TRAIN_XYZ="${TRAIN_XYZ:-$DATA_DIR/train.xyz}"
TEST_XYZ="${TEST_XYZ:-$DATA_DIR/test.xyz}"
GPUMD_ROOT="${GPUMD_ROOT:-$WORK_DIR/GPUMD}"
NEP_BIN="${NEP_BIN:-$GPUMD_ROOT/src/nep}"
MODEL_ROOT="${MODEL_ROOT:-/gs/fs/tga-ishikawalab/yang/interface-diffusion-nnp}"
NEP_MODEL="${NEP_MODEL:-$(find "$MODEL_ROOT" -type f -name 'nep89*.txt' 2>/dev/null | head -1)}"
NEP_RESTART="${NEP_RESTART:-$(find "$MODEL_ROOT" -type f -name 'nep89*.restart' 2>/dev/null | head -1)}"
RESULT_ROOT="$WORK_DIR/baseline_pretrain"

if [ ! -x "$NEP_BIN" ]; then
  echo "Error: NEP binary not found: $NEP_BIN"
  exit 1
fi
if [ ! -f "$TRAIN_XYZ" ] || [ ! -f "$TEST_XYZ" ]; then
  echo "Error: missing dataset files:"
  echo "  $TRAIN_XYZ"
  echo "  $TEST_XYZ"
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

TS=$(date "+%Y%m%d_%H%M%S")
OUT_DIR="$RESULT_ROOT/$TS"
mkdir -p "$OUT_DIR"
ln -sfn "$OUT_DIR" "$RESULT_ROOT/latest"
cp "$TRAIN_XYZ" "$OUT_DIR/train.xyz"
cp "$TEST_XYZ" "$OUT_DIR/test.xyz"
cp "$NEP_RESTART" "$OUT_DIR/nep.restart"
# pure pretrained prediction mode expects nep.txt in cwd
cp "$NEP_MODEL" "$OUT_DIR/nep.txt"
cd "$OUT_DIR"

cat > nep.in <<EOF
# Baseline pretrain capability check (NEP)
type       89 H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Ac Th Pa U Np Pu
version    4
zbl        2
cutoff     6 5
n_max      4 4
basis_size 8 8
l_max      4 2 1
neuron     80
lambda_1   0.1
lambda_e   1
lambda_f   5
lambda_v   0.05
batch      5000
prediction 1
population 10
generation 1000
save_potential 1 0 1
EOF

echo "Running NEP baseline with fixed setting: pure pretrained prediction mode"
"$NEP_BIN" > nep.log 2>&1 || {
  echo "Error: NEP run failed. Check $OUT_DIR/nep.log"
  exit 1
}

# Require at least test pointwise outputs for downstream static-benchmark plotting.
REQ_FILES=(
  "energy_test.out"
  "force_test.out"
)
MISSING=0
for f in "${REQ_FILES[@]}"; do
  if [ ! -s "$f" ]; then
    echo "Missing required NEP output: $OUT_DIR/$f"
    MISSING=1
  fi
done
if [ "$MISSING" -ne 0 ]; then
  echo "Error: NEP baseline did not produce required pointwise files."
  echo "Current fixed setting: type=89, prediction=1, generation=1000"
  exit 1
fi

# Optional train-set outputs (do not fail the run if absent in prediction mode).
for f in energy_train.out force_train.out; do
  if [ ! -s "$f" ]; then
    echo "Warning: optional file not produced in prediction mode: $OUT_DIR/$f"
  fi
done

if [ -f "loss.out" ]; then
  module load gcc/14.2.0
  TMP_DIR=$(mktemp -d -p "$OUT_DIR" gpumdkit_XXXXXX)
  cd "$TMP_DIR"
  git clone --depth 1 https://github.com/zhyan0603/GPUMDkit.git
  export GPUMD_path="$GPUMD_ROOT"
  export GPUMDkit_path="$TMP_DIR/GPUMDkit"
  export PATH="${GPUMDkit_path}:${PATH}"
  chmod +x "${GPUMDkit_path}/gpumdkit.sh"

  cd "$OUT_DIR"
  mkdir -p plots
  gpumdkit.sh -plt train save || true
  gpumdkit.sh -plt train_test save || true
  if ls *.png >/dev/null 2>&1; then
    mv -f *.png plots/
  fi
  rm -rf "$TMP_DIR"
fi

echo "Baseline pretrain output: $OUT_DIR"
echo "Updated latest link: $RESULT_ROOT/latest"
echo "Fixed baseline setting: type=89, prediction=1, generation=1000"
