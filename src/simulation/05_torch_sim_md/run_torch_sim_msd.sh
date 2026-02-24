#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N ts_msd_benchmark
#$ -t 1-28

set -euo pipefail

module purge
module load cuda/12.8.0 gcc/14.2.0

WORK_DIR="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/simulation/05_torch_sim_md"
PROJECT_ROOT="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src"
MODEL_XYZ="$PROJECT_ROOT/data/mlmd_structures/model.xyz"
PYTHON="python3"

# 7 models × 4 temperatures = 28 tasks
MODELS=(mace fairchem sevennet orb mattersim graph-pes metatomic)
TEMPERATURES=(700 850 1000 1150)

TASK_INDEX=$((SGE_TASK_ID - 1))
MODEL_INDEX=$((TASK_INDEX / 4))
TEMP_INDEX=$((TASK_INDEX % 4))

MODEL="${MODELS[$MODEL_INDEX]}"
TEMP="${TEMPERATURES[$TEMP_INDEX]}"

# -----------------------------------------------------------------------
# Resolve finetuned checkpoint for each model.
# If the results/latest symlink exists, use it; otherwise fall back to
# pretrained (no --checkpoint flag).
# -----------------------------------------------------------------------
CHECKPOINT_ARG=""

case "$MODEL" in
    mace)
        CKPT=$(find "$PROJECT_ROOT/model/03_mace/results/latest" \
                    -maxdepth 1 -name "*.model" 2>/dev/null | head -1)
        [ -n "$CKPT" ] && CHECKPOINT_ARG="--checkpoint $CKPT"
        ;;
    sevennet)
        CKPT="$PROJECT_ROOT/model/04_sevennet/results/latest/run/checkpoint_best.pth"
        [ -f "$CKPT" ] && CHECKPOINT_ARG="--checkpoint $CKPT"
        ;;
    fairchem)
        CKPT="$PROJECT_ROOT/model/05_fairchem/results/latest/checkpoint_best.pt"
        [ -f "$CKPT" ] && CHECKPOINT_ARG="--checkpoint $CKPT"
        ;;
    orb)
        CKPT="$PROJECT_ROOT/model/06_orb/results/latest/checkpoint_best.ckpt"
        [ -f "$CKPT" ] && CHECKPOINT_ARG="--checkpoint $CKPT"
        ;;
    mattersim)
        CKPT="$PROJECT_ROOT/model/07_mattersim/results/latest/model_best.pth"
        [ -f "$CKPT" ] && CHECKPOINT_ARG="--checkpoint $CKPT"
        ;;
    graph-pes)
        CKPT="$PROJECT_ROOT/model/08_graphpes/results/latest/model.pt"
        [ -f "$CKPT" ] && CHECKPOINT_ARG="--checkpoint $CKPT"
        ;;
    metatomic)
        CKPT="$PROJECT_ROOT/model/09_metatomic/results/latest/model.pt"
        [ -f "$CKPT" ] && CHECKPOINT_ARG="--checkpoint $CKPT"
        ;;
esac

echo "================================================"
echo "Task ${SGE_TASK_ID}: model=${MODEL}  temp=${TEMP}K"
[ -n "$CHECKPOINT_ARG" ] && echo "Checkpoint: $CKPT" || echo "Checkpoint: pretrained"
echo "================================================"

cd "$WORK_DIR"

# shellcheck disable=SC2086
"$PYTHON" run_torch_sim_msd.py \
    --model     "$MODEL" \
    --temp      "$TEMP" \
    --steps     4000000 \
    --model-xyz "$MODEL_XYZ" \
    $CHECKPOINT_ARG

echo "Task ${SGE_TASK_ID} done: ${MODEL} at ${TEMP}K"
