#!/bin/bash

# SevenNet EOS Calculation Script
# Usage: ./run_eos.sh

# Configuration
STRUCTURE="./data/evaluation/eos.extxyz"
CHECKPOINT="./sevennet_finetune/checkpoint_fine_tuned.pth"
OUTPUT_DIR="./eos_results"
FMAX=0.02
NUM_POINTS=11

# Run EOS calculation
python calculate_eos.py \
    --structure ${STRUCTURE} \
    --checkpoint ${CHECKPOINT} \
    --output_dir ${OUTPUT_DIR} \
    --fmax ${FMAX} \
    --strain_range -0.05 0.05 \
    --num_points ${NUM_POINTS}

echo "EOS calculation completed!"
echo "Results saved to: ${OUTPUT_DIR}"
