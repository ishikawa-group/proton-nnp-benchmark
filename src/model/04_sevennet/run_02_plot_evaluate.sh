#!/bin/bash

# SevenNet Model Evaluation Script
# Usage: ./run_evaluate.sh

# Configuration
TEST_TRAJECTORY="./data/evaluation/test_md.extxyz"
CHECKPOINT="./sevennet_finetune/checkpoint_fine_tuned.pth"
OUTPUT_DIR="./evaluation_results"

# Run evaluation
python 02_plot_evaluate.py \
    --trajectory ${TEST_TRAJECTORY} \
    --checkpoint ${CHECKPOINT} \
    --output_dir ${OUTPUT_DIR}

echo "Evaluation completed!"
echo "Results saved to: ${OUTPUT_DIR}"
