#!/bin/bash

# SevenNet Fine-tuning Script
# Usage: ./run_finetune.sh

# Configuration
DATA_DIR="./data/train"
DATA_FILES="${DATA_DIR}/1200K.extxyz ${DATA_DIR}/600K.extxyz"
WORK_DIR="./sevennet_finetune"
PRETRAINED="7net-0"  # or path to checkpoint
TRAIN_RATIO=0.25
VALID_SIZE=10
BATCH_SIZE=4
LR=0.004
EPOCHS=10

# Create data directory if needed
mkdir -p ${DATA_DIR}

# Run fine-tuning
python train_finetune.py \
    --data_files ${DATA_FILES} \
    --work_dir ${WORK_DIR} \
    --pretrained ${PRETRAINED} \
    --train_ratio ${TRAIN_RATIO} \
    --valid_size ${VALID_SIZE} \
    --batch_size ${BATCH_SIZE} \
    --lr ${LR} \
    --epochs ${EPOCHS}

echo "Fine-tuning completed!"
echo "Checkpoint saved to: ${WORK_DIR}/checkpoint_fine_tuned.pth"
