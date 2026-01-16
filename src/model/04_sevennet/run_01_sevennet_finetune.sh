#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=24:00:00
#$ -N sevennet_finetune
#$ -j y
#$ -o sevennet_ft_output.log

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

# Configuration
TEST_TRAJECTORY="./data/evaluation/test_md.extxyz"
CHECKPOINT="./sevennet_finetune/checkpoint_fine_tuned.pth"
OUTPUT_DIR="./evaluation_results"

# Run evaluation
python evaluate_model.py \
    --trajectory ${TEST_TRAJECTORY} \
    --checkpoint ${CHECKPOINT} \
    --output_dir ${OUTPUT_DIR}

echo "Evaluation completed!"
echo "Results saved to: ${OUTPUT_DIR}"
