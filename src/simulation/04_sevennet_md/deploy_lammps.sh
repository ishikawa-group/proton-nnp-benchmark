#!/bin/bash

# SevenNet LAMMPS Model Deployment Script
# Usage: ./deploy_lammps.sh

# Configuration
CHECKPOINT="./sevennet_finetune/checkpoint_fine_tuned.pth"
OUTPUT_DIR="./deployed_models"
NUM_LAYERS=5  # Number of message-passing layers in SevenNet-0

# Create output directories
mkdir -p ${OUTPUT_DIR}/serial
mkdir -p ${OUTPUT_DIR}/parallel

echo "Deploying SevenNet model for LAMMPS..."

# Deploy for single-GPU MD (serial)
echo "Deploying serial model..."
sevenn_get_model ${CHECKPOINT} -o ${OUTPUT_DIR}/serial/deployed_serial.pt

# Deploy for multi-GPU MD (parallel)
echo "Deploying parallel model..."
sevenn_get_model ${CHECKPOINT} -o ${OUTPUT_DIR}/parallel -p

echo ""
echo "=== Deployment completed! ==="
echo ""
echo "Serial model (single-GPU):"
echo "  Location: ${OUTPUT_DIR}/serial/deployed_serial.pt"
echo "  LAMMPS pair_style: e3gnn"
echo "  Usage in LAMMPS input:"
echo "    pair_style e3gnn"
echo "    pair_coeff * * ${OUTPUT_DIR}/serial/deployed_serial.pt Ba Zr O Y H"
echo ""
echo "Parallel model (multi-GPU):"
echo "  Location: ${OUTPUT_DIR}/parallel/"
echo "  LAMMPS pair_style: e3gnn/parallel"
echo "  Usage in LAMMPS input:"
echo "    pair_style e3gnn/parallel"
echo "    pair_coeff * * ${NUM_LAYERS} ${OUTPUT_DIR}/parallel Ba Zr O Y H"
echo ""
echo "Note: Adjust chemical species list according to your system"
