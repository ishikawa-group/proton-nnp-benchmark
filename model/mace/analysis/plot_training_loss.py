#!/usr/bin/env python3
"""
MACE Training Visualization Script
Generates loss curves from training.log
"""

import os
import re
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path
import argparse

# Set figure properties
matplotlib.rcParams['font.size'] = 12
matplotlib.rcParams['axes.linewidth'] = 1.5

def parse_mace_training_log(log_file):
    """Parse MACE training.log file to extract training metrics"""
    
    epochs = []
    total_loss = []
    energy_mae = []
    force_mae = []
    
    with open(log_file, 'r') as f:
        lines = f.readlines()
    
    for line in lines:
        # Extract epoch and loss information
        # MACE log format: "Epoch 100: loss=0.1234, MAE_E=12.34 meV, MAE_F=123.4 meV/A"
        epoch_match = re.search(r'Epoch (\d+):', line)
        if epoch_match:
            epoch = int(epoch_match.group(1))
            epochs.append(epoch)
            
            # Extract total loss
            loss_match = re.search(r'loss=([0-9.]+)', line)
            if loss_match:
                total_loss.append(float(loss_match.group(1)))
            
            # Extract MAE values
            mae_e_match = re.search(r'MAE_E=([0-9.]+)', line)
            if mae_e_match:
                energy_mae.append(float(mae_e_match.group(1)))
            
            mae_f_match = re.search(r'MAE_F=([0-9.]+)', line)
            if mae_f_match:
                force_mae.append(float(mae_f_match.group(1)))
    
    return {
        'epochs': np.array(epochs),
        'total_loss': np.array(total_loss),
        'energy_mae': np.array(energy_mae),
        'force_mae': np.array(force_mae)
    }

def plot_training_curves(data, output_dir):
    """Create training curve plots"""
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: Total Loss
    ax = axes[0, 0]
    if len(data['epochs']) > 0 and len(data['total_loss']) > 0:
        ax.semilogy(data['epochs'], data['total_loss'], 'b-', lw=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Total Loss')
        ax.set_title('Training Loss')
        ax.grid(True, alpha=0.3)
    
    # Plot 2: Energy MAE
    ax = axes[0, 1]
    if len(data['epochs']) > 0 and len(data['energy_mae']) > 0:
        ax.plot(data['epochs'], data['energy_mae'], 'g-', lw=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Energy MAE (meV/atom)')
        ax.set_title('Energy Mean Absolute Error')
        ax.grid(True, alpha=0.3)
    
    # Plot 3: Force MAE
    ax = axes[1, 0]
    if len(data['epochs']) > 0 and len(data['force_mae']) > 0:
        ax.plot(data['epochs'], data['force_mae'], 'r-', lw=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Force MAE (meV/Å)')
        ax.set_title('Force Mean Absolute Error')
        ax.grid(True, alpha=0.3)
    
    # Plot 4: Combined normalized plot
    ax = axes[1, 1]
    if len(data['epochs']) > 0:
        # Normalize values for comparison
        if len(data['total_loss']) > 0:
            loss_norm = data['total_loss'] / data['total_loss'][0]
            ax.semilogy(data['epochs'], loss_norm, 'b-', label='Total Loss', lw=2)
        if len(data['energy_mae']) > 0:
            energy_norm = data['energy_mae'] / data['energy_mae'][0]
            ax.semilogy(data['epochs'], energy_norm, 'g-', label='Energy MAE', lw=2)
        if len(data['force_mae']) > 0:
            force_norm = data['force_mae'] / data['force_mae'][0]
            ax.semilogy(data['epochs'], force_norm, 'r-', label='Force MAE', lw=2)
        
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Normalized Values')
        ax.set_title('Training Progress (Normalized)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=300)
    plt.close()

def plot_simple_loss_curve(data, output_dir):
    """Create a simple loss curve plot"""
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    if len(data['epochs']) > 0 and len(data['total_loss']) > 0:
        ax.loglog(data['epochs'], data['total_loss'], 'b-', lw=2, label='Total Loss')
        
        if len(data['energy_mae']) > 0:
            # Convert MAE to approximate loss scale
            energy_loss = np.array(data['energy_mae']) / 1000  # meV to eV
            ax.loglog(data['epochs'], energy_loss, 'g--', lw=2, label='Energy MAE')
        
        if len(data['force_mae']) > 0:
            force_loss = np.array(data['force_mae']) / 1000  # meV/Å to eV/Å
            ax.loglog(data['epochs'], force_loss, 'r--', lw=2, label='Force MAE')
        
        ax.set_xlabel('Epoch', fontsize=14)
        ax.set_ylabel('Loss', fontsize=14)
        ax.set_title('MACE Training Loss', fontsize=16)
        ax.legend(fontsize=12, loc='upper right')
        ax.grid(True, alpha=0.3, which='both')
        
        # Add final values as text
        final_loss = data['total_loss'][-1]
        ax.text(0.02, 0.02, f'Final Loss: {final_loss:.4e}', 
               transform=ax.transAxes, fontsize=11, va='bottom')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'loss_curve.png'), dpi=300)
    plt.close()

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='MACE Training Visualization')
    parser.add_argument('--log-file', type=str, default='training.log',
                       help='Path to MACE training log file')
    parser.add_argument('--output-dir', type=str, default='./plots',
                       help='Output directory for plots')
    parser.add_argument('--style', choices=['separate', 'combined', 'simple'], 
                       default='simple', help='Plot style')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Check if log file exists
    if not os.path.exists(args.log_file):
        print(f"Error: Log file {args.log_file} not found")
        return
    
    # Parse log file
    print(f"Parsing {args.log_file}...")
    data = parse_mace_training_log(args.log_file)
    
    if len(data['epochs']) == 0:
        print("No training data found in log file")
        return
    
    print(f"Found {len(data['epochs'])} epochs of training data")
    
    # Create plots based on style
    if args.style == 'combined':
        plot_training_curves(data, args.output_dir)
        print(f"Saved training curves to {args.output_dir}/training_curves.png")
    else:  # simple or separate
        plot_simple_loss_curve(data, args.output_dir)
        print(f"Saved loss curve to {args.output_dir}/loss_curve.png")
    
    # Print final metrics
    if len(data['total_loss']) > 0:
        print(f"\nFinal metrics:")
        print(f"  Total Loss: {data['total_loss'][-1]:.4e}")
        if len(data['energy_mae']) > 0:
            print(f"  Energy MAE: {data['energy_mae'][-1]:.2f} meV/atom")
        if len(data['force_mae']) > 0:
            print(f"  Force MAE: {data['force_mae'][-1]:.2f} meV/Å")

if __name__ == "__main__":
    main()
