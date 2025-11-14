#!/usr/bin/env python3

import os
import sys
import re
import argparse
import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
from ase.io import read
from mace.calculators import MACECalculator
from sklearn.metrics import r2_score

# Fix import path for direct script execution
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.utils import setup_logging


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='MACE Model Evaluation Script')
    parser.add_argument('--model-path', type=str, required=True,
                        help='Path to the MACE model for evaluation')
    parser.add_argument('--test-file', type=str, required=True,
                        help='Path to test data XYZ file')
    parser.add_argument('--output-dir', type=str, default='./results',
                        help='Output directory')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cpu', 'cuda'],
                        help='Computation device')
    return parser.parse_args()


def extract_extxyz_data(file_path, logger):
    """Extract energy and forces from extended XYZ file"""
    energies = []
    all_forces = []
    
    logger.info(f"Parsing extended XYZ file: {file_path}")
    
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    i = 0
    while i < len(lines):
        # Read number of atoms
        n_atoms = int(lines[i].strip())
        
        # Parse comment line for energy
        comment = lines[i+1].strip()
        energy_match = re.search(r'energy=(-?\d+\.?\d*(?:[eE][+-]?\d+)?)', comment)
        if energy_match:
            energies.append(float(energy_match.group(1)))
        else:
            energies.append(None)
        
        # Read atomic data and extract forces
        forces = []
        for j in range(i+2, i+2+n_atoms):
            parts = lines[j].strip().split()
            # Assume format: element x y z fx fy fz
            if len(parts) >= 7:
                fx, fy, fz = float(parts[4]), float(parts[5]), float(parts[6])
                forces.append([fx, fy, fz])
        
        if len(forces) == n_atoms:
            all_forces.append(np.array(forces))
        else:
            all_forces.append(None)
        
        i += n_atoms + 2
    
    logger.info(f"Extracted {len(energies)} structures from XYZ file")
    return energies, all_forces


def evaluate_model(test_file, model_path, device, logger):
    """
    Evaluate the MACE model on test data
    
    Returns: dict with predictions and metrics
    """
    # First extract reference data from extended XYZ
    energies_ref, forces_ref = extract_extxyz_data(test_file, logger)
    
    # Load structures with ASE
    logger.info(f"Loading structures with ASE")
    test_data = read(test_file, ":")
    logger.info(f"Loaded {len(test_data)} structures")
    
    # Attach reference values to atoms objects
    for i, atoms in enumerate(test_data):
        if i < len(energies_ref) and energies_ref[i] is not None:
            atoms.info['energy'] = energies_ref[i]
        if i < len(forces_ref) and forces_ref[i] is not None:
            atoms.arrays['forces'] = forces_ref[i]
    
    # Load model
    logger.info(f"Loading MACE model from {model_path}")
    mace_calc = MACECalculator(model_paths=[model_path], device=device)
    
    # Collect predictions
    energies_pred = []
    energies_ref_valid = []
    forces_pred_list = []
    forces_ref_list = []
    
    logger.info("Running model evaluation...")
    valid_count = 0
    
    for i, atoms in enumerate(test_data):
        # Get reference values
        energy_ref = atoms.info.get("energy", None)
        forces_ref = atoms.arrays.get("forces", None)
        
        if energy_ref is None or forces_ref is None:
            continue
            
        # Set calculator and get predictions
        atoms.calc = mace_calc
        energy_pred = atoms.get_potential_energy()
        forces_pred = atoms.get_forces()
        
        energies_pred.append(energy_pred)
        energies_ref_valid.append(energy_ref)
        forces_pred_list.append(forces_pred)
        forces_ref_list.append(forces_ref)
        valid_count += 1
        
        if valid_count % 100 == 0:
            logger.info(f"Processed {valid_count} valid structures...")
    
    logger.info(f"Total valid structures: {valid_count}/{len(test_data)}")
    
    if not energies_pred:
        logger.error("No valid data found for evaluation")
        return None
        
    # Convert to arrays
    energies_pred = np.array(energies_pred)
    energies_ref = np.array(energies_ref_valid)
    forces_pred_all = np.concatenate(forces_pred_list, axis=0)
    forces_ref_all = np.concatenate(forces_ref_list, axis=0)
    
    # Calculate metrics
    energy_rmse = np.sqrt(np.mean((energies_pred - energies_ref)**2))
    energy_mae = np.mean(np.abs(energies_pred - energies_ref))
    energy_r2 = r2_score(energies_ref, energies_pred)
    
    force_rmse = np.sqrt(np.mean((forces_pred_all - forces_ref_all)**2))
    force_mae = np.mean(np.abs(forces_pred_all - forces_ref_all))
    force_r2 = r2_score(forces_ref_all.flatten(), forces_pred_all.flatten())
    
    # Log metrics
    logger.info(f"\nPerformance metrics:")
    logger.info(f"Energy RMSE: {energy_rmse:.6f} eV, MAE: {energy_mae:.6f} eV, R²: {energy_r2:.6f}")
    logger.info(f"Force RMSE: {force_rmse:.6f} eV/Å, MAE: {force_mae:.6f} eV/Å, R²: {force_r2:.6f}")
    
    return {
        'energies_pred': energies_pred,
        'energies_ref': energies_ref,
        'forces_pred_all': forces_pred_all,
        'forces_ref_all': forces_ref_all,
        'energy_rmse': energy_rmse,
        'energy_mae': energy_mae,
        'energy_r2': energy_r2,
        'force_rmse': force_rmse,
        'force_mae': force_mae,
        'force_r2': force_r2
    }


def plot_hexbin_comparison(x_data, y_data, mae, rmse, r2, xlabel, ylabel, title, output_path):
    """Create hexbin comparison plot"""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Create hexbin plot
    hb = ax.hexbin(x_data, y_data, gridsize=100, cmap='viridis', bins='log')
    plt.colorbar(hb, label='Count')
    
    # Add ideal line
    min_val = min(np.min(x_data), np.min(y_data))
    max_val = max(np.max(x_data), np.max(y_data))
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Ideal')
    
    # Add metrics to title
    ax.set_title(f'{title}\nMAE = {mae:.4f}, RMSE = {rmse:.4f}, R² = {r2:.4f}')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def main():
    """Main evaluation function"""
    args = parse_args()
    
    # Setup directories
    output_dir = Path(args.output_dir)
    metrics_dir = output_dir / "metrics"
    plots_dir = output_dir / "plots"
    
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    logger = setup_logging(output_dir, 'mace_evaluate')
    logger.info(f"Starting evaluation with config: {args}")
    
    # Check model exists
    if not os.path.exists(args.model_path):
        logger.error(f"Model file not found: {args.model_path}")
        return
        
    # Run evaluation
    results = evaluate_model(args.test_file, args.model_path, args.device, logger)
    
    if results is None:
        return
        
    # Save prediction data
    np.save(metrics_dir / "energies_pred.npy", results['energies_pred'])
    np.save(metrics_dir / "energies_ref.npy", results['energies_ref'])
    np.save(metrics_dir / "forces_pred.npy", results['forces_pred_all'])
    np.save(metrics_dir / "forces_ref.npy", results['forces_ref_all'])
    
    # Save metrics JSON
    metrics = {
        'energy_rmse': float(results['energy_rmse']),
        'energy_mae': float(results['energy_mae']),
        'energy_r2': float(results['energy_r2']),
        'forces_rmse': float(results['force_rmse']),
        'forces_mae': float(results['force_mae']),
        'forces_r2': float(results['force_r2'])
    }
    
    with open(metrics_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Generate plots
    logger.info("Generating comparison plots...")
    
    # Energy plot
    plot_hexbin_comparison(
        results['energies_ref'], results['energies_pred'],
        results['energy_mae'], results['energy_rmse'], results['energy_r2'],
        'DFT Energy (eV)', 'MACE Energy (eV)',
        'Energy Comparison',
        plots_dir / 'energy_comparison.png'
    )
    
    # Force plot
    forces_ref_flat = results['forces_ref_all'].flatten()
    forces_pred_flat = results['forces_pred_all'].flatten()
    
    plot_hexbin_comparison(
        forces_ref_flat, forces_pred_flat,
        results['force_mae'], results['force_rmse'], results['force_r2'],
        'DFT Force (eV/Å)', 'MACE Force (eV/Å)',
        'Force Comparison',
        plots_dir / 'forces_comparison.png'
    )
    
    logger.info(f"Evaluation complete. Results saved to {output_dir}")


if __name__ == "__main__":
    main()
