import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
import torch
import json
import os
from chgnet.model import CHGNet
from pymatgen.core import Structure
from sklearn.metrics import mean_absolute_error, r2_score

# Import logging utilities
from utils import setup_logging

def parse_args():
    parser = argparse.ArgumentParser(description='NNP vs DFT Results Comparison Plotting Script')
    parser.add_argument('--model-path', type=str, required=True,
                        help='Path to trained model (.pth file)')
    parser.add_argument('--json-path', type=str, required=True,
                        help='Path to test data JSON file')
    parser.add_argument('--output-dir', type=str, default='./evaluation',
                        help='Output directory')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cpu', 'cuda'],
                        help='Computation device')
    parser.add_argument('--use-saved-predictions', action='store_true',
                        help='Use saved prediction data instead of recalculating')
    return parser.parse_args()

def load_dataset(json_path, logger):
    """Load test dataset, return structure list and labels"""
    logger.info(f"Loading dataset: {json_path}")
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Construct structure list
    structures = []
    for s in data['structures']:
        structures.append(
            Structure(s['lattice'], s['species'], s['coords'], coords_are_cartesian=False)
        )
    
    # Extract labels
    dft_energies = np.array(data['labels']['energies'])
    dft_forces = data['labels']['forces']
    
    logger.info(f"Successfully loaded {len(structures)} structures")
    return structures, dft_energies, dft_forces

def predict_with_model(model, structures, device, logger):
    """Use model to predict structures"""
    logger.info("Generating predictions using model...")
    nnp_energies = []
    nnp_forces = []
    
    model.eval()
    
    for i, struct in enumerate(structures):
        # Disable gradient tracking to speed up prediction
        with torch.no_grad():
            # Use model's standard prediction function
            pred = model.predict_structure(struct)
            nnp_energies.append(pred['e'])
            nnp_forces.append(pred['f'])
        
        if (i+1) % 100 == 0:
            logger.info(f"Completed prediction for {i+1}/{len(structures)} structures")
    
    logger.info(f"Successfully predicted {len(structures)} structures")
    
    return np.array(nnp_energies), nnp_forces

def load_saved_predictions(output_dir, logger):
    """Load saved prediction results"""
    pred_dir = Path(output_dir) / 'predictions'
    logger.info(f"Loading saved prediction data from {pred_dir}...")
    
    # Load energy data
    dft_energies = np.load(pred_dir / 'dft_energies.npy')
    nnp_energies = np.load(pred_dir / 'nnp_energies.npy')
    
    # Load force data
    dft_forces = np.load(pred_dir / 'dft_forces.npy', allow_pickle=True)
    nnp_forces = np.load(pred_dir / 'nnp_forces.npy', allow_pickle=True)
    
    logger.info("Successfully loaded saved prediction data")
    return dft_energies, nnp_energies, dft_forces, nnp_forces

def calculate_metrics(dft_e, nnp_e, dft_f, nnp_f, logger):
    """Calculate evaluation metrics"""
    # Calculate energy MAE (eV)
    e_mae = mean_absolute_error(dft_e, nnp_e)
    
    # Calculate energy R²
    e_r2 = r2_score(dft_e, nnp_e)
    
    # Check if force data is empty
    if len(dft_f) == 0 or len(nnp_f) == 0:
        logger.warning("No force data available, cannot calculate force metrics")
        return e_mae, e_r2, 0.0, 0.0
    
    # Calculate force MAE (eV/Å) and R²
    f_true_flat = np.concatenate([np.array(f).flatten() for f in dft_f])
    f_pred_flat = np.concatenate([np.array(f).flatten() for f in nnp_f])
    f_mae = mean_absolute_error(f_true_flat, f_pred_flat)
    f_r2 = r2_score(f_true_flat, f_pred_flat)
    
    return e_mae, e_r2, f_mae, f_r2

def plot_comparison(x_data, y_data, mae, r2, xlabel, ylabel, title, output_path, logger):
    """Unified scatter plotting function for both energy and force comparisons"""
    plt.figure(figsize=(8, 6))
    
    # Use scatter plot with circular markers instead of hexbin
    plt.scatter(x_data, y_data, s=10, alpha=0.6, c='blue')
    
    # Add ideal line (y=x)
    min_val = min(np.min(x_data), np.min(y_data))
    max_val = max(np.max(x_data), np.max(y_data))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal line (y=x)')
    
    plt.title(f'{title}\nMAE = {mae:.4f}, R² = {r2:.4f}')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300)
    logger.info(f"Plot saved to: {output_path}")
    plt.close()

def main():
    # Parse command line arguments
    args = parse_args()
    
    # Prepare output directory structure
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Set up logging
    logger = setup_logging(output_dir, 'evaluate')
    logger.info(f"Configuration: {args}")
    
    # Set computation device
    device = torch.device(args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Check if we should use saved predictions
    saved_pred_path = Path(output_dir) / 'predictions'
    use_saved = args.use_saved_predictions and saved_pred_path.exists()
    
    if use_saved:
        # Load saved predictions
        dft_e, nnp_e, dft_f, nnp_f = load_saved_predictions(output_dir, logger)
    else:
        # 1. Load trained model
        logger.info(f"Loading model: {args.model_path}")
        model = CHGNet.load()
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        model.to(device)
        
        # 2. Load test dataset
        structures, dft_e, dft_f = load_dataset(args.json_path, logger)
        
        # 3. Generate predictions
        nnp_e, nnp_f = predict_with_model(model, structures, device, logger)
        
        # Save predictions for future use
        pred_dir = output_dir / 'predictions'
        pred_dir.mkdir(parents=True, exist_ok=True)
        
        np.save(pred_dir / 'dft_energies.npy', dft_e)
        np.save(pred_dir / 'nnp_energies.npy', nnp_e)
        
        # Save force data
        dft_f_array = np.array(dft_f, dtype=object)
        nnp_f_array = np.array(nnp_f, dtype=object)
        
        np.save(pred_dir / 'dft_forces.npy', dft_f_array)
        np.save(pred_dir / 'nnp_forces.npy', nnp_f_array)
        
        logger.info(f"Saved prediction arrays to {pred_dir}")
    
    # Calculate evaluation metrics
    e_mae, e_r2, f_mae, f_r2 = calculate_metrics(dft_e, nnp_e, dft_f, nnp_f, logger)
    logger.info(f"Energy MAE: {e_mae:.6f} eV")
    logger.info(f"Energy R²: {e_r2:.6f}")
    logger.info(f"Force MAE: {f_mae:.6f} eV/Å")
    logger.info(f"Force R²: {f_r2:.6f}")
    
    # Save evaluation metrics
    metrics = {
        'energy_mae': float(e_mae),
        'energy_r2': float(e_r2),
        'forces_mae': float(f_mae),
        'forces_r2': float(f_r2)
    }
    metrics_dir = output_dir / 'predictions'
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Saved metrics to {metrics_dir / 'metrics.json'}")
    
    # 4. Create comparison plots with unified style (both as hexbin)
    # Create plots directory
    plots_dir = output_dir / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Energy comparison
    plot_comparison(
        dft_e, nnp_e, 
        e_mae, e_r2,
        'DFT Energy (eV)', 'NNP Predicted Energy (eV)',
        'DFT vs NNP Energy Comparison',
        plots_dir / 'energy_comparison.png',
        logger
    )
    
    # Force comparison (if data available)
    if len(dft_f) > 0 and len(nnp_f) > 0:
        # Flatten force arrays
        f_true_flat = np.concatenate([np.array(f).flatten() for f in dft_f])
        f_pred_flat = np.concatenate([np.array(f).flatten() for f in nnp_f])
        
        plot_comparison(
            f_true_flat, f_pred_flat,
            f_mae, f_r2,
            'DFT Force (eV/Å)', 'NNP Predicted Force (eV/Å)',
            'DFT vs NNP Force Comparison',
            plots_dir / 'forces_comparison.png',
            logger
        )
    
    logger.info(f"All plots saved to: {plots_dir}")
    logger.info("Evaluation complete!")

if __name__ == '__main__':
    main()