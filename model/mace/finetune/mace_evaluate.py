import os
import re
import argparse
import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
from ase.io import read
from mace.calculators import MACECalculator
from sklearn.metrics import mean_absolute_error, r2_score

# Import logging utility
from ..common.utils import setup_logging


def parse_args():
    """
    Parse command line arguments

    Args:
        None

    Returns:
        args (argparse.Namespace): Parsed command line arguments.
    """
    parser = argparse.ArgumentParser(description='MACE Model Evaluation Script')
    parser.add_argument('--model-path', type=str, required=True,
                        help='Path to the MACE model for evaluation')
    parser.add_argument('--test-file', type=str, default="data/test.xyz",
                        help='Path to test data XYZ file')
    parser.add_argument('--output-dir', type=str, default='./results',
                        help='Output directory')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cpu', 'cuda'],
                        help='Computation device')
    parser.add_argument('--use-saved-predictions', action='store_true',
                        help='Use saved prediction data if available')
    return parser.parse_args()


def extract_data_from_extxyz(file_path, logger):
    """
    Extract energy and force data from an extended XYZ file

    Args:
        file_path (str): Path to the extended XYZ file.
        logger (logging.Logger): Logger instance for logging messages.

    Returns:
        energies (list): List of energies extracted from the file.
        all_forces (list): List of forces extracted from the file, each entry is a numpy array.
    """

    structures = []
    energies = []
    all_forces = []

    logger.info(f"Extracting data from XYZ file: {file_path}")

    # Read the file directly without try-except since we'll let caller handle any IO errors
    with open(file_path, 'r') as f:
        lines = f.readlines()

    i = 0
    structures_count = 0
    while i < len(lines):
        n_atoms = int(lines[i].strip())
        comment = lines[i+1].strip()

        # Extract energy
        energy_match = re.search(r'energy=(-?\d+\.\d+)', comment)
        if energy_match:
            energy = float(energy_match.group(1))
            energies.append(energy)
        else:
            energies.append(None)

        # Extract forces
        forces = []
        for j in range(i+2, i+2+n_atoms):
            if j < len(lines):
                parts = lines[j].strip().split()
                if len(parts) >= 7:  # Assuming format is "element x y z fx fy fz"
                    fx, fy, fz = float(parts[4]), float(parts[5]), float(parts[6])
                    forces.append([fx, fy, fz])

        if len(forces) == n_atoms:
            all_forces.append(np.array(forces))
        else:
            all_forces.append(None)

        structures.append((n_atoms, comment))
        structures_count += 1
        i += n_atoms + 2  # Move to the next structure

    logger.info(f"Successfully extracted data for {structures_count} structures")
    return energies, all_forces


def evaluate_model(val_file, model_path, device, logger, predictions_dir):
    """
    Evaluate the finetuned MACE model on validation data.

    Args:
        val_file (str): Path to the validation data file (XYZ format).
        model_path (str): Path to the finetuned MACE model.
        device (str): Device to run the evaluation on ('cpu' or 'cuda').
        logger (logging.Logger): Logger instance for logging messages.
        predictions_dir (Path): Directory to save prediction results.

    Returns:
        prediction_data (dict): Dictionary containing prediction results and metrics.
    """

    logger.info(f"Evaluating model {model_path} on {val_file}")

    # Read the validation data using ASE
    val_data = read(val_file, ":")
    logger.info(f"Successfully read {len(val_data)} atomic structures")

    # Extract reference data from XYZ file
    logger.info("Extracting reference values from the XYZ file...")
    energies, forces = extract_data_from_extxyz(val_file, logger)
    logger.info(f"Extracted {len(energies)} energy values and {len(forces)} sets of force data")

    # Attach the reference values to the atomic objects
    for i, atoms in enumerate(val_data):
        if i < len(energies) and energies[i] is not None:
            atoms.info['energy'] = energies[i]

        if i < len(forces) and forces[i] is not None:
            atoms.arrays['forces'] = forces[i]

    # Load the finetuned model
    logger.info(f"Loading MACE model from {model_path}")
    mace_calc = MACECalculator(model_paths=[model_path], device=device)

    # Lists to store predictions and reference values
    energies_pred = []
    energies_ref = []
    forces_pred_list = []
    forces_ref_list = []

    logger.info("Starting model predictions and comparisons on the validation set...")
    valid_configs = 0

    for i, atoms in enumerate(val_data):
        # Get reference values
        energy_ref = atoms.info.get("energy", None)
        forces_ref = atoms.arrays.get("forces", None)

        if energy_ref is None or forces_ref is None:
            logger.warning(f"Configuration {i+1}: Reference values not found, skipping this configuration.")
            continue

        # Set calculator and compute properties
        atoms.calc = mace_calc

        # Get predictions
        energy_pred = atoms.get_potential_energy()
        forces_pred = atoms.get_forces()

        energies_pred.append(energy_pred)
        energies_ref.append(energy_ref)
        forces_pred_list.append(forces_pred)
        forces_ref_list.append(forces_ref)
        valid_configs += 1

        if valid_configs % 10 == 0:
            logger.info(f"Processed {valid_configs} configurations...")

    logger.info(f"Total valid configurations: {valid_configs}/{len(val_data)}")

    # Exit if no valid data was found
    if not energies_pred:
        logger.error("No valid prediction data found.")
        return None

    # Calculate metrics (matching CHGNet style)
    energies_pred = np.array(energies_pred)
    energies_ref = np.array(energies_ref)

    forces_pred_all = np.concatenate(forces_pred_list, axis=0)
    forces_ref_all = np.concatenate(forces_ref_list, axis=0)

    # Calculate enhanced metrics
    energy_rmse = np.sqrt(np.mean((energies_pred - energies_ref)**2))
    energy_mae = np.mean(np.abs(energies_pred - energies_ref))
    energy_r2 = r2_score(energies_ref, energies_pred)

    force_rmse = np.sqrt(np.mean((forces_pred_all - forces_ref_all)**2))
    force_mae = np.mean(np.abs(forces_pred_all - forces_ref_all))
    force_r2 = r2_score(forces_ref_all.flatten(), forces_pred_all.flatten())

    # Log error statistics
    logger.info("\nPerformance metrics:")
    logger.info(f"Energy RMSE: {energy_rmse:.6f} eV")
    logger.info(f"Energy MAE: {energy_mae:.6f} eV")
    logger.info(f"Energy R²: {energy_r2:.6f}")
    logger.info(f"Force RMSE: {force_rmse:.6f} eV/Å")
    logger.info(f"Force MAE: {force_mae:.6f} eV/Å")
    logger.info(f"Force R²: {force_r2:.6f}")

    # Save predictions for later use
    np.save(predictions_dir / "energies_pred.npy", energies_pred)
    np.save(predictions_dir / "energies_ref.npy", energies_ref)
    np.save(predictions_dir / "forces_pred.npy", forces_pred_all)
    np.save(predictions_dir / "forces_ref.npy", forces_ref_all)

    logger.info(f"Saved prediction data to {predictions_dir}")

    prediction_data = {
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

    return prediction_data


def plot_comparison(x_data, y_data, mae, rmse, r2, xlabel, ylabel, title, output_path, logger):
    """
    Unified hexbin plotting function for both energy and force comparisons

    Args:
        x_data (np.ndarray): Reference values (e.g., DFT energies or forces).
        y_data (np.ndarray): Predicted values (e.g., MACE predicted energies or forces).
        mae (float): Mean Absolute Error.
        rmse (float): Root Mean Square Error.
        r2 (float): Coefficient of determination (R²).
        xlabel (str): Label for the x-axis.
        ylabel (str): Label for the y-axis.
        title (str): Title of the plot.
        output_path (Path): Path to save the plot.
        logger (logging.Logger): Logger instance for logging messages.

    Returns:
        None
    """

    plt.figure(figsize=(8, 6))

    hb = plt.hexbin(x_data, y_data, gridsize=100, cmap='viridis', bins='log')
    plt.colorbar(hb, label='Count')

    # Add ideal line (y=x)
    min_val = min(np.min(x_data), np.min(y_data))
    max_val = max(np.max(x_data), np.max(y_data))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal line (y=x)')

    plt.title(f'{title}\nMAE = {mae:.4f}, RMSE = {rmse:.4f}, R² = {r2:.4f}')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(output_path, dpi=300)
    logger.info(f"Plot saved to: {output_path}")
    plt.close()


def plot_validation_results(prediction_data, plots_dir, logger):
    """
    Create and save validation plots comparing predicted and reference values.
    Updated to match CHGNet plotting style.

    Args:
        prediction_data (dict): Dictionary containing prediction results and metrics.
        plots_dir (Path): Directory to save the plots.
        logger (logging.Logger): Logger instance for logging messages.

    Returns:
        None
    """

    # Extract data
    energies_pred = prediction_data['energies_pred']
    energies_ref = prediction_data['energies_ref']
    forces_pred_all = prediction_data['forces_pred_all']
    forces_ref_all = prediction_data['forces_ref_all']
    energy_rmse = prediction_data['energy_rmse']
    energy_mae = prediction_data['energy_mae']
    energy_r2 = prediction_data['energy_r2']
    force_rmse = prediction_data['force_rmse']
    force_mae = prediction_data['force_mae']
    force_r2 = prediction_data['force_r2']

    # 1. Energy comparison plot (hexbin style)
    logger.info("Generating energy comparison plot")
    plot_comparison(
        energies_ref, energies_pred,
        energy_mae, energy_rmse, energy_r2,
        'DFT Energy (eV)', 'MACE Predicted Energy (eV)',
        'DFT vs MACE Energy Comparison',
        plots_dir / 'energy_comparison.png',
        logger
    )

    # 2. Force comparison plot (hexbin style)
    logger.info("Generating force comparison plot")
    forces_ref_flat = forces_ref_all.flatten()
    forces_pred_flat = forces_pred_all.flatten()

    plot_comparison(
        forces_ref_flat, forces_pred_flat,
        force_mae, force_rmse, force_r2,
        'DFT Force (eV/Å)', 'MACE Predicted Force (eV/Å)',
        'DFT vs MACE Force Comparison',
        plots_dir / 'forces_comparison.png',
        logger
    )


def main():
    """
    Main function to evaluate a MACE model.
    """
    # Parse arguments
    args = parse_args()

    # Prepare output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create predictions directory
    predictions_dir = output_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    # Create plots directory
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Setup logging
    logger = setup_logging(output_dir, 'mace_evaluate')

    # Log the configuration
    logger.info(f"Evaluation configuration: {args}")

    # Check if model exists
    model_path = args.model_path
    if not os.path.exists(model_path):
        logger.error(f"Model file not found: {model_path}")
        return

    # Check for saved predictions
    saved_predictions_exist = (
        predictions_dir.exists() and
        os.path.exists(predictions_dir / "energies_pred.npy") and
        os.path.exists(predictions_dir / "energies_ref.npy") and
        os.path.exists(predictions_dir / "forces_pred.npy") and
        os.path.exists(predictions_dir / "forces_ref.npy")
    )

    # Simplified logic for loading saved predictions without unnecessary try-except
    if args.use_saved_predictions and saved_predictions_exist:
        logger.info("Loading saved prediction data")

        # Load the saved prediction files
        energies_pred = np.load(predictions_dir / "energies_pred.npy")
        energies_ref = np.load(predictions_dir / "energies_ref.npy")
        forces_pred_all = np.load(predictions_dir / "forces_pred.npy")
        forces_ref_all = np.load(predictions_dir / "forces_ref.npy")

        # Calculate metrics (updated to match CHGNet style)
        energy_rmse = np.sqrt(np.mean((energies_pred - energies_ref)**2))
        energy_mae = np.mean(np.abs(energies_pred - energies_ref))
        energy_r2 = r2_score(energies_ref, energies_pred)

        force_rmse = np.sqrt(np.mean((forces_pred_all - forces_ref_all)**2))
        force_mae = np.mean(np.abs(forces_pred_all - forces_ref_all))
        force_r2 = r2_score(forces_ref_all.flatten(), forces_pred_all.flatten())

        logger.info(f"Energy RMSE from saved data: {energy_rmse:.6f} eV")
        logger.info(f"Energy MAE from saved data: {energy_mae:.6f} eV")
        logger.info(f"Energy R² from saved data: {energy_r2:.6f}")
        logger.info(f"Force RMSE from saved data: {force_rmse:.6f} eV/Å")
        logger.info(f"Force MAE from saved data: {force_mae:.6f} eV/Å")
        logger.info(f"Force R² from saved data: {force_r2:.6f}")

        prediction_data = {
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
    else:
        logger.info("Evaluating model performance")
        prediction_data = evaluate_model(args.test_file, model_path, args.device, logger, predictions_dir)

    if prediction_data:
        # Save metrics as JSON (matching CHGNet style)
        metrics = {
            'energy_rmse': float(prediction_data['energy_rmse']),
            'energy_mae': float(prediction_data['energy_mae']),
            'energy_r2': float(prediction_data['energy_r2']),
            'forces_rmse': float(prediction_data['force_rmse']),
            'forces_mae': float(prediction_data['force_mae']),
            'forces_r2': float(prediction_data['force_r2'])
        }

        with open(predictions_dir / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Saved metrics to {predictions_dir / 'metrics.json'}")

        # Generate plots with updated style
        plot_validation_results(prediction_data, plots_dir, logger)
        logger.info(f"Model validation complete. Results have been saved to {plots_dir}")
    else:
        logger.error("Model validation failed, no prediction data generated.")


if __name__ == "__main__":
    main()
