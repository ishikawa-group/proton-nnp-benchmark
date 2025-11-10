import argparse
import os
import glob
import sys
import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path
import re

from ase.io import read
from mattersim.forcefield.potential import Potential

# Import the custom utilities
from utils import setup_logging, create_directories


def parse_args():
    """
    Parse command line arguments for MatterSim evaluation
    This function uses argparse to define and parse command line arguments
    for evaluating a MatterSim model. It includes options for specifying the model path,
    test file, output directory, device, and whether to use saved predictions or include forces/stresses.

    Args:
        None

    Returns:
        argparse.Namespace: Parsed command line arguments.
    """

    parser = argparse.ArgumentParser(description='MatterSim Model Evaluation Script')

    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the trained MatterSim model for evaluation"
    )
    parser.add_argument(
        "--test_file",
        type=str,
        default="data/test.xyz",
        help="Path to test data XYZ file"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (if None, uses model directory)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=['cpu', 'cuda'],
        help="Computation device"
    )
    parser.add_argument(
        "--use_saved_predictions",
        action="store_true",
        help="Use saved prediction data if available"
    )
    parser.add_argument(
        "--include_forces",
        action="store_true",
        help="Include force predictions in evaluation"
    )
    parser.add_argument(
        "--include_stresses",
        action="store_true",
        help="Include stress predictions in evaluation"
    )

    return parser.parse_args()


def extract_reference_data(file_path, logger):
    """
    Extract reference energies and forces from an XYZ file.
    This function reads an XYZ file and extracts the reference energies and forces
    for each atomic structure, returning them as lists.

    Args:
        file_path (str): Path to the XYZ file.
        logger (Logger): Logger instance for logging messages.

    Returns:
        tuple: A tuple containing:
            - atoms_list (list): List of ASE Atoms objects.
            - energies (list): List of reference energies for each structure.
            - forces (list): List of reference forces for each structure.
    """

    try:
        atoms_list = read(file_path, index=":")
        logger.info(f"Successfully read {len(atoms_list)} atomic structures")

        # Extract reference energies and forces from the XYZ file
        energies = []
        forces = []

        with open(file_path, 'r') as f:
            lines = f.readlines()

        i = 0
        while i < len(lines):
            try:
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
                force_array = []
                for j in range(i+2, i+2+n_atoms):
                    if j < len(lines):
                        parts = lines[j].strip().split()
                        # Format: "element x y z fx fy fz"
                        if len(parts) >= 7:
                            fx, fy, fz = float(parts[4]), float(parts[5]), float(parts[6])
                            force_array.append([fx, fy, fz])

                forces.append(np.array(force_array) if len(force_array) == n_atoms else None)
                i += n_atoms + 2
            except Exception as e:
                logger.error(f"Error parsing line {i}: {e}")
                i += 1  # Try to recover

        # Attach reference data to the atomic objects
        for i, atoms in enumerate(atoms_list):
            if i < len(energies) and energies[i] is not None:
                atoms.info['energy'] = energies[i]
                # Store the number of atoms for per-atom calculations
                atoms.info['n_atoms'] = len(atoms)
            if i < len(forces) and forces[i] is not None:
                atoms.arrays['forces'] = forces[i]

        return atoms_list, energies, forces
    except Exception as e:
        logger.error(f"Error reading or processing file {file_path}: {e}")
        return [], [], []


def evaluate_model(val_file, model_path, output_dir, device, include_forces, include_stresses, logger):
    """
    Evaluate the finetuned MatterSim model on validation data.

    Args:
        val_file (str): Path to the validation data file (XYZ format).
        model_path (str): Path to the trained MatterSim model.
        output_dir (str): Directory to save evaluation results.
        device (str): Device to run the evaluation on ('cpu' or 'cuda').
        include_forces (bool): Whether to include force predictions in evaluation.
        include_stresses (bool): Whether to include stress predictions in evaluation.
        logger (Logger): Logger instance for logging messages.

    Returns:
        dict: A dictionary containing prediction data and evaluation metrics.
    """

    logger.info(f"Evaluating model {model_path} on {val_file}")

    # Extract reference data
    logger.info("Extracting reference data from XYZ file...")
    atoms_list, ref_energies, ref_forces = extract_reference_data(val_file, logger)

    if not atoms_list:
        logger.error("No valid test data found.")
        return None

    # Load the model
    logger.info(f"Loading model: {model_path}")
    try:
        calculator = Potential.from_checkpoint(
            load_path=model_path,
            device=device
        )
        logger.info("Model loaded successfully.")
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return None

    # Collect predictions
    energies_pred = []
    energies_ref = []
    forces_pred_list = []
    forces_ref_list = []

    # For per-atom energy calculations
    energies_per_atom_pred = []
    energies_per_atom_ref = []
    atom_counts = []

    # Predict for each atomic structure
    logger.info("Starting prediction...")
    valid_configs = 0

    for i, atoms in enumerate(atoms_list):
        try:
            # Get reference values
            energy_ref = ref_energies[i] if i < len(ref_energies) and ref_energies[i] is not None else None
            forces_ref_i = ref_forces[i] if include_forces and i < len(
                ref_forces) and ref_forces[i] is not None else None

            if energy_ref is None:
                logger.warning(f"Configuration {i+1}: No reference energy found, skipping.")
                continue

            # Set calculator and compute properties
            atoms.calc = calculator
            energy_pred = atoms.get_potential_energy()
            forces_pred_i = atoms.get_forces() if include_forces else None

            # Get atom count for per-atom energy calculation
            n_atoms = len(atoms)
            atom_counts.append(n_atoms)

            # Calculate per-atom energies
            energy_per_atom_pred = energy_pred / n_atoms
            energy_per_atom_ref = energy_ref / n_atoms

            # Store results
            energies_pred.append(energy_pred)
            energies_ref.append(energy_ref)
            energies_per_atom_pred.append(energy_per_atom_pred)
            energies_per_atom_ref.append(energy_per_atom_ref)

            if include_forces and forces_ref_i is not None:
                forces_pred_list.append(forces_pred_i)
                forces_ref_list.append(forces_ref_i)

            valid_configs += 1

            # Print detailed info for the first few predictions
            if i < 3:
                logger.info(f"Structure {i+1} prediction:")
                logger.info(f"Predicted energy: {energy_pred:.6f} eV, Reference energy: {energy_ref:.6f} eV")
                logger.info(f"Per-atom predicted energy: {energy_per_atom_pred:.6f} eV/atom, "
                            f"Per-atom reference energy: {energy_per_atom_ref:.6f} eV/atom")
                if include_forces and forces_ref_i is not None:
                    force_rmse = np.sqrt(np.mean((forces_pred_i - forces_ref_i)**2))
                    logger.info(f"Forces RMSE: {force_rmse:.6f} eV/Å")

            if valid_configs % 10 == 0:
                logger.info(f"Processed {valid_configs} configurations...")

        except Exception as e:
            logger.error(f"Error calculating properties for configuration {i+1}: {e}")
            continue

    logger.info(f"Total valid configurations: {valid_configs}/{len(atoms_list)}")

    # Exit if no valid data was found
    if not energies_pred:
        logger.error("No valid prediction data found.")
        return None

    # Compute errors for total energy
    energies_pred = np.array(energies_pred)
    energies_ref = np.array(energies_ref)
    energy_rmse = np.sqrt(np.mean((energies_pred - energies_ref)**2))
    energy_mae = np.mean(np.abs(energies_pred - energies_ref))

    logger.info(f"Total Energy RMSE: {energy_rmse:.6f} eV")
    logger.info(f"Total Energy MAE: {energy_mae:.6f} eV")

    # Compute errors for per-atom energy
    energies_per_atom_pred = np.array(energies_per_atom_pred)
    energies_per_atom_ref = np.array(energies_per_atom_ref)
    energy_per_atom_rmse = np.sqrt(np.mean((energies_per_atom_pred - energies_per_atom_ref)**2))
    energy_per_atom_mae = np.mean(np.abs(energies_per_atom_pred - energies_per_atom_ref))

    logger.info(f"Per-atom Energy RMSE: {energy_per_atom_rmse:.6f} eV/atom")
    logger.info(f"Per-atom Energy MAE: {energy_per_atom_mae:.6f} eV/atom")

    # Compute force RMSE if forces exist
    force_rmse = None
    force_mae = None
    forces_pred_all = None
    forces_ref_all = None

    if include_forces and forces_pred_list:
        forces_pred_all = np.concatenate(forces_pred_list)
        forces_ref_all = np.concatenate(forces_ref_list)
        force_rmse = np.sqrt(np.mean((forces_pred_all - forces_ref_all)**2))
        force_mae = np.mean(np.abs(forces_pred_all - forces_ref_all))

        logger.info(f"Forces RMSE: {force_rmse:.6f} eV/Å")
        logger.info(f"Forces MAE: {force_mae:.6f} eV/Å")

    # Create predictions directory
    predictions_dir = os.path.join(output_dir, "predictions")
    os.makedirs(predictions_dir, exist_ok=True)

    # Save predictions for later use
    np.save(os.path.join(predictions_dir, "energies_pred.npy"), energies_pred)
    np.save(os.path.join(predictions_dir, "energies_ref.npy"), energies_ref)
    np.save(os.path.join(predictions_dir, "energies_per_atom_pred.npy"), energies_per_atom_pred)
    np.save(os.path.join(predictions_dir, "energies_per_atom_ref.npy"), energies_per_atom_ref)

    if include_forces and forces_pred_all is not None:
        np.save(os.path.join(predictions_dir, "forces_pred.npy"), forces_pred_all)
        np.save(os.path.join(predictions_dir, "forces_ref.npy"), forces_ref_all)

    logger.info(f"Saved prediction data to {predictions_dir}")

    # Save metrics to JSON file
    metrics = {
        'energy_rmse': float(energy_rmse),
        'energy_mae': float(energy_mae),
        'energy_per_atom_rmse': float(energy_per_atom_rmse),
        'energy_per_atom_mae': float(energy_per_atom_mae)
    }

    if force_rmse is not None:
        metrics['force_rmse'] = float(force_rmse)
        metrics['force_mae'] = float(force_mae)

    with open(os.path.join(predictions_dir, "metrics.json"), 'w') as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"Saved metrics to {predictions_dir}/metrics.json")

    # Prepare data for plotting and return
    prediction_data = {
        'energies_pred': energies_pred,
        'energies_ref': energies_ref,
        'energies_per_atom_pred': energies_per_atom_pred,
        'energies_per_atom_ref': energies_per_atom_ref,
        'forces_pred_all': forces_pred_all,
        'forces_ref_all': forces_ref_all,
        'energy_rmse': energy_rmse,
        'energy_mae': energy_mae,
        'energy_per_atom_rmse': energy_per_atom_rmse,
        'energy_per_atom_mae': energy_per_atom_mae,
        'force_rmse': force_rmse,
        'force_mae': force_mae
    }

    return prediction_data


def plot_comparison(x_data, y_data, rmse, r2, xlabel, ylabel, title, output_path, logger):
    """
    Unified hexbin plotting function following CHGNet format

    Args:
        x_data (np.ndarray): Data for the x-axis (predicted values).
        y_data (np.ndarray): Data for the y-axis (reference values).
        rmse (float): Root Mean Square Error of the predictions.
        r2 (float): Coefficient of determination (R²) of the predictions.
        xlabel (str): Label for the x-axis.
        ylabel (str): Label for the y-axis.
        title (str): Title of the plot.
        output_path (str): Path to save the plot image.
        logger (Logger): Logger instance for logging messages.

    Returns:
        None
    """

    # Plot with adjusted figure size to match CHGNet style (8×6)
    plt.figure(figsize=(8, 6))

    # Create hexbin plot for better visualization of dense data
    hb = plt.hexbin(x_data, y_data, gridsize=100, cmap='viridis', bins='log')
    plt.colorbar(hb, label='Count')

    # Add identity line (y=x)
    min_val = min(np.min(x_data), np.min(y_data))
    max_val = max(np.max(x_data), np.max(y_data))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal line (y=x)')

    plt.title(f'{title}\nRMSE = {rmse:.4f}, R² = {r2:.4f}')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(output_path, dpi=300)
    logger.info(f"Plot saved to: {output_path}")
    plt.close()


def create_plots(prediction_data, output_dir, logger):
    """
    Create hexbin plots for per-atom energy and forces following CHGNet format.
    Only creates the two focused plots (per-atom energy and forces) without the combined plot.

    Args:
        prediction_data (dict): Dictionary containing prediction data and metrics.
        output_dir (str): Directory to save the plots.
        logger (Logger): Logger instance for logging messages.
    Returns:
        None
    """

    # Extract data
    energies_per_atom_pred = prediction_data['energies_per_atom_pred']
    energies_per_atom_ref = prediction_data['energies_per_atom_ref']
    forces_pred_all = prediction_data['forces_pred_all']
    forces_ref_all = prediction_data['forces_ref_all']
    energy_per_atom_rmse = prediction_data['energy_per_atom_rmse']
    force_rmse = prediction_data['force_rmse']

    # Create plots directory
    plots_dir = os.path.join(output_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)

    # Calculate R² for per-atom energy
    energy_per_atom_r2 = 1 - np.sum((energies_per_atom_pred - energies_per_atom_ref)**2) / \
        np.sum((energies_per_atom_ref - np.mean(energies_per_atom_ref))**2)

    # Plot per-atom energy comparison
    plot_comparison(
        energies_per_atom_ref,
        energies_per_atom_pred,
        energy_per_atom_rmse,
        energy_per_atom_r2,
        'DFT Energy per Atom (eV/atom)',
        'MatterSim Predicted Energy per Atom (eV/atom)',
        'DFT vs MatterSim Per-atom Energy Comparison',
        os.path.join(plots_dir, 'per_atom_energy_comparison.png'),
        logger
    )

    # Plot force comparison if available
    if forces_pred_all is not None and forces_ref_all is not None:
        # Calculate R² for forces
        force_r2 = 1 - np.sum((forces_pred_all.flatten() - forces_ref_all.flatten())**2) / \
            np.sum((forces_ref_all.flatten() - np.mean(forces_ref_all.flatten()))**2)

        # Plot force comparison
        plot_comparison(
            forces_ref_all.flatten(),
            forces_pred_all.flatten(),
            force_rmse,
            force_r2,
            'DFT Force (eV/Å)',
            'MatterSim Predicted Force (eV/Å)',
            'DFT vs MatterSim Force Comparison',
            os.path.join(plots_dir, 'forces_comparison.png'),
            logger
        )

    logger.info("All plots have been created successfully.")


def main():
    """
    Main function to evaluate a MatterSim model.
    """

    # Parse arguments
    args = parse_args()

    # Determine output directory
    if args.output_dir is None:
        # If no output directory is specified, use the directory containing the model
        model_dir = os.path.dirname(os.path.abspath(args.model_path))
        output_dir = model_dir
    else:
        output_dir = args.output_dir

    # Create necessary directories
    create_directories(output_dir)

    # Setup logging
    logger = setup_logging(output_dir, 'mattersim_evaluate')

    # Log the configuration
    logger.info(f"Evaluation configuration: {args}")

    # Check if model exists
    model_path = args.model_path
    if not os.path.exists(model_path):
        logger.error(f"Model file {model_path} does not exist!")
        # Try to find other possible model files
        model_files = glob.glob(f"{os.path.dirname(model_path)}/*.pth")
        if model_files:
            model_path = model_files[0]
            logger.info(f"Using alternative model file: {model_path}")
        else:
            logger.error("No model file found. Please check if training is complete.")
            sys.exit(1)

    # Check if test file exists
    if not os.path.exists(args.test_file):
        logger.error(f"Test file {args.test_file} does not exist!")
        sys.exit(1)

    # Check for saved predictions
    predictions_dir = os.path.join(output_dir, "predictions")
    saved_predictions_exist = (
        os.path.exists(predictions_dir) and
        os.path.exists(os.path.join(predictions_dir, "energies_pred.npy")) and
        os.path.exists(os.path.join(predictions_dir, "energies_ref.npy")) and
        os.path.exists(os.path.join(predictions_dir, "energies_per_atom_pred.npy")) and
        os.path.exists(os.path.join(predictions_dir, "energies_per_atom_ref.npy"))
    )

    # Additional checks for force predictions if needed
    if args.include_forces:
        saved_predictions_exist = (saved_predictions_exist and
                                   os.path.exists(os.path.join(predictions_dir, "forces_pred.npy")) and
                                   os.path.exists(os.path.join(predictions_dir, "forces_ref.npy"))
                                   )

    # Load saved predictions or run evaluation
    if args.use_saved_predictions and saved_predictions_exist:
        logger.info("Loading saved prediction data")

        # Load the saved prediction files
        energies_pred = np.load(os.path.join(predictions_dir, "energies_pred.npy"))
        energies_ref = np.load(os.path.join(predictions_dir, "energies_ref.npy"))
        energies_per_atom_pred = np.load(os.path.join(predictions_dir, "energies_per_atom_pred.npy"))
        energies_per_atom_ref = np.load(os.path.join(predictions_dir, "energies_per_atom_ref.npy"))

        # Try to load metrics from JSON if available
        metrics_file = os.path.join(predictions_dir, "metrics.json")
        if os.path.exists(metrics_file):
            with open(metrics_file, 'r') as f:
                metrics = json.load(f)

            energy_rmse = metrics.get('energy_rmse', np.sqrt(np.mean((energies_pred - energies_ref)**2)))
            energy_mae = metrics.get('energy_mae', np.mean(np.abs(energies_pred - energies_ref)))
            energy_per_atom_rmse = metrics.get('energy_per_atom_rmse', np.sqrt(
                np.mean((energies_per_atom_pred - energies_per_atom_ref)**2)))
            energy_per_atom_mae = metrics.get('energy_per_atom_mae', np.mean(
                np.abs(energies_per_atom_pred - energies_per_atom_ref)))

            logger.info(f"Loaded metrics from {metrics_file}")
        else:
            # Calculate metrics
            energy_rmse = np.sqrt(np.mean((energies_pred - energies_ref)**2))
            energy_mae = np.mean(np.abs(energies_pred - energies_ref))
            energy_per_atom_rmse = np.sqrt(np.mean((energies_per_atom_pred - energies_per_atom_ref)**2))
            energy_per_atom_mae = np.mean(np.abs(energies_per_atom_pred - energies_per_atom_ref))

        logger.info(f"Energy RMSE from saved data: {energy_rmse:.6f} eV")
        logger.info(f"Energy MAE from saved data: {energy_mae:.6f} eV")
        logger.info(f"Per-atom Energy RMSE from saved data: {energy_per_atom_rmse:.6f} eV/atom")
        logger.info(f"Per-atom Energy MAE from saved data: {energy_per_atom_mae:.6f} eV/atom")

        # Load force data if available and requested
        forces_pred_all = None
        forces_ref_all = None
        force_rmse = None
        force_mae = None

        if args.include_forces and os.path.exists(os.path.join(predictions_dir, "forces_pred.npy")):
            forces_pred_all = np.load(os.path.join(predictions_dir, "forces_pred.npy"))
            forces_ref_all = np.load(os.path.join(predictions_dir, "forces_ref.npy"))

            if os.path.exists(metrics_file):
                force_rmse = metrics.get('force_rmse', np.sqrt(np.mean((forces_pred_all - forces_ref_all)**2)))
                force_mae = metrics.get('force_mae', np.mean(np.abs(forces_pred_all - forces_ref_all)))
            else:
                force_rmse = np.sqrt(np.mean((forces_pred_all - forces_ref_all)**2))
                force_mae = np.mean(np.abs(forces_pred_all - forces_ref_all))

            logger.info(f"Force RMSE from saved data: {force_rmse:.6f} eV/Å")
            logger.info(f"Force MAE from saved data: {force_mae:.6f} eV/Å")

        prediction_data = {
            'energies_pred': energies_pred,
            'energies_ref': energies_ref,
            'energies_per_atom_pred': energies_per_atom_pred,
            'energies_per_atom_ref': energies_per_atom_ref,
            'forces_pred_all': forces_pred_all,
            'forces_ref_all': forces_ref_all,
            'energy_rmse': energy_rmse,
            'energy_mae': energy_mae,
            'energy_per_atom_rmse': energy_per_atom_rmse,
            'energy_per_atom_mae': energy_per_atom_mae,
            'force_rmse': force_rmse,
            'force_mae': force_mae
        }
    else:
        logger.info("Evaluating model performance")
        prediction_data = evaluate_model(
            args.test_file,
            model_path,
            output_dir,
            args.device,
            args.include_forces,
            args.include_stresses,
            logger
        )

    if prediction_data:
        create_plots(prediction_data, output_dir, logger)
        logger.info("Model validation complete. Results have been saved as image files.")
    else:
        logger.error("Model validation failed, no prediction data generated.")


if __name__ == "__main__":
    main()
