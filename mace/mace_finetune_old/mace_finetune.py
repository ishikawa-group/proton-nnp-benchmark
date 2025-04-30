import os
import re
import sys
import glob
import yaml
import warnings
import logging
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from ase.io import read
from mace.calculators import MACECalculator

# Suppress warnings
warnings.filterwarnings("ignore")


def create_directories():
    """
    Create necessary directories for the MACE finetuning process.
    """
    for directory in ["config", "MACE_models", "data"]:
        os.makedirs(directory, exist_ok=True)
    print("Directories created successfully.")


def load_config(config_path="config/mace_config.yml"):
    """
    Load configuration from mace_config.yml

    Args:
        config_path (str): Path to the config file

    Returns:
        dict: Configuration dictionary
    """
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        print(f"Successfully loaded configuration from {config_path}")
        return config
    except Exception as e:
        print(f"Error loading configuration: {e}")
        print("Please ensure that the config/mace_config.yml file exists and is valid.")
        sys.exit(1)


def train_mace(config_file_path):
    """
    Call MACE's training function by passing the configuration file to start finetuning.
    """
    logging.getLogger().handlers.clear()
    sys.argv = ["program", "--config", config_file_path]
    from mace.cli.run_train import main as mace_run_train_main
    mace_run_train_main()


def cleanup_checkpoints(model_dir="MACE_models", keep_final=True):
    """
    Remove intermediate checkpoint files to save disk space.

    Args:
        model_dir: Directory containing model checkpoints
        keep_final: Whether to keep the final model files
    """
    # Only remove intermediate checkpoints, keep the final model
    for file in glob.glob(f"{model_dir}/*.pt"):
        if keep_final and "stagetwo.pt" in file:
            continue
        os.remove(file)
    print("Intermediate checkpoint files have been deleted.")


def evaluate_model(val_data, model_path, device='cuda'):
    """
    Evaluate the finetuned MACE model on validation data.

    Args:
        val_data: List of ASE atoms objects with reference values
        model_path: Path to the finetuned model
        device: Device to run the model on ('cuda' or 'cpu')

    Returns:
        tuple: (energy_rmse, force_rmse, prediction_data)
    """
    # Load the finetuned model
    mace_calc = MACECalculator(model_paths=[model_path], device=device)

    # Lists to store predictions and reference values
    energies_pred = []
    energies_ref = []
    forces_pred_list = []
    forces_ref_list = []

    print("\nStarting model predictions and comparisons on the validation set...")
    valid_configs = 0

    for i, atoms in enumerate(val_data):
        # Skip configurations without reference data
        if 'energy' not in atoms.info or 'forces' not in atoms.arrays:
            print(f"Configuration {i+1}: Reference values not found, skipping.")
            continue

        # Set calculator and compute properties
        atoms.calc = mace_calc
        energy_ref = atoms.info['energy']
        forces_ref = atoms.arrays['forces']

        # Get predictions
        try:
            energy_pred = atoms.get_potential_energy()
            forces_pred = atoms.get_forces()

            energies_pred.append(energy_pred)
            energies_ref.append(energy_ref)
            forces_pred_list.append(forces_pred)
            forces_ref_list.append(forces_ref)
            valid_configs += 1
        except Exception as e:
            print(f"Error calculating properties for configuration {i+1}: {e}")

    print(f"\nTotal valid configurations: {valid_configs}/{len(val_data)}")

    # Exit if no valid data was found
    if not energies_pred:
        print("No valid prediction data found.")
        return None, None, None

    # Calculate errors
    energies_pred = np.array(energies_pred)
    energies_ref = np.array(energies_ref)
    energy_rmse = np.sqrt(np.mean((energies_pred - energies_ref)**2))

    forces_pred_all = np.concatenate(forces_pred_list, axis=0)
    forces_ref_all = np.concatenate(forces_ref_list, axis=0)
    force_rmse = np.sqrt(np.mean(np.sum((forces_pred_all - forces_ref_all)**2, axis=1)))

    # Calculate error statistics
    energy_errors = energies_pred - energies_ref
    force_errors = forces_pred_all - forces_ref_all
    force_error_magnitudes = np.linalg.norm(force_errors, axis=1)

    # Print error statistics
    print("\nError statistics:")
    print(f"Energy RMSE: {energy_rmse:.6f} eV")
    print(f"Average energy error: {np.mean(energy_errors):.6f} eV")
    print(f"Force RMSE: {force_rmse:.6f} eV/Å")
    print(f"Average force error magnitude: {np.mean(force_error_magnitudes):.6f} eV/Å")

    prediction_data = {
        'energies_pred': energies_pred,
        'energies_ref': energies_ref,
        'forces_pred_all': forces_pred_all,
        'forces_ref_all': forces_ref_all,
        'energy_rmse': energy_rmse,
        'force_rmse': force_rmse
    }

    return energy_rmse, force_rmse, prediction_data


def plot_validation_results(prediction_data, output_path="MACE_models/validation_results.png"):
    """
    Create and save validation plots comparing predicted and reference values.

    Args:
        prediction_data: Dictionary containing prediction and reference values
        output_path: Path to save the plot
    """
    energies_pred = prediction_data['energies_pred']
    energies_ref = prediction_data['energies_ref']
    forces_pred_all = prediction_data['forces_pred_all']
    forces_ref_all = prediction_data['forces_ref_all']
    energy_rmse = prediction_data['energy_rmse']
    force_rmse = prediction_data['force_rmse']

    # Create a 1x2 subplot layout
    fig, axs = plt.subplots(1, 2, figsize=(15, 7))

    # 1. Energy prediction scatter plot
    axs[0].scatter(energies_ref, energies_pred, color='blue', alpha=0.7)
    min_val = min(energies_ref.min(), energies_pred.min())
    max_val = max(energies_ref.max(), energies_pred.max())
    axs[0].plot([min_val, max_val], [min_val, max_val], "r--", label="Ideal fit")
    axs[0].set_xlabel("DFT Energy (eV)")
    axs[0].set_ylabel("Predicted Energy (eV)")
    axs[0].set_title(f"Reference Energy vs MACE Predicted Energy\nRMSE: {energy_rmse:.4f} eV")
    axs[0].legend()

    # 2. Force prediction scatter plot (random sampling)
    forces_pred_flat = forces_pred_all.flatten()
    forces_ref_flat = forces_ref_all.flatten()

    # Random sampling if there are too many data points
    max_points = 5000
    if len(forces_pred_flat) > max_points:
        idx = np.random.choice(len(forces_pred_flat), max_points, replace=False)
        forces_pred_sample = forces_pred_flat[idx]
        forces_ref_sample = forces_ref_flat[idx]
    else:
        forces_pred_sample = forces_pred_flat
        forces_ref_sample = forces_ref_flat

    axs[1].scatter(forces_ref_sample, forces_pred_sample, color='green', alpha=0.5, s=10)
    min_val = min(forces_ref_sample.min(), forces_pred_sample.min())
    max_val = max(forces_ref_sample.max(), forces_pred_sample.max())
    axs[1].plot([min_val, max_val], [min_val, max_val], "r--", label="Ideal fit")
    axs[1].set_xlabel("DFT Force (eV/Å)")
    axs[1].set_ylabel("Predicted Force (eV/Å)")
    axs[1].set_title(f"Reference Force vs MACE Predicted Force\nRMSE: {force_rmse:.4f} eV/Å")
    axs[1].legend()

    # Adjust layout and save the figure
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"Validation results plot saved to {output_path}")


def main():
    """
    Main function to orchestrate the MACE finetuning workflow.
    """
    print("=== 1. Preparing for MACE Finetuning ===")
    create_directories()

    # Set the configuration file path
    config_path = "config/mace_config.yml"

    print(f"Using configuration from {config_path}")

    # Load the configuration
    config = load_config(config_path)

    # Extract configuration parameters
    model_name = config.get("name", "finetuned_MACE")
    model_dir = config.get("model_dir", "MACE_models")
    seed = config.get("seed", 345)
    test_file = config.get("test_file", "data/test.xyz")

    print("\n=== 2. Starting MACE Finetuning Training ===")
    train_mace(config_path)

    # Cleanup checkpoint files
    cleanup_checkpoints(model_dir=model_dir)

    print("\n=== 3. Validating Finetuned Model ===")
    # Read the validation set with ASE
    try:
        # Read atoms with energy and forces data directly using ASE
        val_data = read(test_file, ":", format="extxyz")
        print(f"Successfully read {len(val_data)} atomic structures")
    except Exception as e:
        print(f"Failed to read file: {e}")
        return

    # Model evaluation
    model_path = f"{model_dir}/{model_name}_run-{seed}_stagetwo.model"
    energy_rmse, force_rmse, prediction_data = evaluate_model(val_data, model_path)

    if prediction_data:
        # Use model_dir from config for output path
        output_path = f"{model_dir}/validation_results.png"
        plot_validation_results(prediction_data, output_path)
        print("\nModel validation complete. Results have been saved as an image file.")


if __name__ == "__main__":
    main()
