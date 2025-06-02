import os
import sys
import glob
import warnings
import argparse
import logging
from pathlib import Path

# Import logging utility
from utils import setup_logging

# Suppress warnings
warnings.filterwarnings("ignore")


def create_directories(output_dir):
    """
    Create necessary directories for the MACE finetuning process.

    Args:
        output_dir (str): The base output directory where all subdirectories will be created.

    Returns:
        None
    """

    for directory in [output_dir, f"{output_dir}/MACE_models", f"{output_dir}/data"]:
        os.makedirs(directory, exist_ok=True)


def train_mace(args, logger):
    """
    Configure and run MACE training directly using command line arguments

    Args:
        args (argparse.Namespace): Parsed command line arguments.
        logger (logging.Logger): Logger instance for logging messages.
    Returns:
        None
    """

    logger.info("Starting MACE training with provided parameters")

    # Clear previous logging handlers to avoid conflicts
    logging.getLogger().handlers.clear()

    # Configure arguments for MACE training
    # Set system arguments to pass to MACE's training script
    sys_args = [
        "program",
        "--name", "finetuned_MACE",
        "--model", "MACE",
        "--model_dir", f"{args.output_dir}/MACE_models",
        "--log_dir", f"{args.output_dir}/MACE_models",
        "--checkpoints_dir", f"{args.output_dir}/MACE_models",
        "--results_dir", f"{args.output_dir}/MACE_models",
        "--train_file", args.train_file,
        "--valid_fraction", str(args.valid_fraction),
        "--test_file", args.test_file,
        "--energy_key", "energy",
        "--forces_key", "forces",
        "--foundation_model", args.foundation_model,
        "--lr", str(args.learning_rate),
        "--batch_size", str(args.batch_size),
        "--max_num_epochs", str(args.epochs),
        "--ema_decay", "0.99",
        "--energy_weight", "1.0",
        "--forces_weight", "1.0",
        "--scaling", "rms_forces_scaling",
        "--default_dtype", args.dtype,
        "--device", args.device,
        "--seed", str(args.seed)
    ]

    # Add E0s parameter
    sys_args.append("--E0s")
    sys_args.append("average")

    # Add boolean flags
    sys_args.append("--ema")
    sys_args.append("--amsgrad")
    sys_args.append("--restart_latest")
    sys_args.append("--multiheads_finetuning")
    sys_args.append("False")

    logger.info(f"MACE training arguments: {' '.join(sys_args)}")

    # Set sys.argv for MACE's argparse to process
    sys.argv = sys_args

    # Import and run MACE training
    from mace.cli.run_train import main as mace_run_train_main
    mace_run_train_main()
    logger.info("MACE training completed")


def cleanup_checkpoints(model_dir, keep_final=True, logger=None):
    """
    Remove intermediate checkpoint files to save disk space.

    Args:
        model_dir (str): Directory containing the model checkpoints.
        keep_final (bool): Whether to keep the final model checkpoints.
        logger (logging.Logger, optional): Logger instance for logging messages.

    Returns:
        None
    """

    count = 0
    for file in glob.glob(f"{model_dir}/*.pt"):
        if keep_final and ("ema" in file or "best" in file):
            continue
        os.remove(file)
        count += 1

    if logger:
        logger.info(f"Deleted {count} intermediate checkpoint files")


def parse_args():
    """
    Parse command line arguments

    Args:
        None

    Returns:
        argparse.Namespace: Parsed command line arguments.
    """

    parser = argparse.ArgumentParser(description='MACE Fine-tuning Script')
    parser.add_argument('--train-file', type=str, default="data/train.xyz",
                        help='Path to training data XYZ file')
    parser.add_argument('--test-file', type=str, default="data/test.xyz",
                        help='Path to test data XYZ file')
    parser.add_argument('--valid-fraction', type=float, default=0.1,
                        help='Fraction of training data to use for validation')
    parser.add_argument('--foundation-model', type=str, default="medium",
                        help='Path to foundation model or predefined size (small, medium, large, etc.)')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Training batch size')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Maximum training epochs')
    parser.add_argument('--learning-rate', type=float, default=0.001,
                        help='Initial learning rate')
    parser.add_argument('--multiheads-finetuning', action='store_true',
                        help='Whether to use multiheads finetuning')
    parser.add_argument('--output-dir', type=str, default='./results',
                        help='Output directory')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cpu', 'cuda'],
                        help='Computation device')
    parser.add_argument('--dtype', type=str, default='float64',
                        choices=['float32', 'float64'],
                        help='Data type for calculations')
    parser.add_argument('--seed', type=int, default=123,
                        help='Random seed for reproducibility')
    parser.add_argument('--e0s', type=str, default="average",
                        help='Element energies setting ("average" or a path to custom energies)')

    return parser.parse_args()


def main():
    """
    Main function to perform MACE finetuning.
    """

    # Parse arguments
    args = parse_args()

    # Prepare output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Setup logging
    logger = setup_logging(output_dir, 'mace_finetune')

    # Log the configuration
    logger.info(f"Finetuning configuration: {args}")

    # Create directories
    create_directories(output_dir)

    # Define paths
    model_dir = f"{output_dir}/MACE_models"

    # Start training
    logger.info("=== Starting MACE Finetuning Training ===")
    train_mace(args, logger)
    cleanup_checkpoints(model_dir, keep_final=True, logger=logger)

    # Log best model path for subsequent evaluation
    logger.info(f"Training complete. Compiled model saved to: {model_dir}/finetuned_MACE_compiled.model")


if __name__ == "__main__":
    main()
