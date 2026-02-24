import os
import sys
import glob
import logging
import random
import argparse
import subprocess
import numpy as np
from ase.io import read, write


def setup_logging():
    """Configure the logging system with INFO level and timestamp format.

    Returns:
        logging.Logger: Configured logger instance for MACE dataset generation.
    """
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger("MACE_Dataset_Generator")


def extract_trajectory(vasp_dir, logger):
    """Extract trajectory frames from VASP output files.

    Attempts to read trajectory data first from vasprun.xml, then falls back
    to OUTCAR if vasprun.xml is not available or fails to read.

    Args:
        vasp_dir (str): Path to the directory containing VASP output files.
        logger (logging.Logger): Logger instance for status messages.

    Returns:
        list: List of ASE Atoms objects representing trajectory frames,
              or empty list if extraction fails.
    """
    # First try vasprun.xml
    vasprun_path = os.path.join(vasp_dir, 'vasprun.xml')
    if os.path.exists(vasprun_path):
        logger.info(f"Reading {vasprun_path}")
        all_frames = read(vasprun_path, index=':')
        logger.info(f"Read {len(all_frames)} frames from vasprun.xml")
        return all_frames

    # If vasprun.xml doesn't exist or failed to read, try OUTCAR
    outcar_path = os.path.join(vasp_dir, 'OUTCAR')
    if os.path.exists(outcar_path):
        logger.info(f"Reading {outcar_path}")
        all_frames = read(outcar_path, index=':')
        logger.info(f"Read {len(all_frames)} frames from OUTCAR")
        return all_frames

    # If both failed, return empty list
    logger.error(f"No valid trajectory data found in {vasp_dir}")
    return []


def sample_frames(frames, interval, logger, source_name):
    """Sample frames at specified intervals.

    Args:
        frames (list): List of ASE Atoms objects to sample from.
        interval (int): Sampling interval (every N frames).
        logger (logging.Logger): Logger instance for status messages.
        source_name (str): Name of the source directory for logging purposes.

    Returns:
        list: Sampled frames at the specified interval.
    """
    if not frames:
        logger.warning(f"No frames to sample from {source_name}")
        return []

    sampled_frames = frames[::interval]
    logger.info(
        f"Extracted {len(sampled_frames)}/{len(frames)} frames "
        f"(sampling interval: {interval}) from {source_name}"
    )
    return sampled_frames


def find_candidate_directories(base_dir, pattern, logger):
    """Find directories matching a specified pattern.

    Args:
        base_dir (str): Base directory to search for simulation folders.
        pattern (str): Glob pattern to match directory names.
        logger (logging.Logger): Logger instance for status messages.

    Returns:
        list: Sorted list of directory paths matching the pattern,
              or empty list if no directories found.
    """
    if not os.path.exists(base_dir):
        logger.error(f"Base directory {base_dir} does not exist")
        return []

    candidate_dirs = glob.glob(os.path.join(base_dir, pattern))

    if not candidate_dirs:
        logger.error(f"No directories matching '{pattern}' found in {base_dir}")
        return []

    logger.info(
        f"Found {len(candidate_dirs)} candidate directories: "
        f"{[os.path.basename(d) for d in candidate_dirs]}"
    )
    return sorted(candidate_dirs)


def save_trajectory(frames, output_path, format_type, logger):
    """Save trajectory frames to file.

    Args:
        frames (list): List of ASE Atoms objects to save.
        output_path (str): Path where the trajectory file will be saved.
        format_type (str): File format (e.g., 'extxyz').
        logger (logging.Logger): Logger instance for status messages.

    Returns:
        bool: True if successful, False otherwise.
    """
    if not frames:
        logger.error("No frames to save")
        return False

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    write(output_path, frames, format=format_type)
    logger.info(f"Successfully saved {len(frames)} frames to {output_path}")
    return True


def time_based_split(frames, ratios, base_dir, logger, seed=42):
    """Split frames using time-based splitting strategy for MACE training.

    This method splits the trajectory chronologically:
    - First portion: training + validation (combined)
    - Last portion: test set

    Then within the first portion, randomly split train/validation.

    Args:
        frames (list): List of ASE Atoms objects to split.
        ratios (dict): Dictionary containing 'train', 'valid', and 'test' ratios.
        base_dir (str): Directory where split datasets will be saved.
        logger (logging.Logger): Logger instance for status messages.
        seed (int, optional): Random seed for reproducibility. Defaults to 42.

    Returns:
        bool: True if successful, False otherwise.
    """
    if not frames:
        logger.error("No frames to split")
        return False

    random.seed(seed)
    np.random.seed(seed)

    logger.info("Using time-based splitting for MACE dataset")

    total_frames = len(frames)
    logger.info(f"Total frames for splitting: {total_frames}")

    # Calculate split point for test set (last portion)
    test_ratio = ratios['test']
    test_start = int(total_frames * (1 - test_ratio))

    # Split chronologically: first portion vs last portion
    train_valid_frames = frames[:test_start]
    test_frames = frames[test_start:]

    logger.info(f"Time-based split:")
    logger.info(
        f"  Train+Valid: frames 0-{test_start-1} ({len(train_valid_frames)} frames)"
    )
    logger.info(
        f"  Test: frames {test_start}-{total_frames-1} ({len(test_frames)} frames)"
    )

    # Within train+valid portion, randomly split train/valid
    train_valid_indices = list(range(len(train_valid_frames)))
    random.shuffle(train_valid_indices)

    # Calculate train/valid split within the first portion
    total_train_valid_ratio = ratios['train'] + ratios['valid']
    train_ratio_within = ratios['train'] / total_train_valid_ratio

    train_size = int(len(train_valid_frames) * train_ratio_within)

    train_indices = train_valid_indices[:train_size]
    valid_indices = train_valid_indices[train_size:]

    train_frames = [train_valid_frames[i] for i in train_indices]
    valid_frames = [train_valid_frames[i] for i in valid_indices]

    # Analyze energy distributions for each split
    def analyze_split_energies(split_frames):
        """Analyze energy distribution for a dataset split.

        Args:
            split_frames (list): List of atoms objects in the split.

        Returns:
            list: List of energy per atom values.
        """
        split_energies = []
        for atoms in split_frames:
            if 'energy' in atoms.info:
                energy = atoms.info['energy']
                split_energies.append(energy / len(atoms))
        return split_energies

    train_energies = analyze_split_energies(train_frames)
    valid_energies = analyze_split_energies(valid_frames)
    test_energies = analyze_split_energies(test_frames)

    total_split_frames = len(train_frames) + len(valid_frames) + len(test_frames)

    logger.info("Dataset split results:")
    logger.info(
        f"Training set: {len(train_frames)} frames "
        f"({len(train_frames)/total_split_frames:.1%})"
    )
    if train_energies:
        logger.info(
            f"  Energy/atom: {np.mean(train_energies):.6f} ± "
            f"{np.std(train_energies):.6f} eV/atom"
        )

    logger.info(
        f"Validation set: {len(valid_frames)} frames "
        f"({len(valid_frames)/total_split_frames:.1%})"
    )
    if valid_energies:
        logger.info(
            f"  Energy/atom: {np.mean(valid_energies):.6f} ± "
            f"{np.std(valid_energies):.6f} eV/atom"
        )

    logger.info(
        f"Test set: {len(test_frames)} frames "
        f"({len(test_frames)/total_split_frames:.1%})"
    )
    if test_energies:
        logger.info(
            f"  Energy/atom: {np.mean(test_energies):.6f} ± "
            f"{np.std(test_energies):.6f} eV/atom"
        )

    # Ensure output directory exists
    os.makedirs(base_dir, exist_ok=True)

    # Save datasets in original format (will be converted by sed later)
    train_path = os.path.join(base_dir, 'train.xyz')
    test_path = os.path.join(base_dir, 'test.xyz')

    write(train_path, train_frames, format='extxyz')
    write(test_path, test_frames, format='extxyz')

    logger.info(f"Saved training set: {train_path}")
    logger.info(f"Saved test set: {test_path}")

    if valid_frames:
        valid_path = os.path.join(base_dir, 'valid.xyz')
        write(valid_path, valid_frames, format='extxyz')
        logger.info(f"Saved validation set: {valid_path}")

    return True


def print_trajectory_info(frames, sample_interval, logger):
    """Print summary information about the trajectory dataset.

    Args:
        frames (list): List of ASE Atoms objects in the dataset.
        sample_interval (int): Sampling interval that was used.
        logger (logging.Logger): Logger instance for output messages.
    """
    if not frames:
        return

    total_atoms = len(frames[0])
    logger.info("Dataset Summary:")
    logger.info(f"  - Total frames: {len(frames)}")
    logger.info(f"  - Atoms per frame: {total_atoms}")
    logger.info(f"  - Sampling interval: every {sample_interval} steps")


def convert_to_mace_format(file_paths, logger):
    """Convert dataset files to MACE-compatible format using sed commands.

    Args:
        file_paths (list): List of file paths to convert.
        logger (logging.Logger): Logger instance for status messages.

    Returns:
        bool: True if all conversions successful, False otherwise.
    """
    logger.info("Converting to MACE format using sed commands...")

    conversion_rules = [
        ('s/energy=/REF_energy=/g', 'energy'),
        ('s/forces:R:3/REF_forces:R:3/g', 'forces'),
        ('s/stress=/REF_stress=/g', 'stress'),
        ('s/free_energy=/free_REF_energy=/g', 'free_energy')
    ]

    for file_path in file_paths:
        if not os.path.exists(file_path):
            logger.warning(f"File {file_path} does not exist, skipping")
            continue

        for rule, description in conversion_rules:
            subprocess.run(['sed', '-i', rule, file_path], check=True)

        logger.info(f"Converted {os.path.basename(file_path)} to MACE format")

    return True


def process_trajectories(config):
    """Process VASP AIMD trajectories and generate MACE-compatible datasets.

    This function orchestrates the entire trajectory processing workflow:
    1. Finds candidate directories matching the specified pattern
    2. Extracts trajectory data from each directory
    3. Samples frames at specified intervals
    4. Combines all sampled frames
    5. Creates time-based train/validation/test splits
    6. Converts to MACE-compatible format

    Args:
        config (dict): Configuration dictionary containing processing parameters.

    Returns:
        bool: True if dataset generation successful, False otherwise.
    """
    logger = setup_logging()
    logger.info("Starting MACE dataset generation")

    # Find candidate directories
    candidate_dirs = find_candidate_directories(
        config['base_directory'],
        config['directory_pattern'],
        logger
    )

    if not candidate_dirs:
        return False

    all_frames = []

    # Process each candidate directory
    for candidate_dir in candidate_dirs:
        dir_name = os.path.basename(candidate_dir)
        logger.info(f"Processing directory: {dir_name}")

        frames = extract_trajectory(candidate_dir, logger)
        if not frames:
            logger.warning(f"No frames extracted from {dir_name}, skipping")
            continue

        sampled_frames = sample_frames(
            frames, config['sample_interval'], logger, dir_name
        )
        all_frames.extend(sampled_frames)

    if all_frames:
        # Save complete trajectory in original format
        output_path = os.path.join(config['output_directory'], config['output_file'])
        save_success = save_trajectory(all_frames, output_path, 'extxyz', logger)

        if save_success:
            print_trajectory_info(all_frames, config['sample_interval'], logger)

            # Create dataset splits using time-based splitting
            split_success = time_based_split(
                all_frames,
                {
                    'train': config['train_ratio'],
                    'valid': config['valid_ratio'],
                    'test': config['test_ratio']
                },
                config['output_directory'],
                logger,
                seed=config.get('random_seed', 42)
            )

            return split_success
    else:
        logger.error("No frames extracted from any directory")
        return False


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build MACE dataset from VASP outputs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, help="Base directory containing VASP outputs")
    parser.add_argument("--pattern", default="task_*", help="Directory glob pattern")
    parser.add_argument("--output_dir", default="data", help="Output directory for datasets")
    parser.add_argument("--sample_interval", type=int, default=1, help="Sampling interval")
    parser.add_argument("--train_ratio", type=float, default=0.9, help="Train ratio")
    parser.add_argument("--valid_ratio", type=float, default=0.0, help="Validation ratio")
    parser.add_argument("--test_ratio", type=float, default=0.1, help="Test ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main():
    args = parse_args()
    config = {
        'base_directory': args.input,
        'directory_pattern': args.pattern,
        'output_directory': args.output_dir,
        'output_file': 'trajectory.xyz',
        'sample_interval': args.sample_interval,
        'train_ratio': args.train_ratio,
        'valid_ratio': args.valid_ratio,
        'test_ratio': args.test_ratio,
        'random_seed': args.seed
    }

    logger = setup_logging()
    logger.info("MACE Dataset Generation")
    logger.info(f"Configuration: {config}")

    success = process_trajectories(config)

    if success:
        logger.info("Dataset generation completed, converting to MACE format...")

        # Convert to MACE format using sed commands
        train_path = os.path.join(config['output_directory'], 'train.xyz')
        test_path = os.path.join(config['output_directory'], 'test.xyz')
        valid_path = os.path.join(config['output_directory'], 'valid.xyz')

        file_paths = [train_path, test_path]
        if os.path.exists(valid_path):
            file_paths.append(valid_path)

        convert_success = convert_to_mace_format(file_paths, logger)

        if convert_success:
            logger.info("Successfully converted to MACE format")
            logger.info(
                "Use MACE training flags: "
                "--energy_key REF_energy --forces_key REF_forces --stress_key REF_stress"
            )
        else:
            logger.error("MACE format conversion failed")
            sys.exit(1)

    else:
        logger.error("Dataset generation failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
