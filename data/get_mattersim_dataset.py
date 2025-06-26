#!/usr/bin/env python3
"""VASP AIMD trajectory sampling and processing script.

This module provides functionality to extract, sample, and process VASP AIMD
trajectories from multiple calculation directories. It can read trajectory data
from vasprun.xml or OUTCAR files, sample frames at specified intervals, and
split the data into training, validation, and test sets.
"""

import os
import sys
import glob
import logging
from ase.io import read, write


def setup_logging():
    """Configure the logging system.
    
    Returns:
        logging.Logger: Configured logger instance for VASP_AIMD_Sampler.
    """
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    return logging.getLogger("VASP_AIMD_Sampler")


def extract_trajectory(vasp_dir, logger):
    """Extract trajectory frames from VASP output files.
    
    Attempts to read trajectory data first from vasprun.xml, then from OUTCAR
    if vasprun.xml is not available or fails to read.

    Args:
        vasp_dir (str): Path to the VASP calculation directory.
        logger (logging.Logger): Logger instance for output messages.

    Returns:
        list: List of ASE Atoms objects representing trajectory frames,
              or empty list if extraction fails.
    """
    # First try vasprun.xml
    vasprun_path = os.path.join(vasp_dir, 'vasprun.xml')
    if os.path.exists(vasprun_path):
        try:
            logger.info(f"Reading {vasprun_path}")
            all_frames = read(vasprun_path, index=':')
            logger.info(f"Read {len(all_frames)} frames from vasprun.xml")
            return all_frames
        except Exception as e:
            logger.error(f"Failed to read vasprun.xml: {e}")

    # If vasprun.xml doesn't exist or failed to read, try OUTCAR
    outcar_path = os.path.join(vasp_dir, 'OUTCAR')
    if os.path.exists(outcar_path):
        try:
            logger.info(f"Reading {outcar_path}")
            all_frames = read(outcar_path, index=':')
            logger.info(f"Read {len(all_frames)} frames from OUTCAR")
            return all_frames
        except Exception as e:
            logger.error(f"Failed to read OUTCAR: {e}")

    # If both failed, return empty list
    logger.error(f"No valid trajectory data found in {vasp_dir}")
    return []


def sample_frames(frames, interval, logger, source_name):
    """Sample frames at specified intervals.

    Args:
        frames (list): List of ASE Atoms objects.
        interval (int): Sampling interval (every N frames).
        logger (logging.Logger): Logger instance.
        source_name (str): Name of the source for logging.

    Returns:
        list: Sampled frames.
    """
    if not frames:
        logger.warning(f"No frames to sample from {source_name}")
        return []

    sampled_frames = frames[::interval]
    logger.info(f"Extracted {len(sampled_frames)}/{len(frames)} frames (sampling interval: {interval}) "
                f"from {source_name}")
    return sampled_frames


def find_candidate_directories(base_dir, pattern, logger):
    """Find directories matching a pattern.

    Args:
        base_dir (str): Base directory to search in.
        pattern (str): Glob pattern to match.
        logger (logging.Logger): Logger instance.

    Returns:
        list: List of matching directory paths, sorted alphabetically.
    """
    # Ensure base directory exists
    os.makedirs(base_dir, exist_ok=True)

    # Find matching directories
    candidate_dirs = glob.glob(os.path.join(base_dir, pattern))

    if not candidate_dirs:
        logger.error(f"No directories matching '{pattern}' found in {base_dir}")
        return []

    logger.info(f"Found {len(candidate_dirs)} candidate directories: "
                f"{[os.path.basename(d) for d in candidate_dirs]}")
    return sorted(candidate_dirs)


def save_trajectory(frames, output_path, format_type, logger):
    """Save trajectory frames to file.

    Args:
        frames (list): List of ASE Atoms objects.
        output_path (str): Path to save the file.
        format_type (str): File format (e.g., 'extxyz').
        logger (logging.Logger): Logger instance.

    Returns:
        bool: True if successful, False otherwise.
    """
    if not frames:
        logger.error("No frames to save")
        return False

    try:
        write(output_path, frames, format=format_type)
        logger.info(f"Successfully saved {len(frames)} frames to {output_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to save trajectory to {output_path}: {e}")
        return False


def split_dataset(frames, ratios, base_dir, logger):
    """Split frames into training, validation, and test sets.

    Args:
        frames (list): List of ASE Atoms objects.
        ratios (dict): Dictionary with 'train', 'valid', and 'test' ratios
                      (should sum to 1.0).
        base_dir (str): Directory to save files.
        logger (logging.Logger): Logger instance.

    Returns:
        bool: True if successful, False otherwise.
    """
    if not frames:
        logger.error("No frames to split")
        return False

    total_frames = len(frames)
    train_size = int(total_frames * ratios['train'])
    valid_size = int(total_frames * ratios['valid'])

    # Split the dataset
    train_frames = frames[:train_size]
    valid_frames = frames[train_size:train_size + valid_size]
    test_frames = frames[train_size + valid_size:]

    # Prepare output paths
    train_path = os.path.join(base_dir, 'train.xyz')
    valid_path = os.path.join(base_dir, 'valid.xyz')
    test_path = os.path.join(base_dir, 'test.xyz')

    # Save the datasets
    try:
        write(train_path, train_frames, format='extxyz')
        write(valid_path, valid_frames, format='extxyz')
        write(test_path, test_frames, format='extxyz')

        # Log dataset information
        logger.info(f"Training set ({len(train_frames)} frames, {len(train_frames)/total_frames:.1%}): {train_path}")
        logger.info(f"Validation set ({len(valid_frames)} frames, {len(valid_frames)/total_frames:.1%}): {valid_path}")
        logger.info(f"Test set ({len(test_frames)} frames, {len(test_frames)/total_frames:.1%}): {test_path}")

        return True
    except Exception as e:
        logger.error(f"Failed to save dataset splits: {e}")
        return False


def print_trajectory_info(frames, sample_interval, logger):
    """Print information about the trajectory.

    Args:
        frames (list): List of ASE Atoms objects.
        sample_interval (int): Sampling interval used.
        logger (logging.Logger): Logger instance.
    """
    if not frames:
        return

    total_atoms = len(frames[0])
    logger.info("Trajectory information:")
    logger.info(f"  - Total number of frames: {len(frames)}")
    logger.info(f"  - Number of atoms per frame: {total_atoms}")
    logger.info(f"  - Sampling interval: every {sample_interval} steps")


def process_trajectories(config):
    """Process VASP AIMD trajectories according to configuration.

    This function orchestrates the entire trajectory processing workflow:
    1. Finds candidate directories matching the specified pattern
    2. Extracts trajectory data from each directory
    3. Samples frames at specified intervals
    4. Combines all sampled frames
    5. Saves the complete trajectory and creates train/validation/test splits

    Args:
        config (dict): Configuration dictionary containing:
            - base_directory (str): Base directory containing VASP calculations
            - directory_pattern (str): Glob pattern to match directories
            - output_file (str): Name of output trajectory file
            - sample_interval (int): Frame sampling interval
            - train_ratio (float): Training set ratio
            - valid_ratio (float): Validation set ratio
            - test_ratio (float): Test set ratio

    Returns:
        bool: True if successful, False otherwise.
    """
    logger = setup_logging()

    # Find candidate directories
    candidate_dirs = find_candidate_directories(
        config['base_directory'],
        config['directory_pattern'],
        logger
    )

    if not candidate_dirs:
        return False

    # Store all extracted frames
    all_frames = []

    # Process each candidate directory
    for candidate_dir in candidate_dirs:
        dir_name = os.path.basename(candidate_dir)
        logger.info(f"Processing directory: {dir_name}")

        # Extract trajectory
        frames = extract_trajectory(candidate_dir, logger)

        if not frames:
            logger.warning(f"No valid frames extracted from {dir_name}, skipping")
            continue

        # Sample at specified interval
        sampled_frames = sample_frames(
            frames,
            config['sample_interval'],
            logger,
            dir_name
        )

        # Add to total frames list
        all_frames.extend(sampled_frames)

    # If frames were successfully extracted, save to file
    if all_frames:
        output_path = os.path.join(config['base_directory'], config['output_file'])
        save_success = save_trajectory(all_frames, output_path, 'extxyz', logger)

        if save_success:
            # Print trajectory information
            print_trajectory_info(all_frames, config['sample_interval'], logger)

            # Create dataset splits
            split_success = split_dataset(
                all_frames,
                {
                    'train': config['train_ratio'],
                    'valid': config['valid_ratio'],
                    'test': config['test_ratio']
                },
                config['base_directory'],
                logger
            )

            return split_success
    else:
        logger.error("No valid frames extracted; no output file generated")
        return False


def main():
    """Main entry point of the program.
    
    Sets up configuration parameters and processes VASP AIMD trajectories
    for BaZrO3_Y10 calculations with train/validation/test splits.
    """
    # Configuration
    config = {
        'base_directory': './aimd_jobs',
        'directory_pattern': 'BaZrO3_Y10_candidate*',
        'output_file': 'BaZrO3_Y10_trajectory.xyz',
        'sample_interval': 50,
        'train_ratio': 0.8,
        'valid_ratio': 0.1,
        'test_ratio': 0.1
    }

    success = process_trajectories(config)

    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()