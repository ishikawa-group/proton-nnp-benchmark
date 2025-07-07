import glob
import logging
import os
import random
import sys
from typing import Dict, List

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write


def setup_logging() -> logging.Logger:
    """Setup basic logging configuration.
    
    Returns:
        Configured logger instance with INFO level and timestamp format.
    """
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger("MatterSim_Dataset")


def make_compatible(atoms: Atoms, finetune_task_label: int = 0) -> Atoms:
    """Convert ASE Atoms object to MatterSim-compatible format.
    
    Extracts energy, forces, and stress from VASP trajectory frames and
    attaches a SinglePointCalculator for MatterSim compatibility.
    
    Args:
        atoms: Input atoms object from VASP trajectory.
        finetune_task_label: Task label for fine-tuning classification.
            Defaults to 0.
    
    Returns:
        MatterSim-compatible atoms object with attached calculator containing
        energy, forces, stress, and finetune_task_label.
    """
    # Extract energy from multiple possible sources
    energy = 0.0
    if hasattr(atoms, 'get_potential_energy'):
        try:
            energy = atoms.get_potential_energy()
        except Exception:
            energy = atoms.info.get('energy', 0.0)
    else:
        energy = atoms.info.get('energy', 0.0)
    
    # Extract forces from multiple possible sources
    forces = np.zeros((len(atoms), 3))
    if hasattr(atoms, 'get_forces'):
        try:
            forces = atoms.get_forces()
        except Exception:
            forces = atoms.arrays.get('forces', np.zeros((len(atoms), 3)))
    else:
        forces = atoms.arrays.get('forces', np.zeros((len(atoms), 3)))
    
    # Extract stress (optional, defaults to zero)
    stress = np.zeros((3, 3))
    if hasattr(atoms, 'get_stress'):
        try:
            stress = atoms.get_stress(voigt=False)
        except Exception:
            pass
    
    # Create new atoms object with SinglePointCalculator
    new_atoms = atoms.copy()
    calc = SinglePointCalculator(
        new_atoms,
        energy=float(energy),
        forces=forces.copy(),
        stress=stress.copy()
    )
    new_atoms.calc = calc
    
    # Add finetune_task_label for AtomCalDataset compatibility
    new_atoms.info['finetune_task_label'] = finetune_task_label
    
    return new_atoms


def read_trajectory(vasp_dir: str, logger: logging.Logger) -> List[Atoms]:
    """Read VASP trajectory and convert to MatterSim format.
    
    Attempts to read trajectory data from vasprun.xml first, then falls back
    to OUTCAR if vasprun.xml is unavailable. All frames are converted to
    MatterSim-compatible format.
    
    Args:
        vasp_dir: Path to directory containing VASP output files.
        logger: Logger instance for status messages.
    
    Returns:
        List of MatterSim-compatible ASE Atoms objects with calculators.
        Returns empty list if no valid data found.
    """
    # Try reading from vasprun.xml first, then OUTCAR
    filenames = ['vasprun.xml', 'OUTCAR']
    
    for filename in filenames:
        filepath = os.path.join(vasp_dir, filename)
        if not os.path.exists(filepath):
            continue
            
        logger.info(f"Reading {filepath}")
        try:
            frames = read(filepath, index=':')
            if isinstance(frames, Atoms):
                frames = [frames]
            
            # Convert all frames to MatterSim format
            compatible_frames = []
            for atoms in frames:
                compatible_frames.append(make_compatible(atoms))
            
            logger.info(f"Processed {len(compatible_frames)} frames")
            return compatible_frames
            
        except Exception as e:
            logger.error(f"Failed to read {filepath}: {e}")
            continue
    
    logger.error(f"No valid trajectory data found in {vasp_dir}")
    return []


def write_dataset(frames: List[Atoms], output_path: str, 
                 logger: logging.Logger) -> bool:
    """Save frames in MatterSim-compatible extxyz format.
    
    Prepares frames for saving by ensuring energy, forces, and metadata are
    properly stored in atoms objects for extxyz format compatibility with
    the official AtomCalDataset.
    
    Args:
        frames: List of MatterSim-compatible atoms objects with calculators.
        output_path: Output file path where dataset will be saved.
        logger: Logger instance for status messages.
    
    Returns:
        True if successful, False otherwise.
    """
    if not frames:
        logger.error("No frames to save")
        return False
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Prepare frames for saving with proper data locations
    save_frames = []
    for atoms in frames:
        save_atoms = atoms.copy()
        
        try:
            # Store data in locations expected by AtomCalDataset
            save_atoms.info['energy'] = atoms.get_potential_energy()
            save_atoms.arrays['forces'] = atoms.get_forces()
            save_atoms.info['stress'] = atoms.calc.results.get(
                'stress', np.zeros((3, 3))
            )
            
            # Preserve finetune_task_label for classification tasks
            save_atoms.info['finetune_task_label'] = atoms.info.get(
                'finetune_task_label', 0
            )
            
            save_frames.append(save_atoms)
            
        except Exception as e:
            logger.warning(f"Failed to process frame for saving: {e}")
            continue
    
    if not save_frames:
        logger.error("No valid frames to save")
        return False
    
    try:
        write(output_path, save_frames, format='extxyz')
        logger.info(f"Saved {len(save_frames)} frames to {output_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to write dataset to {output_path}: {e}")
        return False


def create_splits(frames: List[Atoms], ratios: Dict[str, float], 
                 output_dir: str, logger: logging.Logger, 
                 seed: int = 42) -> bool:
    """Create time-based train/validation/test splits.
    
    Creates dataset splits where:
    - Test set comes from the end of the trajectory (future time points)
    - Train/validation sets come from early trajectory (random split)
    
    This temporal splitting ensures realistic evaluation where test data
    represents future states unseen during training.
    
    Args:
        frames: List of atoms objects to split.
        ratios: Dictionary containing 'train', 'valid', 'test' ratios that
            must sum to 1.0.
        output_dir: Directory where split datasets will be saved.
        logger: Logger instance for status messages.
        seed: Random seed for reproducible splits. Defaults to 42.
    
    Returns:
        True if all splits saved successfully, False otherwise.
    """
    if not frames:
        logger.error("No frames to split")
        return False
    
    random.seed(seed)
    total = len(frames)
    
    # Test set from end of trajectory (maintains temporal order)
    test_start = int(total * (1 - ratios['test']))
    test_frames = frames[test_start:]
    
    # Train/validation from beginning (random split within early frames)
    early_frames = frames[:test_start]
    indices = list(range(len(early_frames)))
    random.shuffle(indices)
    
    # Calculate train size within the train+valid portion
    combined_ratio = ratios['train'] + ratios['valid']
    train_fraction = ratios['train'] / combined_ratio
    train_size = int(len(early_frames) * train_fraction)
    
    train_frames = [early_frames[i] for i in indices[:train_size]]
    valid_frames = [early_frames[i] for i in indices[train_size:]]
    
    logger.info(
        f"Dataset split: Train={len(train_frames)}, "
        f"Valid={len(valid_frames)}, Test={len(test_frames)}"
    )
    
    # Create output directory and save all splits
    os.makedirs(output_dir, exist_ok=True)
    
    success = True
    success &= write_dataset(
        train_frames, os.path.join(output_dir, 'train.xyz'), logger
    )
    success &= write_dataset(
        test_frames, os.path.join(output_dir, 'test.xyz'), logger
    )
    
    if valid_frames:
        success &= write_dataset(
            valid_frames, os.path.join(output_dir, 'valid.xyz'), logger
        )
    
    return success


def process_trajectories(config: Dict) -> bool:
    """Generate MatterSim training dataset from VASP AIMD trajectories.
    
    Main processing pipeline that:
    1. Discovers simulation directories matching the pattern
    2. Reads and processes trajectory data from each directory
    3. Converts frames to MatterSim-compatible format
    4. Applies temporal subsampling at specified intervals
    5. Creates time-based dataset splits
    
    Args:
        config: Configuration dictionary containing:
            - base_dir (str): Root directory containing simulation folders
            - dir_pattern (str): Glob pattern to match simulation directories
            - output_dir (str): Directory where datasets will be saved
            - sample_interval (int): Frame sampling interval (every N frames)
            - train_ratio (float): Fraction for training set
            - valid_ratio (float): Fraction for validation set
            - test_ratio (float): Fraction for test set
            - seed (int, optional): Random seed for reproducibility
    
    Returns:
        True if dataset generation successful, False otherwise.
    """
    logger = setup_logging()
    logger.info("Starting MatterSim dataset generation")
    
    # Find simulation directories matching pattern
    pattern = os.path.join(config['base_dir'], config['dir_pattern'])
    sim_dirs = [d for d in glob.glob(pattern) if os.path.isdir(d)]
    
    if not sim_dirs:
        logger.error(f"No directories found matching pattern: {pattern}")
        return False
    
    logger.info(f"Found {len(sim_dirs)} simulation directories")
    
    # Process all trajectories and collect frames
    all_frames = []
    for sim_dir in sim_dirs:
        dir_name = os.path.basename(sim_dir)
        frames = read_trajectory(sim_dir, logger)
        
        if frames:
            # Apply temporal subsampling
            sampled = frames[::config['sample_interval']]
            all_frames.extend(sampled)
            logger.info(
                f"Added {len(sampled)}/{len(frames)} frames from {dir_name} "
                f"(interval: {config['sample_interval']})"
            )
        else:
            logger.warning(f"No frames extracted from {dir_name}")
    
    if not all_frames:
        logger.error("No frames processed from any directory")
        return False
    
    logger.info(f"Total processed frames: {len(all_frames)}")
    
    # Create temporal dataset splits
    return create_splits(
        all_frames,
        {
            'train': config['train_ratio'],
            'valid': config['valid_ratio'],
            'test': config['test_ratio']
        },
        config['output_dir'],
        logger,
        config.get('seed', 42)
    )


def main():
    """Main entry point for MatterSim dataset generation script.
    
    Sets up default configuration and initiates the dataset generation
    process for MatterSim machine learning potential training.
    
    The generated datasets are fully compatible with the official
    MatterSim AtomCalDataset class.
    """
    config = {
        'base_dir': '/gs/fs/tga-ishikawalab/yang/aimd_cal',
        'dir_pattern': '*aimd*',
        'output_dir': 'mattersim_data',
        'sample_interval': 100,
        'train_ratio': 0.8,
        'valid_ratio': 0.1,
        'test_ratio': 0.1,
        'seed': 42
    }
    
    logger = setup_logging()
    logger.info("MatterSim Dataset Generation")
    logger.info(f"Configuration: {config}")
    
    success = process_trajectories(config)
    
    if success:
        logger.info("Dataset generation completed successfully")
        logger.info("Files generated:")
        logger.info(f"  - {os.path.join(config['output_dir'], 'train.xyz')}")
        logger.info(f"  - {os.path.join(config['output_dir'], 'valid.xyz')}")
        logger.info(f"  - {os.path.join(config['output_dir'], 'test.xyz')}")
        logger.info("Dataset ready for MatterSim training!")
    else:
        logger.error("Dataset generation failed")
        sys.exit(1)


if __name__ == "__main__":
    main()