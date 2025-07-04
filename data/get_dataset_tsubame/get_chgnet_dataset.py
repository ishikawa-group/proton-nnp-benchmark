import json
import numpy as np
import os
import sys
import glob
import re
import logging
import warnings
from typing import Dict, List, Tuple, Optional, Union, Any
from collections import Counter
from pymatgen.io.vasp import Poscar, Vasprun
from pymatgen.io.vasp.outputs import Oszicar, Outcar
from pymatgen.io.vasp.inputs import Incar
from monty.io import zopen
from monty.os.path import zpath
from pymatgen.core import Structure


def setup_logging(logger_name: str = "AIMD_Parser") -> logging.Logger:
    """Configure the logging system.

    Args:
        logger_name: Name for the logger instance.

    Returns:
        Configured logger instance.
    """
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(logger_name)


# Initialize module-level logger
logger = setup_logging()


def parse_oszicar_energy(oszicar_path: str) -> List[float]:
    """Extract energy information from OSZICAR file.

    Args:
        oszicar_path: Path to OSZICAR file.

    Returns:
        List of energies at each ionic step.
    """
    energies = []
    try:
        with open(oszicar_path, 'r', errors='replace') as f:
            for line in f:
                if 'E0=' in line:
                    parts = line.split()
                    e_idx = parts.index('E0=')
                    if len(parts) > e_idx + 1:
                        try:
                            energy = float(parts[e_idx + 1])
                            energies.append(energy)
                        except ValueError:
                            pass

        logger.info(f"Extracted {len(energies)} energy values from OSZICAR")
        return energies
    except Exception as e:
        logger.error(f"Failed to parse OSZICAR energies: {e}")
        return []


def parse_xdatcar(xdatcar_path: str, poscar_path: str) -> Tuple[List[List[List[float]]], List, List]:
    """Extract atomic position information from XDATCAR file.

    Args:
        xdatcar_path: Path to XDATCAR file.
        poscar_path: Path to POSCAR or CONTCAR file for structure information.

    Returns:
        Tuple containing:
            - positions: List of atomic positions at each step
            - lattice: Lattice parameters as matrix
            - species: Atomic species list
    """
    try:
        # Read POSCAR to get atom types and lattice information
        poscar = Poscar.from_file(poscar_path)
        structure = poscar.structure
        lattice = structure.lattice.matrix.tolist()
        species = [str(sp) for sp in structure.species]

        positions = []
        current_positions = []
        config_counter = 0
        atoms_count = len(species)

        with open(xdatcar_path, 'r', errors='replace') as f:
            lines = f.readlines()

            # Skip first 5 lines (title, scaling factor, lattice vectors)
            line_index = 5

            # Read atom types and quantities (skip these lines)
            line_index += 2

            # Read configurations
            while line_index < len(lines):
                line = lines[line_index].strip()

                # New configuration starts
                if "configuration" in line.lower() or "direct" in line.lower():
                    if current_positions and len(current_positions) == atoms_count:
                        positions.append(current_positions)
                    current_positions = []
                    config_counter += 1
                    line_index += 1
                    continue

                # Read atom positions
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        pos = [float(parts[0]), float(parts[1]), float(parts[2])]
                        current_positions.append(pos)
                    except ValueError:
                        pass

                line_index += 1

            # Add the last configuration
            if current_positions and len(current_positions) == atoms_count:
                positions.append(current_positions)

        logger.info(f"Extracted {len(positions)} configurations from XDATCAR")
        return positions, lattice, species
    except Exception as e:
        logger.error(f"Failed to parse XDATCAR: {e}")
        return [], [], []


def parse_outcar_forces(outcar_path: str) -> List[List[List[float]]]:
    """Extract atomic force information from OUTCAR file.

    Args:
        outcar_path: Path to OUTCAR file.

    Returns:
        List of atomic forces at each ionic step.
    """
    try:
        all_forces = []
        current_forces = []
        reading_forces = False

        with open(outcar_path, 'r', errors='replace') as f:
            for line in f:
                if "POSITION" in line and "TOTAL-FORCE" in line:
                    reading_forces = True
                    current_forces = []
                    # Skip the separator line
                    continue

                if reading_forces:
                    if "----" in line:  # Separator line, skip
                        continue

                    if "total drift" in line or len(line.strip()) == 0:
                        reading_forces = False
                        if current_forces:
                            all_forces.append(current_forces)
                        continue

                    parts = line.strip().split()
                    if len(parts) >= 6:
                        try:
                            force = [float(parts[3]), float(parts[4]), float(parts[5])]
                            current_forces.append(force)
                        except (ValueError, IndexError):
                            pass

        logger.info(f"Extracted {len(all_forces)} force data sets from OUTCAR")
        return all_forces
    except Exception as e:
        logger.error(f"Failed to parse OUTCAR forces: {e}")
        return []


def read_kblock_from_incar(incar_path: str, sample_interval: int = 100) -> int:
    """Read KBLOCK parameter from INCAR file.

    Args:
        incar_path: Path to INCAR file.
        sample_interval: Configured sampling interval to use.

    Returns:
        Fixed sampling interval from configuration.
    """
    return sample_interval  # Use configuration parameter instead of reading file


def extract_frames_from_files(base_dir: str) -> Dict[str, Any]:
    """Extract AIMD frames from VASP output files.

    Args:
        base_dir: Path to VASP calculation directory.

    Returns:
        Dictionary containing structures, energies, and forces data.
        Structure: {
            "structures": List of structure data,
            "labels": {
                "energies": List of energies,
                "forces": List of force arrays
            }
        }
    """
    # Check necessary files
    oszicar_path = os.path.join(base_dir, "OSZICAR")
    xdatcar_path = os.path.join(base_dir, "XDATCAR")
    outcar_path = os.path.join(base_dir, "OUTCAR")
    poscar_path = os.path.join(base_dir, "CONTCAR")
    if not os.path.exists(poscar_path):
        poscar_path = os.path.join(base_dir, "POSCAR")

    if not os.path.exists(oszicar_path):
        logger.error(f"OSZICAR file not found: {oszicar_path}")
        return {}

    # Extract basic data
    energies = parse_oszicar_energy(oszicar_path)

    # Try to extract positions from XDATCAR
    positions = []
    lattice = []
    species = []
    if os.path.exists(xdatcar_path):
        positions, lattice, species = parse_xdatcar(xdatcar_path, poscar_path)

    # If XDATCAR is not available or empty, try to get basic structure info from POSCAR
    if not positions and os.path.exists(poscar_path):
        try:
            poscar = Poscar.from_file(poscar_path)
            structure = poscar.structure
            lattice = structure.lattice.matrix.tolist()
            species = [str(sp) for sp in structure.species]
            # Use initial positions as default values
            positions = [structure.frac_coords.tolist()] * len(energies)
            logger.info(f"Using initial POSCAR structure as default for {len(energies)} frames")
        except Exception as e:
            logger.error(f"Failed to read structure from POSCAR: {e}")

    # Try to extract forces from OUTCAR
    forces = []
    if os.path.exists(outcar_path):
        forces = parse_outcar_forces(outcar_path)

    # Create dataset
    dataset = {
        "structures": [],
        "labels": {
            "energies": [],
            "forces": []
        }
    }

    # Determine available frame count
    frame_count = min(len(energies), len(positions)) if positions else len(energies)
    force_count = len(forces)

    logger.info(
        f"Available frame summary: energies={len(energies)}, "
        f"positions={len(positions)}, forces={force_count}"
    )

    # Calculate atom count for per-atom energy
    num_atoms = len(species) if species else 0
    if num_atoms == 0:
        logger.error("Could not determine atom count, cannot calculate per-atom energy")
        return {}

    logger.info(f"System contains {num_atoms} atoms, will calculate per-atom energy")

    # Integrate data into frames
    for i in range(frame_count):
        if not positions or i >= len(positions):
            continue

        structure_data = {
            "lattice": lattice,
            "species": species,
            "coords": positions[i]
        }

        force_data = forces[i] if i < force_count else None

        # Only add this frame when force data is available
        if force_data is not None:
            # Calculate per-atom energy
            per_atom_energy = energies[i] / num_atoms  # Convert total energy to per-atom energy
            dataset["structures"].append(structure_data)
            dataset["labels"]["energies"].append(per_atom_energy)
            dataset["labels"]["forces"].append(force_data)

    logger.info(f"Successfully created {len(dataset['structures'])} frames of data")
    return dataset


def convert_to_chgnet_format(dataset: Dict[str, Any]) -> Dict[str, Any]:
    """Convert dataset to format required for CHGNet fine-tuning.

    Args:
        dataset: Original dataset from VASP parsing.

    Returns:
        Dataset formatted for CHGNet training with structures, energies, and forces.
    """
    if not dataset or not dataset["structures"]:
        logger.error("Dataset is empty, cannot convert")
        return {}

    # Check data completeness
    num_frames = len(dataset["structures"])
    if (len(dataset["labels"]["energies"]) != num_frames or
            len(dataset["labels"]["forces"]) != num_frames):
        logger.error("Dataset is incomplete, frame, energy, and force counts do not match")
        return {}

    # Ensure force data is not None for all frames
    valid_frames = []
    valid_energies = []
    valid_forces = []

    for i in range(num_frames):
        if dataset["labels"]["forces"][i] is not None:
            valid_frames.append(dataset["structures"][i])
            valid_energies.append(dataset["labels"]["energies"][i])
            valid_forces.append(dataset["labels"]["forces"][i])

    num_valid = len(valid_frames)
    logger.info(f"Selected {num_valid} valid frames (with complete force information)")

    if num_valid == 0:
        logger.error("No valid frames with complete force information found")
        return {}

    # Ensure all force arrays have consistent shapes
    force_lengths = [len(force) for force in valid_forces]
    if len(set(force_lengths)) > 1:
        logger.error(f"Force array lengths are inconsistent: {set(force_lengths)}")
        # Get the most common force array length
        most_common_length = Counter(force_lengths).most_common(1)[0][0]
        logger.info(f"Using most common force array length: {most_common_length}")

        # Only keep frames with the most common length
        filtered_frames = []
        filtered_energies = []
        filtered_forces = []

        for i in range(num_valid):
            if len(valid_forces[i]) == most_common_length:
                filtered_frames.append(valid_frames[i])
                filtered_energies.append(valid_energies[i])
                filtered_forces.append(valid_forces[i])

        valid_frames = filtered_frames
        valid_energies = filtered_energies
        valid_forces = filtered_forces

        num_valid = len(valid_frames)
        logger.info(f"After filtering, {num_valid} valid frames remain")

    # Create list of pymatgen structure objects
    structures = []
    for frame in valid_frames:
        try:
            # Create lattice
            lattice_matrix = np.array(frame["lattice"])
            # Create atomic coordinates
            coords = np.array(frame["coords"])
            species = frame["species"]

            # Ensure atom count and coordinate count match
            if len(species) != len(coords):
                logger.warning(
                    f"Atom count ({len(species)}) and coordinate count ({len(coords)}) "
                    f"mismatch, truncating to shorter length"
                )
                min_length = min(len(species), len(coords))
                species = species[:min_length]
                coords = coords[:min_length]

            # Create pymatgen structure
            structure = Structure(lattice_matrix, species, coords, coords_are_cartesian=False)
            structures.append(structure)
        except Exception as e:
            logger.error(f"Failed to create structure object: {e}")
            return {}

    # Set energies and forces
    energies = np.array(valid_energies)

    # Convert force list to numpy array, ensure consistent shape
    forces_np = np.array(valid_forces)

    # Create CHGNet format dataset
    chgnet_dataset = {
        "structures": structures,
        "energies": energies,
        "forces": forces_np
    }

    logger.info(f"Successfully created CHGNet format dataset with {len(structures)} structures")
    logger.info(f"Energy array shape: {energies.shape}")
    logger.info(f"Force array shape: {forces_np.shape}")

    return chgnet_dataset


def save_chgnet_dataset(dataset: Dict[str, Any], output_path: str) -> None:
    """Save CHGNet format dataset to JSON file.

    Args:
        dataset: Dataset in CHGNet format.
        output_path: Output file path for JSON dataset.
    """
    if not dataset or not dataset.get("structures"):
        logger.error("Dataset is empty, cannot save")
        return

    try:
        # Create simplified format required by CHGNet
        structures_data = []
        for struct in dataset["structures"]:
            # Extract necessary structure information
            lattice = struct.lattice.matrix.tolist()
            # Ensure element symbols are correctly formatted
            species = [str(site.specie.symbol) for site in struct]
            coords = struct.frac_coords.tolist()

            structures_data.append({
                "lattice": lattice,
                "species": species,
                "coords": coords
            })

        # Create format expected by CHGNet, add empty stresses data
        num_structures = len(structures_data)

        # Create an empty stress tensor (3x3 zero matrix) for each structure
        empty_stresses = [
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]] 
            for _ in range(num_structures)
        ]

        serializable_dataset = {
            "structures": structures_data,
            "labels": {
                "energies": dataset["energies"].tolist(),
                "forces": dataset["forces"].tolist(),
                "stresses": empty_stresses
            }
        }

        # Save as JSON
        with open(output_path, "w") as f:
            json.dump(serializable_dataset, f, indent=2)

        logger.info(f"Successfully saved CHGNet format dataset to {output_path}")
        logger.info("Note: Empty stress tensors added since stress data was not provided")
    except Exception as e:
        logger.error(f"Failed to save CHGNet format dataset: {e}")


def find_candidate_directories(base_dir: str) -> List[str]:
    """Find AIMD candidate directories in base directory.

    Args:
        base_dir: Base directory to search in.

    Returns:
        List of candidate directory paths matching the pattern.
    """
    candidate_dirs = []
    
    aimd_pattern = os.path.join(base_dir, "*aimd*")
    aimd_dirs = glob.glob(aimd_pattern)
    candidate_dirs.extend(aimd_dirs)
    
    temp_patterns = [
        os.path.join(base_dir, "*K_aimd*"),
        os.path.join(base_dir, "*k_aimd*")
    ]
    
    for pattern in temp_patterns:
        temp_dirs = glob.glob(pattern)
        candidate_dirs.extend(temp_dirs)
    
    candidate_dirs = list(set(candidate_dirs))
    
    candidate_dirs = [d for d in candidate_dirs if os.path.isdir(d)]
    
    if not candidate_dirs:
        logger.error(f"No AIMD directories found in {base_dir}")
        return []

    logger.info(f"Found {len(candidate_dirs)} AIMD directories")
    for dir_path in sorted(candidate_dirs):
        logger.info(f"  - {os.path.basename(dir_path)}")
    
    return sorted(candidate_dirs)


def process_directory(dir_path: str, sample_interval: int = 100) -> List[Dict[str, Any]]:
    """Process a single AIMD directory to extract frames.

    Args:
        dir_path: Path to AIMD calculation directory.
        sample_interval: Sampling interval for frame extraction.

    Returns:
        List of valid frames with structure, energy, and force data.
    """
    dir_name = os.path.basename(dir_path)
    logger.info(f"Processing AIMD directory: {dir_name}...")

    # Read KBLOCK parameter
    incar_path = os.path.join(dir_path, "INCAR")
    kblock = read_kblock_from_incar(incar_path, sample_interval)
    logger.info(f"Using sampling interval: {kblock} steps")

    # Extract data
    dir_dataset = extract_frames_from_files(dir_path)

    valid_frames = []
    if dir_dataset and "structures" in dir_dataset and dir_dataset["structures"]:
        frames_count = len(dir_dataset["structures"])
        logger.info(f"Extracted {frames_count} frames from {dir_name}")

        # Only keep frames at every KBLOCK step, to match VASP output frequency
        sampled_indices = range(0, frames_count, kblock)

        # Create frame data
        for i in sampled_indices:
            if i < frames_count:
                # Only add when force data is available
                if (dir_dataset["labels"]["forces"] and
                    i < len(dir_dataset["labels"]["forces"]) and
                        dir_dataset["labels"]["forces"][i] is not None):

                    frame = {
                        "structure": dir_dataset["structures"][i],
                        "energy": dir_dataset["labels"]["energies"][i],
                        "forces": dir_dataset["labels"]["forces"][i]
                    }
                    valid_frames.append(frame)

        logger.info(
            f"Sampled {len(sampled_indices)} frames from {dir_name}, "
            f"valid frames: {len(valid_frames)}"
        )
    else:
        logger.warning(f"Could not extract valid data from {dir_name}")

    return valid_frames


def filter_consistent_forces(frames: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Filter frames to ensure consistent force array lengths.

    Args:
        frames: List of frames to filter.

    Returns:
        List of filtered frames with consistent force array dimensions.
    """
    # Collect all force array lengths
    force_lengths = [len(frame["forces"]) for frame in frames]
    if len(set(force_lengths)) > 1:
        logger.warning(f"Force array lengths inconsistent across frames: {set(force_lengths)}")
        # Get the most common force array length
        most_common_length = Counter(force_lengths).most_common(1)[0][0]
        logger.info(f"Using most common force array length: {most_common_length}")

        # Filter out frames with non-conforming force array lengths
        filtered_frames = [frame for frame in frames if len(frame["forces"]) == most_common_length]
        logger.info(f"After filtering, {len(filtered_frames)} valid frames remain")
        return filtered_frames

    return frames


def build_chgnet_dataset(frames: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build CHGNet format dataset from processed frames.

    Args:
        frames: List of validated frames with structure and property data.

    Returns:
        Dataset formatted for CHGNet training.
    """
    structures = []
    energies = []
    forces = []

    for frame in frames:
        try:
            # Create lattice
            lattice_matrix = np.array(frame["structure"]["lattice"])
            # Create atomic coordinates
            coords = np.array(frame["structure"]["coords"])
            species = frame["structure"]["species"]

            # Ensure atom count and coordinate count match
            if len(species) != len(coords):
                logger.warning(
                    f"Atom count ({len(species)}) and coordinate count ({len(coords)}) "
                    f"mismatch, truncating to shorter length"
                )
                min_length = min(len(species), len(coords))
                species = species[:min_length]
                coords = coords[:min_length]

            # Create pymatgen structure
            structure = Structure(lattice_matrix, species, coords, coords_are_cartesian=False)
            structures.append(structure)

            # Note: energy is already per-atom energy here
            energies.append(frame["energy"])
            forces.append(frame["forces"])
        except Exception as e:
            logger.error(f"Failed to create structure object: {e}")
            continue

    # Convert to numpy arrays
    energies_np = np.array(energies)
    forces_np = np.array(forces)

    # Create CHGNet format dataset
    chgnet_dataset = {
        "structures": structures,
        "energies": energies_np,
        "forces": forces_np
    }

    logger.info(f"Successfully created CHGNet format dataset with {len(structures)} structures")
    logger.info(f"Energy array shape: {energies_np.shape}")
    logger.info(f"Force array shape: {forces_np.shape}")

    return chgnet_dataset


def process_aimd_data(base_dir: str, output_json_path: str, sample_interval: int = 100) -> bool:
    """Process AIMD directories and generate training dataset.

    Args:
        base_dir: Base directory containing AIMD candidate folders.
        output_json_path: Output path for JSON dataset file.
        sample_interval: Sampling interval for frame extraction.

    Returns:
        True if processing completed successfully, False otherwise.
    """
    # Find candidate directories
    candidate_dirs = find_candidate_directories(base_dir)
    if not candidate_dirs:
        return False

    # Process each directory
    all_frames = []
    for dir_path in candidate_dirs:
        frames = process_directory(dir_path, sample_interval)
        all_frames.extend(frames)

    total_frames = len(all_frames)
    logger.info(f"Collected {total_frames} valid frames from all directories")

    if not total_frames:
        logger.error("Could not extract any valid frames, cannot generate dataset")
        return False

    # Use all available frames (no sampling limit)
    logger.info(f"Using all {total_frames} available frames")

    # Filter frames to ensure consistent force array lengths
    filtered_frames = filter_consistent_forces(all_frames)

    # Build CHGNet format dataset
    chgnet_dataset = build_chgnet_dataset(filtered_frames)

    # Save dataset
    save_chgnet_dataset(chgnet_dataset, output_json_path)
    logger.info("Dataset generation completed successfully")

    return True


def main():
    """Main entry point for AIMD data processing."""
    # Configuration parameters
    SAMPLE_INTERVAL = 100  # Fixed sampling interval - frames to skip between samples
    
    config = {
        'base_directory': "./dataset/aimd_jobs",
        'output_json_path': "./aimd_dataset.json",
        'sample_interval': SAMPLE_INTERVAL
    }

    logger.info(f"Configuration: Sample interval = {SAMPLE_INTERVAL} steps")

    # Create and run processor
    success = process_aimd_data(
        config['base_directory'],
        config['output_json_path'],
        config['sample_interval']
    )

    if not success:
        logger.error("AIMD processing failed")
        sys.exit(1)
    else:
        logger.info("AIMD processing completed successfully")


if __name__ == "__main__":
    main()