from typing import List, Dict, Union, Optional, Tuple, Any
import numpy as np
from ase.io import read, write
from ase.build import make_supercell
from ase.atoms import Atoms
from ase.atom import Atom
import random
from pathlib import Path
import json
import argparse
import logging


def setup_logging() -> logging.Logger:
    """Configure the logging system.

    Returns:
        logging.Logger: Configured logger instance.
    """
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)


# Initialize logger
logger = setup_logging()


def create_supercell(structure: Atoms,
                     supercell_matrix: Union[List[int], np.ndarray]) -> Atoms:
    """Create a supercell using the given matrix.

    Args:
        structure: Input structure to create supercell from.
        supercell_matrix: Supercell matrix. Can be a list of length 3 for 
            diagonal supercell or a 3x3 numpy array.

    Returns:
        Atoms: Supercell structure.

    Raises:
        ValueError: If supercell matrix format is invalid.
    """
    if isinstance(supercell_matrix, list):
        if len(supercell_matrix) == 3:
            P = np.diag(supercell_matrix)
        else:
            raise ValueError("Supercell matrix list must be of length 3 for diagonal supercell.")
    elif isinstance(supercell_matrix, np.ndarray) and supercell_matrix.shape == (3, 3):
        P = supercell_matrix
    else:
        raise ValueError("Invalid supercell matrix provided.")

    supercell = make_supercell(structure, P)
    supercell.wrap()
    return supercell


def check_dopant_separation(structure: Atoms,
                            dopant: str = 'Y',
                            min_yy_distance: float = 5.0) -> bool:
    """Check Y³⁺ dopant separation to avoid excessive clustering.

    Args:
        structure: Structure object to check.
        dopant: Dopant element symbol.
        min_yy_distance: Minimum Y-Y distance in Angstroms.

    Returns:
        bool: True if distance requirement is satisfied, False otherwise.
    """
    dopant_positions = [atom.position for atom in structure if atom.symbol == dopant]

    for i in range(len(dopant_positions)):
        for j in range(i+1, len(dopant_positions)):
            dist = np.linalg.norm(dopant_positions[i] - dopant_positions[j])
            if dist < min_yy_distance:
                logger.warning(
                    f"{dopant}-{dopant} distance {dist:.2f} Å is below minimum {min_yy_distance} Å"
                )
                return False
    return True


def generate_dopant_configuration(host_indices: List[int],
                                  n_dopants: int,
                                  structure: Atoms,
                                  dopant: str = 'Y',
                                  min_yy_distance: float = 5.0,
                                  max_attempts: int = 100) -> List[int]:
    """Generate dopant configuration satisfying distance constraints.

    Args:
        host_indices: List of host atom indices available for doping.
        n_dopants: Number of dopants to place.
        structure: Structure object for distance calculations.
        dopant: Dopant element symbol.
        min_yy_distance: Minimum Y-Y separation distance in Angstroms.
        max_attempts: Maximum number of configuration attempts.

    Returns:
        List of dopant site indices. Returns random configuration if 
        constraints cannot be satisfied.
    """
    for attempt in range(max_attempts):
        # Randomly select dopant sites
        candidate_indices = random.sample(host_indices, n_dopants)

        # Create temporary structure to check distances
        temp_structure = structure.copy()
        for idx in candidate_indices:
            temp_structure[idx].symbol = dopant

        # Check Y-Y distances
        if check_dopant_separation(temp_structure, dopant, min_yy_distance):
            logger.info(f"Found valid dopant configuration after {attempt + 1} attempts")
            return candidate_indices

        logger.debug(f"Attempt {attempt + 1}: Y-Y distance constraint not satisfied")

    logger.warning(f"Could not find valid dopant configuration after {max_attempts} attempts")
    logger.warning("Using random configuration without distance constraint")
    return random.sample(host_indices, n_dopants)


def get_candidate_oxygen_sites(structure: Atoms,
                               dopant: str = 'Y',
                               screening_radius: float = 4.0) -> List[int]:
    """Screen oxygen sites within Y³⁺ radius following paper methodology.

    Args:
        structure: Structure object to analyze.
        dopant: Dopant element symbol.
        screening_radius: Screening radius in Angstroms for oxygen site selection.

    Returns:
        List of candidate oxygen atom indices within screening radius.
    """
    dopant_positions = [atom.position for atom in structure if atom.symbol == dopant]

    if len(dopant_positions) == 0:
        logger.warning("No dopant atoms found for screening")
        return [i for i, atom in enumerate(structure) if atom.symbol == 'O']

    candidate_o_indices = []
    for i, atom in enumerate(structure):
        if atom.symbol == 'O':
            for dopant_pos in dopant_positions:
                dist = np.linalg.norm(atom.position - dopant_pos)
                if dist <= screening_radius:
                    candidate_o_indices.append(i)
                    break

    logger.info(
        f"Found {len(candidate_o_indices)} oxygen sites within "
        f"{screening_radius} Å of {dopant} dopants"
    )
    return candidate_o_indices


def check_proton_distances(structure: Atoms, min_hh_distance: float = 2.0) -> bool:
    """Check if proton-proton distances are reasonable.

    Args:
        structure: Structure object to check.
        min_hh_distance: Minimum H-H distance in Angstroms.

    Returns:
        bool: True if distance requirement is satisfied, False otherwise.
    """
    h_positions = [atom.position for atom in structure if atom.symbol == 'H']

    if len(h_positions) <= 1:
        return True

    for i in range(len(h_positions)):
        for j in range(i+1, len(h_positions)):
            dist = np.linalg.norm(h_positions[i] - h_positions[j])
            if dist < min_hh_distance:
                logger.warning(
                    f"H-H distance {dist:.2f} Å is below minimum {min_hh_distance} Å"
                )
                return False
    return True


def add_protons_with_constraints(structure: Atoms,
                                 n_protons: int,
                                 dopant: str = 'Y',
                                 oh_distance: float = 0.98,
                                 screening_radius: float = 4.0,
                                 min_hh_distance: float = 2.0,
                                 max_attempts: int = 100) -> Atoms:
    """Add protons with distance constraint checks.

    Args:
        structure: Input structure object.
        n_protons: Number of protons to add.
        dopant: Dopant element symbol.
        oh_distance: O-H bond length in Angstroms.
        screening_radius: Y³⁺ screening radius in Angstroms.
        min_hh_distance: Minimum H-H distance in Angstroms.
        max_attempts: Maximum number of configuration attempts.

    Returns:
        Structure with added protons satisfying distance constraints.
    """
    new_structure = structure.copy()

    # Screen oxygen sites within Y³⁺ radius following paper methodology
    candidate_o_indices = get_candidate_oxygen_sites(new_structure, dopant, screening_radius)

    if len(candidate_o_indices) == 0:
        logger.warning("No candidate oxygen sites found, using all oxygen atoms")
        candidate_o_indices = [i for i, atom in enumerate(new_structure) if atom.symbol == 'O']

    # Get dopant positions for scoring calculation
    dopant_positions = [atom.position for atom in new_structure if atom.symbol == dopant]

    # Calculate score for each candidate oxygen atom
    scores = []
    for o_idx in candidate_o_indices:
        o_pos = new_structure[o_idx].position
        if dopant_positions:
            distances = [np.linalg.norm(o_pos - d_pos) for d_pos in dopant_positions]
            # Higher score for oxygen atoms closer to dopants
            score = sum(1.0/d for d in distances if d > 0)
            scores.append((o_idx, score))
        else:
            scores.append((o_idx, 1.0))

    # Sort by score (highest first)
    scores.sort(key=lambda x: x[1], reverse=True)

    # Attempt to add protons satisfying H-H distance constraints
    for attempt in range(max_attempts):
        temp_structure = new_structure.copy()
        added_protons = 0

        for o_idx, score in scores:
            if added_protons >= n_protons:
                break

            o_pos = temp_structure[o_idx].position

            # Find nearest dopant to determine proton placement direction
            if dopant_positions:
                distances = [(np.linalg.norm(o_pos - d_pos), d_pos) for d_pos in dopant_positions]
                distances.sort(key=lambda x: x[0])
                nearest_distance, nearest_dopant_pos = distances[0]

                # Calculate vector from oxygen to nearest dopant
                vec = nearest_dopant_pos - o_pos
                norm = np.linalg.norm(vec)

                if norm > 0:
                    unit_vec = vec / norm
                else:
                    unit_vec = np.random.randn(3)
                    unit_vec /= np.linalg.norm(unit_vec)
            else:
                unit_vec = np.random.randn(3)
                unit_vec /= np.linalg.norm(unit_vec)

            # Place proton in direction away from dopant
            proton_pos = o_pos - unit_vec * oh_distance
            temp_structure.append(Atom("H", position=proton_pos))

            # Check H-H distance constraints
            if check_proton_distances(temp_structure, min_hh_distance):
                added_protons += 1
            else:
                # Remove just added proton
                temp_structure.pop()

        if added_protons == n_protons:
            logger.info(
                f"Successfully added {n_protons} protons with distance constraints "
                f"after {attempt + 1} attempts"
            )
            temp_structure.wrap()
            return temp_structure

        logger.debug(f"Attempt {attempt + 1}: Only added {added_protons}/{n_protons} protons with constraints")

    # If constraints cannot be satisfied, relax H-H distance requirement
    logger.warning(f"Could not add all protons with {min_hh_distance} Å H-H constraint")
    logger.warning("Relaxing H-H distance constraint to 1.5 Å")

    return add_protons_with_constraints(
        new_structure, n_protons, dopant, oh_distance,
        screening_radius, 1.5, max_attempts//2
    )


def add_protons_simple(structure: Atoms,
                       n_protons: int,
                       dopant: str = 'Y',
                       oh_distance: float = 0.98) -> Atoms:
    """Add protons using original method (backward compatibility).

    Args:
        structure: Input structure object.
        n_protons: Number of protons to add.
        dopant: Dopant element symbol.
        oh_distance: O-H bond length in Angstroms.

    Returns:
        Structure with added protons using original placement strategy.
    """
    new_structure = structure.copy()

    # Get all oxygen atom indices
    o_indices = [i for i, atom in enumerate(new_structure) if atom.symbol == 'O']

    # Get all dopant positions
    dopant_positions = [atom.position for atom in new_structure if atom.symbol == dopant]

    if len(dopant_positions) == 0:
        logger.warning("No dopant atoms found; adding protons randomly to oxygen atoms.")
        selected = random.sample(o_indices, min(n_protons, len(o_indices)))
    else:
        # Calculate score for each oxygen atom
        scores = []
        for o_idx in o_indices:
            o_pos = new_structure[o_idx].position
            distances = [np.linalg.norm(o_pos - d_pos) for d_pos in dopant_positions]
            score = sum(1.0/d for d in distances if d > 0)
            scores.append((o_idx, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        selected = [idx for idx, score in scores[:n_protons]]

    # Add protons to selected oxygen atoms
    for o_idx in selected:
        o_pos = new_structure[o_idx].position

        if dopant_positions:
            distances = [(np.linalg.norm(o_pos - d_pos), d_pos) for d_pos in dopant_positions]
            distances.sort(key=lambda x: x[0])
            nearest_distance, nearest_dopant_pos = distances[0]

            vec = nearest_dopant_pos - o_pos
            norm = np.linalg.norm(vec)

            if norm == 0:
                unit_vec = np.random.randn(3)
                unit_vec /= np.linalg.norm(unit_vec)
            else:
                unit_vec = vec / norm
        else:
            unit_vec = np.random.randn(3)
            unit_vec /= np.linalg.norm(unit_vec)

        proton_pos = o_pos - unit_vec * oh_distance
        new_structure.append(Atom("H", position=proton_pos))

    new_structure.wrap()
    return new_structure


def sort_atoms(structure: Atoms, host: str = 'Zr', dopant: str = 'Y') -> Atoms:
    """Sort atoms by element type and position.

    Args:
        structure: Structure to sort.
        host: Host element symbol.
        dopant: Dopant element symbol.

    Returns:
        Sorted structure with atoms ordered by element priority and position.
    """
    def sort_key(atom):
        priority = {'Ba': 0, host: 1, 'O': 2, dopant: 3, 'H': 4}
        return (priority.get(atom.symbol, 99),
                atom.position[2],
                atom.position[1],
                atom.position[0])

    sorted_indices = sorted(range(len(structure)), key=lambda i: sort_key(structure[i]))
    return structure[sorted_indices]


def validate_structure(structure: Atoms,
                       expected_composition: Optional[Dict[str, int]] = None) -> bool:
    """Validate the generated structure.

    Args:
        structure: Structure object to validate.
        expected_composition: Expected atomic composition (optional).

    Returns:
        bool: True if structure is valid, False otherwise.
    """
    # Check charge neutrality
    charges = {'Ba': 2, 'Zr': 4, 'Y': 3, 'O': -2, 'H': 1}
    total_charge = sum(charges.get(atom.symbol, 0) for atom in structure)

    if total_charge != 0:
        logger.warning(f"Structure is not charge neutral: total charge = {total_charge}")
        return False

    # Check composition (if provided)
    if expected_composition:
        actual_composition = {}
        for atom in structure:
            actual_composition[atom.symbol] = actual_composition.get(atom.symbol, 0) + 1

        if actual_composition != expected_composition:
            logger.warning(
                f"Composition mismatch: expected {expected_composition}, "
                f"got {actual_composition}"
            )
            return False

    # Check distance constraints
    if not check_dopant_separation(structure, 'Y', 5.0):
        logger.warning("Y-Y distance constraint violated")

    if not check_proton_distances(structure, 2.0):
        logger.warning("H-H distance constraint violated")

    logger.info("Structure validation passed")
    return True


def generate_doped_structure(input_file: str,
                             supercell_matrix: List[int],
                             doping_fraction: float,
                             dopant: str = 'Y',
                             host: str = 'Zr',
                             random_seed: Optional[int] = None,
                             add_proton_flag: bool = True,
                             n_protons: int = 0,
                             use_distance_constraints: bool = True) -> Tuple[Atoms, Dict[str, Any]]:
    """Generate doped structure with distance constraints.

    Args:
        input_file: Path to input structure file.
        supercell_matrix: Supercell dimensions as list of 3 integers.
        doping_fraction: Fraction of host sites to replace with dopant.
        dopant: Dopant element symbol.
        host: Host element symbol to be replaced.
        random_seed: Random seed for reproducibility (optional).
        add_proton_flag: Whether to add protons to the structure.
        n_protons: Number of protons to add if add_proton_flag is True.
        use_distance_constraints: Whether to apply distance constraints.

    Returns:
        Tuple containing structure object and metadata dictionary.
    """
    # Set random seed if provided
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)

    # Read initial structure
    structure = read(input_file)
    structure.wrap()
    logger.info(f"Read structure from {input_file} with {len(structure)} atoms.")

    # Create supercell
    supercell = create_supercell(structure, supercell_matrix)
    logger.info(f"Created supercell with {len(supercell)} atoms.")

    # Find host sites for doping
    host_indices = [i for i, atom in enumerate(supercell) if atom.symbol == host]
    n_dopants = max(1, int(round(len(host_indices) * doping_fraction)))
    logger.info(
        f"Found {len(host_indices)} host ({host}) sites, "
        f"doping {n_dopants} sites with {dopant}."
    )

    # Generate dopant configuration (considering distance constraints)
    if use_distance_constraints:
        dopant_indices = generate_dopant_configuration(host_indices, n_dopants, supercell, dopant)
    else:
        dopant_indices = random.sample(host_indices, n_dopants)

    # Perform doping
    for idx in dopant_indices:
        supercell[idx].symbol = dopant

    # Add protons (if needed)
    if add_proton_flag and n_protons > 0:
        if use_distance_constraints:
            supercell = add_protons_with_constraints(supercell, n_protons, dopant)
        else:
            # Use original method (backward compatibility)
            supercell = add_protons_simple(supercell, n_protons, dopant)
        logger.info(f"Added a total of {n_protons} proton(s).")

    # Sort atoms and ensure coordinates are within cell
    supercell = sort_atoms(supercell, host, dopant)
    supercell.wrap()

    # Validate structure
    validate_structure(supercell)

    # Calculate final composition
    symbols = [atom.symbol for atom in supercell]
    composition = {symbol: symbols.count(symbol) for symbol in set(symbols)}

    # Create metadata dictionary
    metadata = {
        "input_file": input_file,
        "dopant": dopant,
        "host": host,
        "doping_fraction": doping_fraction,
        "composition": composition,
        "n_atoms": len(supercell),
        "add_proton": add_proton_flag,
        "n_protons": n_protons,
        "use_distance_constraints": use_distance_constraints,
        "distance_parameters": {
            "y_screening_radius": 4.0,
            "min_hh_distance": 2.0,
            "min_yy_distance": 5.0,
            "oh_distance": 0.98
        }
    }

    return supercell, metadata


def generate_candidates(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """Generate multiple candidate structures based on command line arguments.

    Args:
        args: Parsed command line arguments containing structure generation parameters.

    Returns:
        List of metadata dictionaries for each generated candidate structure.
    """
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get base filename from input
    input_stem = Path(args.input).stem
    candidate_list = []

    # Generate requested number of candidates
    for i in range(args.n_candidates):
        # Increment seed for each candidate if provided
        seed = args.seed + i if args.seed is not None else None

        # Generate structure
        candidate_structure, metadata = generate_doped_structure(
            input_file=args.input,
            supercell_matrix=args.supercell,
            doping_fraction=args.ratio,
            dopant=args.dopant,
            host=args.host,
            random_seed=seed,
            add_proton_flag=not args.no_proton,
            n_protons=args.n_protons,
            use_distance_constraints=True  # Enable constraints by default
        )

        # Create filename and save structure
        output_filename = f"{input_stem}_{args.dopant}{int(args.ratio*100)}_candidate{i+1}.{args.format}"
        output_path = output_dir / output_filename
        write(output_path, candidate_structure)
        logger.info(f"Candidate {i+1} saved to {output_path}")

        # Save metadata
        metadata_filename = f"{input_stem}_{args.dopant}{int(args.ratio*100)}_candidate{i+1}.json"
        with open(output_dir / metadata_filename, 'w') as f:
            json.dump(metadata, f, indent=2)

        candidate_list.append(metadata)

    logger.info(f"Generated {len(candidate_list)} candidate structures.")
    return candidate_list


def setup_argument_parser() -> argparse.ArgumentParser:
    """Set up command line argument parser.

    Returns:
        Configured argument parser for the script.
    """
    parser = argparse.ArgumentParser(
        description='Generate doped perovskite candidate structures with optional proton addition',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        '--input', '-i',
        default='BaZrO3.cif',
        help='Input structure file (CIF, POSCAR, etc.)'
    )

    parser.add_argument(
        '--supercell', '-s',
        nargs=3, type=int, default=[2, 2, 2],
        help='Supercell dimensions (e.g., 2 2 2)'
    )

    parser.add_argument(
        '--dopant', '-d',
        default='Y',
        help='Dopant element symbol'
    )

    parser.add_argument(
        '--host', '-t',
        default='Zr',
        help='Host element to replace'
    )

    parser.add_argument(
        '--ratio', '-r',
        type=float, required=True,
        help='Doping ratio (0-1). For 2x2x2 use 0.125, for 4x4x4 use 0.09375'
    )

    parser.add_argument(
        '--n_candidates', '-n',
        type=int, default=5,
        help='Number of candidate structures to generate'
    )

    parser.add_argument(
        '--format', '-f',
        default='cif',
        choices=['cif', 'poscar', 'xyz', 'json'],
        help='Output file format'
    )

    parser.add_argument(
        '--seed',
        type=int, default=42,
        help='Base random seed (incremented for each candidate)'
    )

    parser.add_argument(
        '--output_dir', '-o',
        default='structures',
        help='Output directory for candidate structures'
    )

    parser.add_argument(
        '--no_proton',
        action='store_true',
        help='Do not add protons (generate only doped structure)'
    )

    parser.add_argument(
        '--n_protons',
        type=int, default=0,
        help='Number of protons to add (if adding protons). Should equal number of Y dopants for charge neutrality'
    )

    return parser


def main() -> None:
    """Main entry point of the program."""
    # Parse command line arguments
    parser = setup_argument_parser()
    args = parser.parse_args()

    # Set default n_protons based on doping ratio if not specified
    if args.n_protons == 0 and not args.no_proton:
        # Calculate number of dopants for charge neutrality
        total_host_sites = 8 * args.supercell[0] * args.supercell[1] * args.supercell[2]
        args.n_protons = max(1, int(round(total_host_sites * args.ratio)))
        logger.info(f"Auto-set n_protons to {args.n_protons} for charge neutrality")

    # Generate candidate structures
    generate_candidates(args)


if __name__ == "__main__":
    main()
