#!/usr/bin/env python3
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

# Setup logging
def setup_logging() -> logging.Logger:
    """
    Configure the logging system
    
    Returns:
    --------
    logging.Logger
        Configured logger instance
    """
    logging.basicConfig(level=logging.INFO, 
                       format='%(asctime)s - %(levelname)s - %(message)s')
    return logging.getLogger(__name__)

# Initialize logger
logger = setup_logging()

def create_supercell(structure: Atoms, 
                     supercell_matrix: Union[List[int], np.ndarray]) -> Atoms:
    """
    Create a supercell using the given matrix
    
    Parameters:
    -----------
    structure : Atoms
        Initial structure
    supercell_matrix : list or np.ndarray
        Supercell transformation matrix (3x3) or diagonal [a, b, c]
        
    Returns:
    --------
    Atoms
        Supercell structure
        
    Raises:
    -------
    ValueError
        If the supercell matrix has invalid format
    """
    if isinstance(supercell_matrix, list):
        # If input is a length-3 list, construct a diagonal matrix
        if len(supercell_matrix) == 3:
            P = np.diag(supercell_matrix)
        else:
            raise ValueError("Supercell matrix list must be of length 3 for diagonal supercell.")
    elif isinstance(supercell_matrix, np.ndarray) and supercell_matrix.shape == (3, 3):
        P = supercell_matrix
    else:
        raise ValueError("Invalid supercell matrix provided.")
    
    supercell = make_supercell(structure, P)
    supercell.wrap()  # Ensure all coordinates are within the cell
    return supercell

def sort_atoms(structure: Atoms, host: str = 'Zr', dopant: str = 'Y') -> Atoms:
    """
    Sort atoms by element type and position
    
    Parameters:
    -----------
    structure : Atoms
        Structure to sort
    host : str
        Host element symbol
    dopant : str
        Dopant element symbol
        
    Returns:
    --------
    Atoms
        Sorted structure
    """
    def sort_key(atom):
        priority = {'Ba': 0, host: 1, 'O': 2, dopant: 3}
        return (priority.get(atom.symbol, 99),
                atom.position[2],
                atom.position[1],
                atom.position[0])
                
    sorted_indices = sorted(range(len(structure)), key=lambda i: sort_key(structure[i]))
    return structure[sorted_indices]

def add_protons(structure: Atoms, n_protons: int, 
               dopant: str = 'Y', oh_distance: float = 0.98) -> Atoms:
    """
    Add protons near oxygen atoms close to dopant atoms
    
    Algorithm:
    1. Calculate a score for each oxygen atom based on proximity to dopants
    2. Choose the n_protons oxygens with highest scores
    3. Add protons in the direction away from the nearest dopant
    
    Parameters:
    -----------
    structure : Atoms
        Structure to add protons to
    n_protons : int
        Number of protons to add
    dopant : str
        Dopant element symbol
    oh_distance : float
        O-H bond distance in Å
        
    Returns:
    --------
    Atoms
        Structure with added protons
    """
    new_structure = structure.copy()
    
    # Get indices of all oxygen atoms
    o_indices = [i for i, atom in enumerate(new_structure) if atom.symbol == 'O']
    
    # Get positions of all dopant atoms
    dopant_positions = [atom.position for atom in new_structure if atom.symbol == dopant]
    
    if len(dopant_positions) == 0:
        logger.warning("No dopant atoms found; adding protons randomly to oxygen atoms.")
        selected = random.sample(o_indices, min(n_protons, len(o_indices)))
    else:
        # Calculate scores for each oxygen atom
        scores = []
        for o_idx in o_indices:
            o_pos = new_structure[o_idx].position
            distances = [np.linalg.norm(o_pos - d_pos) for d_pos in dopant_positions]
            # Sum of inverse distances (higher for oxygens closer to dopants)
            score = sum(1.0/d for d in distances if d > 0)
            scores.append((o_idx, score))
            
        # Sort by score (descending) and select top n_protons
        scores.sort(key=lambda x: x[1], reverse=True)
        selected = [idx for idx, score in scores[:n_protons]]

    # Add protons to selected oxygen atoms
    for o_idx in selected:
        o_pos = new_structure[o_idx].position
        
        if dopant_positions:
            # Find the nearest dopant
            distances = [(np.linalg.norm(o_pos - d_pos), d_pos) for d_pos in dopant_positions]
            distances.sort(key=lambda x: x[0])
            nearest_distance, nearest_dopant_pos = distances[0]
            
            # Calculate vector from oxygen to nearest dopant
            vec = nearest_dopant_pos - o_pos
            norm = np.linalg.norm(vec)
            
            if norm == 0:
                # If oxygen and dopant are at the same position (shouldn't happen)
                unit_vec = np.random.randn(3)
                unit_vec /= np.linalg.norm(unit_vec)
            else:
                unit_vec = vec / norm
        else:
            # If no dopants, choose random direction
            unit_vec = np.random.randn(3)
            unit_vec /= np.linalg.norm(unit_vec)
            
        # Place proton in the direction away from the dopant
        proton_pos = o_pos - unit_vec * oh_distance
        new_structure.append(Atom("H", position=proton_pos))
    
    # Ensure coordinates are within the cell
    new_structure.wrap()
    return new_structure

def generate_doped_structure(input_file: str,
                            supercell_matrix: List[int],
                            doping_fraction: float,
                            dopant: str = 'Y',
                            host: str = 'Zr',
                            random_seed: Optional[int] = None,
                            add_proton_flag: bool = True,
                            n_protons: int = 0) -> Tuple[Atoms, Dict[str, Any]]:
    """
    Generate a doped structure by random substitution
    
    Parameters:
    -----------
    input_file : str
        Path to input structure file
    supercell_matrix : List[int]
        Supercell dimensions [a, b, c]
    doping_fraction : float
        Fraction of host atoms to replace (0-1)
    dopant : str
        Dopant element symbol
    host : str
        Host element to be replaced
    random_seed : int, optional
        Random seed for reproducibility
    add_proton_flag : bool
        Whether to add protons
    n_protons : int
        Number of protons to add
        
    Returns:
    --------
    tuple
        (doped_structure, metadata_dict)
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
    logger.info(f"Found {len(host_indices)} host ({host}) sites, doping {n_dopants} sites with {dopant}.")

    # Randomly substitute host atoms with dopant
    dopant_indices = random.sample(host_indices, n_dopants)
    for idx in dopant_indices:
        supercell[idx].symbol = dopant

    # Sort atoms and ensure coordinates are within the cell
    supercell = sort_atoms(supercell, host, dopant)
    supercell.wrap()

    # Add protons if requested
    if add_proton_flag and n_protons > 0:
        supercell = add_protons(
            supercell, n_protons=n_protons, dopant=dopant, oh_distance=0.98
        )
        logger.info(f"Added a total of {n_protons} proton(s).")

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
        "n_protons": n_protons
    }

    return supercell, metadata

def generate_candidates(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """
    Generate multiple candidate structures based on command line arguments
    
    Parameters:
    -----------
    args : argparse.Namespace
        Command line arguments
        
    Returns:
    --------
    list
        List of metadata dictionaries for generated structures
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
            n_protons=args.n_protons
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
    """
    Set up command line argument parser
    
    Returns:
    --------
    argparse.ArgumentParser
        Configured argument parser
    """
    parser = argparse.ArgumentParser(
        description='Generate doped perovskite candidate structures with optional proton addition'
    )
    parser.add_argument('--input', '-i', default='BaZrO3.cif',
                        help='Input structure file (e.g., CIF)')
    parser.add_argument('--supercell', '-s', nargs=3, type=int, default=[3, 3, 3],
                        help='Supercell dimensions (e.g., 3 3 3)')
    parser.add_argument('--dopant', '-d', default='Y',
                        help='Dopant element')
    parser.add_argument('--host', '-t', default='Zr',
                        help='Host element to replace')
    parser.add_argument('--ratio', '-r', type=float, required=True,
                        help='Doping ratio (0-1)')
    parser.add_argument('--n_candidates', '-n', type=int, default=20,
                        help='Number of candidate structures to generate')
    parser.add_argument('--format', '-f', default='cif',
                        choices=['cif', 'poscar', 'xyz', 'json'],
                        help='Output file format')
    parser.add_argument('--seed', type=int, default=None,
                        help='Base random seed (will be incremented for each candidate)')
    parser.add_argument('--output_dir', '-o', default='candidates',
                        help='Output directory for candidate structures')
    parser.add_argument('--no_proton', action='store_true',
                        help='Do not add protons (skip protonation step)')
    parser.add_argument('--n_protons', type=int, default=0,
                        help='Total number of protons to add (if adding protons)')
    
    return parser

def main() -> None:
    """Main entry point of the program"""
    # Parse command line arguments
    parser = setup_argument_parser()
    args = parser.parse_args()
    
    # Generate candidate structures
    generate_candidates(args)

if __name__ == "__main__":
    main()