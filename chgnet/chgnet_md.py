#!/usr/bin/env python3
import os
import time
import argparse
import numpy as np
import torch
from pathlib import Path

from ase.io import read, write
from ase import Atom
from ase.constraints import FixAtoms
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

from chgnet.model import CHGNet
from chgnet.model.dynamics import MolecularDynamics
from chgnet.model import StructOptimizer
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

# Import logging utility
from utils import setup_logging

def create_directories(output_dir):
    """Create necessary directories for the MD simulation process."""
    for directory in [output_dir, f"{output_dir}/trajectories"]:
        os.makedirs(directory, exist_ok=True)

def load_structure(structure_file, logger):
    """
    Load a structure file and perform basic validation.
    
    Args:
        structure_file: Path to the structure file
        logger: Logger instance
        
    Returns:
        structure: Pymatgen Structure object or None if loading fails
    """
    if not os.path.exists(structure_file):
        logger.error(f"Structure file does not exist: {structure_file}")
        return None
        
    logger.info(f"Loading structure file: {structure_file}")
    
    # Load with ASE to support more formats
    atoms = read(structure_file)
    logger.info(f"Structure contains {len(atoms)} atoms; formula: {atoms.get_chemical_formula()}")
    
    # Convert to Pymatgen Structure
    converter = AseAtomsAdaptor()
    structure = converter.get_structure(atoms)
    
    return structure

def add_protons(structure, n_protons, output_dir, logger):
    """
    Add protons near oxygen atoms.
    
    Args:
        structure: Pymatgen Structure object
        n_protons: Number of protons to add
        output_dir: Output directory path
        logger: Logger instance
        
    Returns:
        structure: Modified Pymatgen Structure
        proton_indices: List of indices of added protons
    """
    # Convert to ASE Atoms for easier manipulation
    converter = AseAtomsAdaptor()
    atoms = converter.get_atoms(structure)
    initial_atom_count = len(atoms)
    
    OH_BOND_LENGTH = 0.98  # Å
    MAX_NEIGHBOR_DIST = 3.0  # Å

    o_indices = [i for i, sym in enumerate(atoms.get_chemical_symbols()) if sym == 'O']
    if len(o_indices) < n_protons:
        logger.warning(f"Requested {n_protons} protons but only {len(o_indices)} oxygen atoms are available; adjusting.")
        n_protons = len(o_indices)
    
    used_oxygens = []
    cell = atoms.get_cell()
    pbc = atoms.get_pbc()
    
    for i in range(n_protons):
        available_oxygens = [idx for idx in o_indices if idx not in used_oxygens]
        if not available_oxygens:
            logger.warning(f"No more available oxygen atoms for proton doping, only added {i} protons")
            break
        
        o_idx = available_oxygens[0]
        used_oxygens.append(o_idx)
        o_pos = atoms.positions[o_idx]
        
        # Find neighboring oxygen atoms
        neighbors = []
        for other_idx in o_indices:
            if other_idx != o_idx:
                dist = atoms.get_distance(o_idx, other_idx, mic=True)
                if dist < MAX_NEIGHBOR_DIST:
                    vec = atoms.get_distance(o_idx, other_idx, vector=True, mic=True)
                    neighbors.append({'idx': other_idx, 'dist': dist, 'vec': vec})
        
        # Determine proton direction
        direction = np.zeros(3)
        if neighbors:
            for n in sorted(neighbors, key=lambda x: x['dist'])[:3]:
                weight = 1.0 / max(n['dist'], 0.1)
                direction -= n['vec'] * weight
            
            if np.linalg.norm(direction) > 1e-6:
                direction = direction / np.linalg.norm(direction)
            else:
                direction = np.array([0, 0, 1])
        else:
            direction = np.array([0, 0, 1])
        
        # Calculate proton position
        h_pos = o_pos + direction * OH_BOND_LENGTH
        
        # Check for validity
        is_valid = True
        min_allowed_dist = 0.8  # Å
        for pos in atoms.positions:
            dist = np.linalg.norm(h_pos - pos)
            if dist < min_allowed_dist:
                is_valid = False
                break
        
        # Apply periodic boundary conditions
        if any(pbc):
            scaled_pos = np.linalg.solve(cell.T, h_pos.T).T
            scaled_pos = scaled_pos % 1.0
            h_pos = cell.T @ scaled_pos
        
        if not is_valid:
            logger.warning(f"Invalid proton position near O atom {o_idx}, trying different direction")
            continue
        
        # Add proton
        atoms.append(Atom('H', position=h_pos))
        oh_dist = atoms.get_distance(-1, o_idx, mic=True)
        
        logger.info(f"Added proton {i+1}/{n_protons}: near O atom {o_idx}, position {h_pos}, OH distance {oh_dist:.3f} Å")
    
    # Calculate proton indices
    proton_indices = list(range(initial_atom_count, len(atoms)))
    
    logger.info(f"Successfully added {len(proton_indices)} protons; final formula: {atoms.get_chemical_formula()}")
    
    # Save structure with protons
    proton_file = os.path.join(output_dir, "structure_with_protons.cif")
    write(proton_file, atoms)
    logger.info(f"Structure with protons saved to {proton_file}")
    
    # Convert back to Pymatgen Structure
    structure = converter.get_structure(atoms)
    
    return structure, proton_indices

def run_single_md(args, model, logger):
    """
    Run a single-temperature MD simulation.
    
    Args:
        args: Command-line arguments
        model: CHGNet model instance
        logger: Logger instance
        
    Returns:
        md_result: Path to the trajectory file or None if simulation fails
    """
    output_dir = Path(args.output_dir)
    create_directories(output_dir)
    
    # Load structure
    structure = load_structure(args.structure, logger)
    if structure is None:
        logger.error("Aborting: Unable to load structure")
        return None
    
    # Convert to ASE atoms for manipulation
    atoms_adaptor = AseAtomsAdaptor()
    atoms = atoms_adaptor.get_atoms(structure)
    initial_atom_count = len(atoms)
    
    # Add protons if requested
    if args.n_protons > 0:
        logger.info(f"Adding {args.n_protons} protons to the structure")
        structure, proton_indices = add_protons(structure, args.n_protons, output_dir, logger)
        logger.info(f"Proton indices: {proton_indices}")
    else:
        proton_indices = []
    
    # Optimize structure with CHGNet
    if not args.skip_opt:
        logger.info("Starting structure optimization...")
        
        # Using StructOptimizer from the reference code
        optimzer = StructOptimizer(model)
        
        try:
            logger.info("Performing structure optimization...")
            # Match API from reference code
            optimization_result = optimzer.relax(
                structure,
                fmax=args.opt_fmax,
                steps=args.opt_steps,
                verbose=True
            )
            
            # Get optimized structure
            if "final_structure" in optimization_result:
                structure = optimization_result["final_structure"]
                logger.info("Structure optimization complete")
            else:
                logger.warning("Optimization did not return a final structure, using original structure")
        except Exception as e:
            logger.error(f"Structure optimization failed: {str(e)}")
            logger.info("Continuing with unoptimized structure")
    else:
        logger.info("Skipping structure optimization as requested")
    
    # Set up MD simulation
    traj_file = output_dir / "trajectories" / f"md_{int(args.temperature)}K.traj"
    log_file = output_dir / "trajectories" / f"md_{int(args.temperature)}K.log"
    logger.info(f"MD trajectory will be saved to: {traj_file}")
    
    # Get atoms from structure for velocity initialization
    atoms = atoms_adaptor.get_atoms(structure)
    
    # Set initial velocities
    logger.info(f"Initializing velocities at {args.temperature}K...")
    MaxwellBoltzmannDistribution(atoms, temperature_K=args.temperature)
    
    # Data collection arrays for enhanced logging
    time_fs = []
    energies = []
    temperatures = []
    
    # Run MD simulation
    try:
        # Using the MolecularDynamics API
        md = MolecularDynamics(
            atoms=atoms,
            ensemble=args.ensemble,
            temperature=args.temperature,
            timestep=args.time_step,
            trajectory=str(traj_file),
            logfile=str(log_file),
            loginterval=args.save_interval,
            use_device=args.device
        )
        
        # Run MD by looping through steps
        start_time = time.time()
        logger.info(f"Starting MD at {args.temperature}K for {args.md_steps} steps...")
        
        for step in range(args.md_steps):
            md.run(1)
            
            # Log detailed information at regular intervals (matching MACE format)
            if step % 100 == 0:
                t_current = step * args.time_step
                curr_energy = md.atoms.get_potential_energy() / len(md.atoms)
                curr_temp = md.atoms.get_temperature()
                
                # Save data for later analysis
                time_fs.append(t_current)
                energies.append(curr_energy)
                temperatures.append(curr_temp)
                
                # Log using the same format as MACE's save_frame function
                logger.info(f"Step {step}: t = {t_current:.1f} fs, E/atom = {curr_energy:.3f} eV, T = {curr_temp:.1f} K")
        
        elapsed_time = (time.time() - start_time) / 60
        logger.info(f"MD simulation completed in {elapsed_time:.2f} minutes")
        
        # Save simulation info (similar to MACE's info file)
        info_file = os.path.join(output_dir, f"md_{int(args.temperature)}K_info.txt")
        with open(info_file, 'w', encoding='utf-8') as f:
            f.write("# MD Simulation Information\n")
            f.write(f"Temperature (K): {args.temperature}\n")
            f.write(f"Time step (fs): {args.time_step}\n")
            f.write(f"Save interval (steps): {args.save_interval}\n")
            f.write(f"Total steps: {args.md_steps}\n")
            f.write(f"Run time (min): {elapsed_time:.2f}\n")
            f.write(f"Number of atoms: {len(md.atoms)}\n")
            if len(temperatures) > 0:
                f.write(f"Average temperature (K): {sum(temperatures)/len(temperatures):.1f}\n")
                f.write(f"Average energy/atom (eV): {sum(energies)/len(energies):.3f}\n")
        
        logger.info(f"MD simulation info saved to {info_file}")
        logger.info(f"MD simulation complete; trajectory saved at: {traj_file}")
        
        return str(traj_file)
    
    except Exception as e:
        logger.error(f"MD simulation failed: {str(e)}")
        return None

def run_temperature_scan(args, model, logger):
    """
    Run MD simulations at multiple temperatures.
    
    Args:
        args: Command-line arguments
        model: CHGNet model instance
        logger: Logger instance
        
    Returns:
        traj_files: List of paths to trajectory files
    """
    temperatures = [int(t) for t in args.temp_range.split(',')]
    logger.info(f"Running temperature scan over: {temperatures}")
    
    output_dir = Path(args.output_dir)
    create_directories(output_dir)
    
    # Load structure
    structure = load_structure(args.structure, logger)
    if structure is None:
        logger.error("Aborting: Unable to load structure")
        return None
    
    # Convert to ASE atoms for manipulation
    atoms_adaptor = AseAtomsAdaptor()
    atoms = atoms_adaptor.get_atoms(structure)
    initial_atom_count = len(atoms)
    
    # Add protons if requested
    if args.n_protons > 0:
        logger.info(f"Adding {args.n_protons} protons to the structure")
        structure, proton_indices = add_protons(structure, args.n_protons, output_dir, logger)
        logger.info(f"Proton indices: {proton_indices}")
    else:
        proton_indices = []
    
    # Optimize structure with CHGNet
    if not args.skip_opt:
        logger.info("Starting structure optimization...")
        
        # Using StructOptimizer from the reference code
        optimzer = StructOptimizer(model)
        
        try:
            logger.info("Performing structure optimization...")
            # Match API from reference code
            optimization_result = optimzer.relax(
                structure,
                fmax=args.opt_fmax,
                steps=args.opt_steps,
                verbose=True
            )
            
            # Get optimized structure
            if "final_structure" in optimization_result:
                structure = optimization_result["final_structure"]
                logger.info("Structure optimization complete")
            else:
                logger.warning("Optimization did not return a final structure, using original structure")
        except Exception as e:
            logger.error(f"Structure optimization failed: {str(e)}")
            logger.info("Continuing with unoptimized structure")
    else:
        logger.info("Skipping structure optimization")
    
    # Run MD at each temperature
    traj_files = []
    for temp in temperatures:
        logger.info(f"\nRunning MD simulation at {temp} K")
        
        # Create copy of structure for this temperature
        curr_structure = structure.copy()
        
        # Get atoms from structure for velocity initialization
        curr_atoms = atoms_adaptor.get_atoms(curr_structure)
        
        # Set initial velocities for this temperature
        logger.info(f"Initializing velocities at {temp}K...")
        MaxwellBoltzmannDistribution(curr_atoms, temperature_K=temp)
        
        # Setup trajectory path
        traj_file = output_dir / "trajectories" / f"md_{int(temp)}K.traj"  
        log_file = output_dir / "trajectories" / f"md_{int(temp)}K.log"
        
        # Data collection arrays for enhanced logging
        time_fs = []
        energies = []
        temperatures_list = []
        
        try:
            # Using the MolecularDynamics API
            md = MolecularDynamics(
                atoms=curr_atoms,
                ensemble=args.ensemble,
                temperature=temp,
                timestep=args.time_step,
                trajectory=str(traj_file),
                logfile=str(log_file),
                loginterval=args.save_interval,
                use_device=args.device
            )
            
            # Run MD by looping through steps
            start_time = time.time()
            logger.info(f"Starting MD at {temp}K for {args.md_steps} steps...")
            
            for step in range(args.md_steps):
                md.run(1)
                
                # Log detailed information at regular intervals (matching MACE format)
                if step % 100 == 0:
                    t_current = step * args.time_step
                    curr_energy = md.atoms.get_potential_energy() / len(md.atoms)
                    curr_temp = md.atoms.get_temperature()
                    
                    # Save data for later analysis
                    time_fs.append(t_current)
                    energies.append(curr_energy)
                    temperatures_list.append(curr_temp)
                    
                    # Log using the same format as MACE's save_frame function
                    logger.info(f"Step {step}: t = {t_current:.1f} fs, E/atom = {curr_energy:.3f} eV, T = {curr_temp:.1f} K")
            
            elapsed_time = (time.time() - start_time) / 60
            logger.info(f"MD simulation at {temp}K completed in {elapsed_time:.2f} minutes")
            
            # Save simulation info (similar to MACE's info file)
            info_file = os.path.join(output_dir, f"md_{int(temp)}K_info.txt")
            with open(info_file, 'w', encoding='utf-8') as f:
                f.write("# MD Simulation Information\n")
                f.write(f"Temperature (K): {temp}\n")
                f.write(f"Time step (fs): {args.time_step}\n")
                f.write(f"Save interval (steps): {args.save_interval}\n")
                f.write(f"Total steps: {args.md_steps}\n")
                f.write(f"Run time (min): {elapsed_time:.2f}\n")
                f.write(f"Number of atoms: {len(md.atoms)}\n")
                if len(temperatures_list) > 0:
                    f.write(f"Average temperature (K): {sum(temperatures_list)/len(temperatures_list):.1f}\n")
                    f.write(f"Average energy/atom (eV): {sum(energies)/len(energies):.3f}\n")
            
            logger.info(f"MD simulation info saved to {info_file}")
            
            traj_files.append(str(traj_file))
            logger.info(f"MD at {temp} K complete; trajectory saved at: {traj_file}")
        
        except Exception as e:
            logger.error(f"MD simulation at {temp}K failed: {str(e)}")
    
    # Save temperature scan info
    if traj_files:
        scan_info_file = os.path.join(output_dir, "temperature_scan_info.txt")
        with open(scan_info_file, 'w') as f:
            f.write(f"# Temperature Scan MD Simulation Information\n")
            f.write(f"Structure file: {args.structure}\n") 
            f.write(f"Temperature range (K): {temperatures}\n")
            f.write(f"Steps per temperature: {args.md_steps}\n")
            f.write(f"Generated trajectory files:\n")
            for i, traj in enumerate(traj_files):
                f.write(f"{temperatures[i]}K: {traj}\n")
        logger.info(f"Temperature scan information saved to {scan_info_file}")
    
    return traj_files

def load_chgnet_model(model_path, device, logger):
    """
    Load CHGNet model from file or use pretrained.
    
    Args:
        model_path: Path to model weights (empty string or None means use pretrained)
        device: Device to load model on ('cuda' or 'cpu')
        logger: Logger instance
        
    Returns:
        model: CHGNet model
    """
    if model_path and os.path.exists(model_path):
        logger.info(f"Loading CHGNet model from {model_path}")
        # Load from state_dict as shown in reference code
        model = CHGNet()
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        logger.info("Using pretrained CHGNet model")
        model = CHGNet.load()
    
    # Move model to specified device
    model.to(device)
    logger.info(f"Model moved to {device}")
    
    return model

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='MD Simulation using CHGNet v0.3.0')
    
    # Path parameters
    parser.add_argument('--structure', type=str, default='structure/bzy.cif',
                       help='Path to structure file')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to the CHGNet model file (use pretrained if not specified)')
    parser.add_argument('--output_dir', type=str, default='./chgnet_md',
                       help='Output directory')
    
    # MD parameters
    parser.add_argument('--ensemble', type=str, default='nvt',
                      choices=['nve', 'nvt', 'npt'],
                      help='Ensemble type for MD')
    parser.add_argument('--temperature', '-T', type=int, default=400,
                       help='Simulation temperature (K)')
    parser.add_argument('--md_steps', '-t', type=int, default=1000,
                       help='Number of MD simulation steps')
    parser.add_argument('--time_step', type=float, default=0.5,
                       help='Time step (fs)')
    parser.add_argument('--save_interval', '-s', type=int, default=10,
                       help='Trajectory save interval (steps)')
    parser.add_argument('--temperature_scan', action='store_true',
                       help='Run simulations at multiple temperatures')
    parser.add_argument('--temp_range', type=str, default='600,700,800,900,1000',
                       help='Comma-separated temperatures (K) for scan')
    parser.add_argument('--n_protons', '-n', type=int, default=0,
                       help='Number of protons to add')
    
    # Optimization parameters
    parser.add_argument('--skip_opt', action='store_true',
                       help='Skip structure optimization')
    parser.add_argument('--opt_method', type=str, default='FIRE',
                       choices=['FIRE', 'BFGS'],
                       help='Optimization method')
    parser.add_argument('--opt_steps', type=int, default=100,
                       help='Maximum optimization steps')
    parser.add_argument('--opt_fmax', type=float, default=0.1,
                       help='Force convergence threshold (eV/Å)')
    
    # Hardware parameters
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cpu', 'cuda'],
                       help='Computation device')
    
    # Other parameters
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    return parser.parse_args()

def main():
    """Main function to perform MD simulation."""
    # Parse arguments
    args = parse_args()
    
    # Prepare output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    logger = setup_logging(output_dir, 'chgnet_md')
    
    # Log the configuration
    logger.info(f"MD simulation configuration: {args}")
    
    # Set random seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # Load CHGNet model
    try:
        model = load_chgnet_model(args.model, args.device, logger)
        
        # Run simulation
        if args.temperature_scan:
            run_temperature_scan(args, model, logger)
        else:
            run_single_md(args, model, logger)
        
        logger.info("All simulations complete.")
    except Exception as e:
        logger.error(f"Error during simulation: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return 1
    
    return 0

if __name__ == "__main__":
    main()