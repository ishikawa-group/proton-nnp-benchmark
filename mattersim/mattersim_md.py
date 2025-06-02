import os
import pickle as pkl
import random
import time
import numpy as np
import torch
from pathlib import Path
import argparse
from ase.units import GPa, fs
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
from ase.optimize import FIRE, BFGS
from ase.constraints import FixAtoms
from ase import Atom
from ase.io.trajectory import Trajectory

from mattersim.forcefield import MatterSimCalculator
from mattersim.forcefield.potential import Potential

# Import logging utility
from utils import setup_logging


def create_directories(output_dir):
    """
    Create necessary directories for the MD simulation process.

    Args:
        output_dir (str): Directory where output files will be saved.

    Returns:
        None
    """

    for directory in [output_dir, f"{output_dir}/trajectories"]:
        os.makedirs(directory, exist_ok=True)


def load_structure(structure_path, logger):
    """Load structure from file"""
    if not os.path.exists(structure_path):
        logger.error(f"Structure file does not exist: {structure_path}")
        return None

    logger.info(f"Loading structure file: {structure_path}")
    if structure_path.endswith(".pkl"):
        with open(structure_path, "rb") as f:
            atoms = pkl.load(f)[0]
    else:
        atoms = read(structure_path)

    logger.info(f"Structure contains {len(atoms)} atoms, formula: {atoms.get_chemical_formula()}")
    atoms.set_pbc(True)
    return atoms


def add_protons(atoms, n_protons, output_dir, logger):
    """
    Add protons to the structure near oxygen atoms

    Args:
        atoms (ase.Atoms): The atomic structure to modify.
        n_protons (int): Number of protons to add.
        output_dir (str): Directory to save the modified structure.
        logger (logging.Logger): Logger for output messages.

    Returns:
        atoms (ase.Atoms): Modified atomic structure with added protons.
    """

    OH_BOND_LENGTH = 0.95  # Å
    MAX_NEIGHBOR_DIST = 3.0  # Å

    # Find all oxygen atom indices
    o_indices = [i for i, symbol in enumerate(atoms.get_chemical_symbols()) if symbol == 'O']

    if len(o_indices) < n_protons:
        logger.warning(f"Number of protons ({n_protons}) exceeds number of oxygen atoms ({len(o_indices)})")
        n_protons = len(o_indices)

    # Select dispersed oxygen atoms
    selected_o_indices = []
    for _ in range(min(n_protons * 3, len(o_indices))):
        idx = np.random.choice([i for i in o_indices if i not in selected_o_indices])
        selected_o_indices.append(idx)

    # Cluster selection to pick the most dispersed ones
    if len(selected_o_indices) > n_protons:
        positions = atoms.get_positions()
        final_indices = [selected_o_indices[0]]
        for _ in range(n_protons - 1):
            if len(final_indices) >= n_protons:
                break
            max_min_dist = 0
            best_idx = None
            for idx in selected_o_indices:
                if idx in final_indices:
                    continue
                min_dist = float('inf')
                for selected_idx in final_indices:
                    dist = np.linalg.norm(positions[idx] - positions[selected_idx])
                    min_dist = min(min_dist, dist)
                if min_dist > max_min_dist:
                    max_min_dist = min_dist
                    best_idx = idx
            if best_idx is not None:
                final_indices.append(best_idx)
        selected_o_indices = final_indices[:n_protons]
    else:
        selected_o_indices = selected_o_indices[:n_protons]

    used_oxygens = []
    cell = atoms.get_cell()
    pbc = atoms.get_pbc()
    added_proton_indices = []

    for i in range(n_protons):
        if i < len(selected_o_indices):
            o_idx = selected_o_indices[i]
        else:
            available_oxygens = [idx for idx in o_indices if idx not in used_oxygens]
            if not available_oxygens:
                logger.warning(f"No more available oxygen atoms, only added {i} protons")
                break
            o_idx = np.random.choice(available_oxygens)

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

        direction = np.zeros(3)
        if neighbors:
            for n in sorted(neighbors, key=lambda x: x['dist'])[:2]:
                weight = 1.0 / max(n['dist'], 0.1)
                direction -= n['vec'] * weight
            if np.linalg.norm(direction) > 1e-6:
                direction = direction / np.linalg.norm(direction)
            else:
                direction = np.random.rand(3) - 0.5
                direction = direction / np.linalg.norm(direction)
        else:
            direction = np.random.rand(3) - 0.5
            direction = direction / np.linalg.norm(direction)

        h_pos = o_pos + direction * OH_BOND_LENGTH

        # Ensure the position is valid
        is_valid = True
        min_allowed_dist = 0.7  # Å
        for pos in atoms.positions:
            dist = np.linalg.norm(h_pos - pos)
            if dist < min_allowed_dist:
                is_valid = False
                break

        # Apply periodic boundary conditions if needed
        if any(pbc):
            scaled_pos = np.linalg.solve(cell.T, h_pos.T).T
            scaled_pos = scaled_pos % 1.0
            h_pos = cell.T @ scaled_pos

        # Try different positions if the current one is invalid
        if not is_valid:
            attempts = 0
            while not is_valid and attempts < 10:
                perturb = (np.random.rand(3) - 0.5) * 0.1
                new_direction = direction + perturb
                new_direction = new_direction / np.linalg.norm(new_direction)
                h_pos = o_pos + new_direction * OH_BOND_LENGTH
                is_valid = True
                for pos in atoms.positions:
                    dist = np.linalg.norm(h_pos - pos)
                    if dist < min_allowed_dist:
                        is_valid = False
                        break
                attempts += 1

            if not is_valid:
                logger.warning(f"Proton position near oxygen {o_idx} is still invalid, skipping")
                continue

        # Add the proton
        atoms.append(Atom('H', position=h_pos))
        added_proton_indices.append(len(atoms) - 1)
        oh_dist = atoms.get_distance(-1, o_idx, mic=True)

        logger.info(f"Added proton {i+1}/{n_protons}: near O atom {o_idx}, OH distance {oh_dist:.3f} Å")

    logger.info(f"Successfully added {len(added_proton_indices)} protons")
    logger.info(f"Final formula: {atoms.get_chemical_formula()}")
    logger.info(f"Proton indices: {added_proton_indices}")

    # Save structure with protons
    proton_file = os.path.join(output_dir, "structure_with_protons.cif")
    write(proton_file, atoms)
    logger.info(f"Structure with protons saved to {proton_file}")

    return atoms, added_proton_indices


def save_proton_indices(proton_indices, output_dir, logger):
    """
    Save proton indices to file for later analysis

    Args:
        proton_indices (list): List of indices where protons were added.
        output_dir (str): Directory to save the indices file.
        logger (logging.Logger): Logger for output messages.

    Returns:
        str: Path to the saved indices file, or None if no protons were added.    
    """

    if proton_indices:
        indices_file = os.path.join(output_dir, "proton_indices.txt")
        indices_str = ",".join(map(str, proton_indices))
        with open(indices_file, 'w') as f:
            f.write(indices_str)
        logger.info(f"Proton indices saved to {indices_file}: {indices_str}")
        return indices_file
    return None


def setup_calculator(potential, device="cuda", logger=None):
    """
    Set up MattersimCalculator for interatomic potential

    Args:
        potential (MatterSimCalculator): The potential model to use.
        device (str): Device to run the calculator on ('cpu' or 'cuda').
        logger (logging.Logger): Logger for output messages.

    Returns:
        MatterSimCalculator: Configured calculator instance.
    """

    if logger:
        logger.info(f"Setting up MattersimCalculator on {device}")

    calculator = MatterSimCalculator.from_potential(
        potential=potential,
        args_dict={}
    )

    return calculator


def optimize_structure(atoms, potential, device, output_dir, fmax=0.1, steps=300, method='FIRE', logger=None):
    """
    Optimize atomic structure

    Args:
        atoms (ase.Atoms): The atomic structure to optimize.
        potential (MatterSimCalculator): The potential model to use.
        device (str): Device to run the calculator on ('cpu' or 'cuda').
        output_dir (str): Directory to save the optimized structure.
        fmax (float): Force convergence threshold (eV/Å).
        steps (int): Maximum optimization steps.
        method (str): Optimization method ('FIRE' or 'BFGS').
        logger (logging.Logger): Logger for output messages.

    Returns:
        atoms (ase.Atoms): Optimized atomic structure.
    """

    if logger:
        logger.info("Starting structure optimization...")

    atoms = atoms.copy()
    atoms.calc = setup_calculator(potential, device, logger)

    traj_file = os.path.join(output_dir, "optimization.traj")
    if method.upper() == 'FIRE':
        dyn = FIRE(atoms, logfile='-', trajectory=traj_file)
        if logger:
            logger.info(f"Using FIRE optimizer, fmax = {fmax} eV/Å, max steps = {steps}")
    else:
        dyn = BFGS(atoms, logfile='-', trajectory=traj_file)
        if logger:
            logger.info(f"Using BFGS optimizer, fmax = {fmax} eV/Å, max steps = {steps}")

    dyn.run(fmax=fmax, steps=steps)

    if logger:
        final_energy = atoms.get_potential_energy()
        final_forces = np.linalg.norm(atoms.get_forces(), axis=1)
        max_force = np.max(final_forces)
        logger.info(f"Optimization complete: final energy = {final_energy:.2f} eV, max force = {max_force:.2f} eV/Å")

    opt_file = os.path.join(output_dir, "optimized_structure.cif")
    write(opt_file, atoms)
    if logger:
        logger.info(f"Optimized structure saved to {opt_file}")

    return atoms


def get_trajectory_paths(output_dir, temp):
    """
    Return trajectory file paths for a given temperature.

    Args:
        output_dir (str): Directory where trajectories will be saved.
        temp (int): Temperature in Kelvin.

    Returns:
        tuple: Paths for XYZ and TRAJ files.
    """

    xyz_path = os.path.join(output_dir, "trajectories", f"md_{int(temp)}K.xyz")
    traj_path = os.path.join(output_dir, "trajectories", f"md_{int(temp)}K.traj")
    return xyz_path, traj_path


def run_md_simulation(atoms, potential, device, output_file, temp, time_step=1.0,
                      save_interval=10, total_steps=10000, friction=0.01,
                      initial_temp_factor=0.8, logger=None):
    """
    Run an MD simulation using Langevin dynamics.

    Args:
        atoms (ase.Atoms): The atomic structure to simulate.
        potential (MatterSimCalculator): The potential model to use.
        device (str): Device to run the calculator on ('cpu' or 'cuda').
        output_file (str): Base filename for output trajectory files.
        temp (float): Simulation temperature in Kelvin.
        time_step (float): Time step for the simulation in femtoseconds.
        save_interval (int): Interval for saving trajectory frames (in steps).
        total_steps (int): Total number of MD steps to run.
        friction (float): Friction coefficient for Langevin dynamics.
        initial_temp_factor (float): Factor to scale the initial temperature.
        logger (logging.Logger): Logger for output messages.

    Returns:
        tuple: Paths to the saved XYZ and TRAJ files, or None if an error occurs.
    """

    if temp <= 0 or time_step <= 0 or save_interval <= 0:
        if logger:
            logger.error(f"Invalid MD parameters: temp={temp}K, time_step={time_step}fs, save_interval={save_interval}")
        return None

    atoms = atoms.copy()
    atoms.calc = setup_calculator(potential, device, logger)

    # Create output paths for XYZ and TRAJ formats
    base_filename, ext = os.path.splitext(output_file)
    xyz_file = output_file
    traj_file = f"{base_filename}.traj"

    # Initialize velocities
    np.random.seed(42)
    MaxwellBoltzmannDistribution(atoms, temperature_K=temp * initial_temp_factor)
    Stationary(atoms)
    ZeroRotation(atoms)
    if logger:
        logger.info(f"Initialized temperature to {temp * initial_temp_factor:.1f} K")

    # Setup MD
    dyn = Langevin(atoms, time_step * fs, temperature_K=temp, friction=friction)
    if logger:
        logger.info(f"MD setup: Temperature = {temp} K, Time Step = {time_step} fs, Friction = {friction}")

    # Prepare output files
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    for file_path in [xyz_file, traj_file]:
        if os.path.exists(file_path):
            os.remove(file_path)

    # Data collection
    time_fs = []
    energies = []
    temperatures = []

    # Setup trajectory writer for TRAJ format
    trajectory = Trajectory(traj_file, 'w', atoms)

    def save_frame():
        # Save XYZ format
        dyn.atoms.write(xyz_file, append=True, format='xyz')
        # Save TRAJ format
        trajectory.write(dyn.atoms)

        t_current = dyn.get_time() / fs
        time_fs.append(t_current)
        energies.append(dyn.atoms.get_potential_energy() / len(dyn.atoms))
        temperatures.append(dyn.atoms.get_temperature())

        current_step = dyn.get_number_of_steps()
        if logger and current_step % (save_interval * 10) == 0:
            progress = current_step / total_steps * 100
            logger.info(f"Progress: {progress:.1f}% ({current_step}/{total_steps} steps)")
            logger.info(f"t = {t_current:.1f} fs, E/atom = {energies[-1]:.3f} eV, T = {temperatures[-1]:.1f} K")

    dyn.attach(save_frame, interval=save_interval)

    # Run MD
    t0 = time.time()
    if logger:
        logger.info(f"Starting MD at {temp}K for {total_steps} steps...")

    dyn.run(total_steps)
    trajectory.close()

    t_elapsed = (time.time() - t0) / 60
    if logger:
        logger.info(f"MD simulation finished in {t_elapsed:.2f} minutes")

    # Save simulation info
    info_file = f"{base_filename}_info.txt"
    with open(info_file, 'w', encoding='utf-8') as f:
        f.write("# MD Simulation Information\n")
        f.write(f"Temperature (K): {temp}\n")
        f.write(f"Time step (fs): {time_step}\n")
        f.write(f"Save interval (steps): {save_interval}\n")
        f.write(f"Total steps: {total_steps}\n")
        f.write(f"Run time (min): {t_elapsed:.2f}\n")
        f.write(f"Number of atoms: {len(dyn.atoms)}\n")
        f.write(f"XYZ trajectory: {xyz_file}\n")
        f.write(f"TRAJ trajectory: {traj_file}\n")
        for symbol in set(atoms.get_chemical_symbols()):
            f.write(f"{symbol} atoms: {atoms.get_chemical_symbols().count(symbol)}\n")

    if logger:
        logger.info(f"MD simulation info saved to {info_file}")
        logger.info(f"Trajectories saved: {xyz_file}, {traj_file}")

    return (xyz_file, traj_file)


def run_single_md(args, potential, logger):
    """Run a single-temperature MD simulation."""
    create_directories(args.output_dir)

    # Load structure
    atoms = load_structure(args.structure, logger)
    if atoms is None:
        logger.error("Aborting: Unable to load structure")
        return None

    # Add protons if requested
    proton_indices = []
    if args.n_protons > 0:
        logger.info(f"Adding {args.n_protons} protons to the structure")
        atoms, proton_indices = add_protons(atoms, args.n_protons, args.output_dir, logger)

        # Save proton indices
        save_proton_indices(proton_indices, args.output_dir, logger)

        if len(proton_indices) > 0 and not args.skip_opt:
            logger.info("Pre-optimizing proton positions...")
            constraint = FixAtoms(indices=[i for i in range(len(atoms)) if i not in proton_indices])
            atoms.set_constraint(constraint)

            atoms.calc = setup_calculator(potential, args.device, logger)
            dyn = FIRE(atoms, logfile='-')
            dyn.run(fmax=0.5, steps=50)
            logger.info("Proton pre-optimization complete")
            atoms.set_constraint()

    # Optimize structure if requested
    if not args.skip_opt:
        logger.info("Starting structure optimization...")
        atoms = optimize_structure(atoms, potential, args.device, args.output_dir,
                                   fmax=args.opt_fmax, steps=args.opt_steps,
                                   method=args.opt_method, logger=logger)
    else:
        logger.info("Skipping structure optimization")

    # Run MD simulation
    xyz_file, traj_file = get_trajectory_paths(args.output_dir, args.temperature)
    logger.info(f"MD trajectories will be saved to: {xyz_file} and {traj_file}")

    md_result = run_md_simulation(atoms, potential, args.device, xyz_file, args.temperature,
                                  time_step=args.time_step, save_interval=args.save_interval,
                                  total_steps=args.md_steps, friction=0.01,
                                  initial_temp_factor=0.8, logger=logger)

    if md_result:
        xyz_path, traj_path = md_result
        logger.info(f"MD simulation complete; trajectories saved at: {xyz_path} and {traj_path}")
    else:
        logger.error("MD simulation failed")

    return md_result


def run_temperature_scan(args, potential, logger):
    """
    Run MD simulations at multiple temperatures.

    Args:
        args (argparse.Namespace): Parsed command line arguments.
        potential (MatterSimCalculator): The potential model to use.
        logger (logging.Logger): Logger for output messages.

    Returns:
        list: List of tuples containing paths to the saved XYZ and TRAJ files for each temperature.
    """

    temperatures = [int(t) for t in args.temp_range.split(',')]
    logger.info(f"Running temperature scan over: {temperatures}")

    create_directories(args.output_dir)

    # Load structure
    atoms = load_structure(args.structure, logger)
    if atoms is None:
        logger.error("Aborting: Unable to load structure")
        return None

    # Add protons if requested
    proton_indices = []
    if args.n_protons > 0:
        logger.info(f"Adding {args.n_protons} protons to the structure")
        atoms, proton_indices = add_protons(atoms, args.n_protons, args.output_dir, logger)

        # Save proton indices - 这是关键修复！
        save_proton_indices(proton_indices, args.output_dir, logger)

        if len(proton_indices) > 0 and not args.skip_opt:
            logger.info("Pre-optimizing proton positions...")
            constraint = FixAtoms(indices=[i for i in range(len(atoms)) if i not in proton_indices])
            atoms.set_constraint(constraint)

            atoms.calc = setup_calculator(potential, args.device, logger)
            dyn = FIRE(atoms, logfile='-')
            dyn.run(fmax=0.5, steps=50)
            logger.info("Proton pre-optimization complete")
            atoms.set_constraint()

    # Optimize structure if requested
    if not args.skip_opt:
        logger.info("Starting structure optimization...")
        atoms = optimize_structure(atoms, potential, args.device, args.output_dir,
                                   fmax=args.opt_fmax, steps=args.opt_steps,
                                   method=args.opt_method, logger=logger)
    else:
        logger.info("Skipping structure optimization")

    # Run MD at each temperature
    result_files = []
    for temp in temperatures:
        logger.info(f"\nRunning MD simulation at {temp} K")
        xyz_file, traj_file = get_trajectory_paths(args.output_dir, temp)

        md_result = run_md_simulation(atoms.copy(), potential, args.device, xyz_file, temp,
                                      time_step=args.time_step, save_interval=args.save_interval,
                                      total_steps=args.md_steps, friction=0.01,
                                      initial_temp_factor=0.8, logger=logger)

        if md_result:
            result_files.append(md_result)
            xyz_path, traj_path = md_result
            logger.info(f"MD at {temp} K complete; trajectories saved at: {xyz_path} and {traj_path}")

    # Save temperature scan info
    scan_info_file = os.path.join(args.output_dir, "temperature_scan_info.txt")
    with open(scan_info_file, 'w') as f:
        f.write(f"# Temperature Scan MD Simulation Information\n")
        f.write(f"Structure file: {args.structure}\n")
        f.write(f"Temperature range (K): {temperatures}\n")
        f.write(f"Steps per temperature: {args.md_steps}\n")
        if proton_indices:
            f.write(f"Proton indices: {proton_indices}\n")
        f.write(f"Generated trajectory files:\n")
        for i, traj_tuple in enumerate(result_files):
            if traj_tuple:
                xyz_path, traj_path = traj_tuple
                f.write(f"{temperatures[i]}K: XYZ={xyz_path}, TRAJ={traj_path}\n")
    logger.info(f"Temperature scan information saved to {scan_info_file}")

    return result_files


def parse_args():
    """
    Parse command line arguments

    Args:
        None

    Returns:
        argparse.Namespace: Parsed command line arguments.
    """

    parser = argparse.ArgumentParser(description='MD Simulation using MattersimCalculator')

    # Path parameters
    parser.add_argument('--structure', type=str, default='structure/bzy.cif',
                        help='Path to structure file')
    parser.add_argument('--model', type=str, default='mattersim-v1.0.0-1m',
                        help='Path or name of the Mattersim model')
    parser.add_argument('--output_dir', type=str, default='./mattersim_md',
                        help='Output directory')

    # MD parameters
    parser.add_argument('--temperature', '-T', type=int, default=400,
                        help='Simulation temperature (K)')
    parser.add_argument('--md_steps', '-t', type=int, default=10000,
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
    parser.add_argument('--opt_steps', type=int, default=300,
                        help='Maximum optimization steps')
    parser.add_argument('--opt_fmax', type=float, default=0.1,
                        help='Force convergence threshold (eV/Å)')

    # Hardware parameters
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cpu', 'cuda'],
                        help='Computation device')
    parser.add_argument('--cuda_device', type=int, default=0,
                        help='CUDA device index')

    # Other parameters
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')

    return parser.parse_args()


def main():
    """
    Main function to perform MD simulation.
    """

    # Parse arguments
    args = parse_args()

    # Prepare output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Setup logging
    logger = setup_logging(output_dir, 'mattersim_md')

    # Log the configuration
    logger.info(f"MD simulation configuration: {args}")

    # Set device
    device = f"cuda:{args.cuda_device}" if args.device == "cuda" else "cpu"

    # Set random seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Load potential model
    logger.info(f"Loading Mattersim potential from: {args.model}")
    try:
        potential = Potential.from_checkpoint(
            load_path=args.model,
            load_training_state=False,
        )

        # Move model to the specified device
        if args.device == "cuda":
            potential.model = potential.model.to(device)
            logger.info(f"Moved model to {device}")

        # Run simulation
        if args.temperature_scan:
            run_temperature_scan(args, potential, logger)
        else:
            run_single_md(args, potential, logger)

        logger.info("All simulations complete.")

    except Exception as e:
        logger.error(f"Error loading or running the model: {str(e)}")
        logger.error("Try using a different model path or check if the model is accessible")
        return


if __name__ == "__main__":
    main()
