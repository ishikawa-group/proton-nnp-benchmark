import os
import sys
import time
import argparse
import numpy as np
from pathlib import Path

from ase.io import read, write
from ase import units, Atom
from ase.optimize import FIRE, BFGS
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
from ase.constraints import FixAtoms
from ase.io.trajectory import Trajectory

# Import the MACE calculator
from mace.calculators import MACECalculator

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.utils import setup_logging



def create_directories(output_dir):
    """
    Create necessary directories for the MD simulation process.

    Args:
        output_dir: The base output directory where all subdirectories will be created.

    Returns:
        None
    """

    for directory in [output_dir, f"{output_dir}/trajectories"]:
        os.makedirs(directory, exist_ok=True)


def load_structure(structure_file, logger):
    """
    Load a CIF structure file and perform basic validation.
    Saves the initial structure to the output directory.

    Args:
        structure_file: Path to the structure file
        logger: Logger instance

    Returns:
        atoms: ASE Atoms object or None if loading fails
    """

    if not os.path.exists(structure_file):
        logger.error(f"Structure file does not exist: {structure_file}")
        return None

    logger.info(f"Loading structure file: {structure_file}")
    atoms = read(structure_file)

    # Basic validation
    symbols = atoms.get_chemical_symbols()
    if symbols.count('H') == 0:
        logger.warning("No hydrogen atoms found in the structure – please verify your structure")

    logger.info(f"Structure contains {len(atoms)} atoms; formula: {atoms.get_chemical_formula()}")
    atoms.set_pbc(True)

    return atoms


def add_protons(atoms, n_protons, output_dir, logger):
    """
    Add protons near oxygen atoms.

    Args:
        atoms: ASE Atoms object
        n_protons: Number of protons to add
        output_dir: Output directory path
        logger: Logger instance

    Returns:
        atoms: Modified ASE Atoms object
        proton_indices: List of indices of added protons
    """

    OH_BOND_LENGTH = 0.95  # Å
    MAX_NEIGHBOR_DIST = 3.0  # Å

    # Store initial atom count to calculate proton indices
    initial_atom_count = len(atoms)

    o_indices = [i for i, sym in enumerate(atoms.get_chemical_symbols()) if sym == 'O']
    if len(o_indices) < n_protons:
        logger.warning(
            f"Requested {n_protons} protons but only {len(o_indices)} oxygen atoms are available; adjusting.")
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
        while len(final_indices) < n_protons:
            best_idx = None
            max_min_dist = 0
            for idx in selected_o_indices:
                if idx in final_indices:
                    continue
                min_dist = min([np.linalg.norm(positions[idx] - positions[s]) for s in final_indices])
                if min_dist > max_min_dist:
                    max_min_dist = min_dist
                    best_idx = idx
            if best_idx is None:
                break
            final_indices.append(best_idx)
        selected_o_indices = final_indices.copy()
    else:
        selected_o_indices = selected_o_indices[:n_protons]

    used_oxygens = []
    cell = atoms.get_cell()
    pbc = atoms.get_pbc()
    proton_indices = []

    for i in range(n_protons):
        if i < len(selected_o_indices):
            o_idx = selected_o_indices[i]
        else:
            available = [idx for idx in o_indices if idx not in used_oxygens]
            if not available:
                logger.warning(f"No more oxygen atoms available; added {i} protons only")
                break
            o_idx = np.random.choice(available)
        used_oxygens.append(o_idx)
        o_pos = atoms.positions[o_idx]

        # Determine a proton direction using neighboring oxygen atoms
        neighbors = []
        for other in o_indices:
            if other != o_idx:
                d = atoms.get_distance(o_idx, other, mic=True)
                if d < MAX_NEIGHBOR_DIST:
                    vec = atoms.get_distance(o_idx, other, vector=True, mic=True)
                    neighbors.append({'idx': other, 'dist': d, 'vec': vec})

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
        is_valid = all(np.linalg.norm(h_pos - pos) >= 0.7 for pos in atoms.positions)
        if any(pbc):
            scaled = np.linalg.solve(cell.T, h_pos.T).T % 1.0
            h_pos = cell.T @ scaled

        if not is_valid:
            attempts = 0
            while not is_valid and attempts < 10:
                perturb = (np.random.rand(3) - 0.5) * 0.1
                new_direction = direction + perturb
                new_direction /= np.linalg.norm(new_direction)
                h_pos = o_pos + new_direction * OH_BOND_LENGTH
                is_valid = all(np.linalg.norm(h_pos - pos) >= 0.7 for pos in atoms.positions)
                attempts += 1
            if not is_valid:
                logger.warning(f"Proton near O atom {o_idx} remains invalid after attempts; skipping.")
                continue

        atoms.append(Atom('H', position=h_pos))
        proton_indices.append(len(atoms) - 1)
        oh_d = atoms.get_distance(-1, o_idx, mic=True)
        logger.info(f"Added proton {i+1}/{n_protons}: near O atom {o_idx}, position {h_pos}, OH distance {oh_d:.3f} Å")

    logger.info(f"Successfully added {len(proton_indices)} protons; final formula: {atoms.get_chemical_formula()}")
    logger.info(f"Proton indices: {proton_indices}")

    # Save structure with protons
    proton_file = os.path.join(output_dir, "structure_with_protons.cif")
    write(proton_file, atoms)
    logger.info(f"Structure with protons saved to {proton_file}")

    return atoms, proton_indices


def save_proton_indices(proton_indices, output_dir, logger):
    """
    Save proton indices to file for later analysis

    Args:
        proton_indices: List of indices of added protons
        output_dir: Output directory path
        logger: Logger instance

    Returns:
        None
    """

    if proton_indices:
        indices_file = os.path.join(output_dir, "proton_indices.txt")
        indices_str = " ".join(map(str, proton_indices))
        with open(indices_file, 'w') as f:
            f.write(indices_str)
        logger.info(f"Proton indices saved to {indices_file}: {indices_str}")


def setup_calculator(potential, device='cuda', logger=None):
    """
    Initialize the MACE calculator using the model file provided.
    Tries to use CUDA first; if not available, falls back to CPU.

    Args:
        potential: Path to the model file
        device: Computation device ('cuda' or 'cpu')
        logger: Logger instance

    Returns:
        calc: Initialized MACE calculator or None if loading fails
    """

    if not os.path.exists(potential):
        if logger:
            logger.error(f"Model file does not exist: {potential}")
        return None

    if logger:
        logger.info(f"Loading MACE model: {potential}")

    if device == 'cuda':
        try:
            calc = MACECalculator(model_paths=[potential], device=device)
            if logger:
                logger.info("Using CUDA for calculation")
        except RuntimeError:
            if logger:
                logger.warning("CUDA not available, switching to CPU")
            calc = MACECalculator(model_paths=[potential], device='cpu', default_dtype="float32")
    else:
        calc = MACECalculator(model_paths=[potential], device='cpu', default_dtype="float32")
        if logger:
            logger.info("Using CPU for calculation")

    return calc


def pre_relax_structure(atoms, potential, device, output_dir, pre_opt_steps=50, logger=None):
    """
    Perform a full-system pre-relaxation to alleviate high local stresses.

    Args:
        atoms: ASE Atoms object
        potential: Path to the model file
        device: Computation device ('cuda' or 'cpu')
        output_dir: Output directory path
        pre_opt_steps: Maximum optimization steps
        logger: Logger instance

    Returns:
        atoms_copy: Relaxed ASE Atoms object
    """

    if logger:
        logger.info("Performing full system pre-relaxation to smooth high stress regions...")

    atoms_copy = atoms.copy()
    atoms_copy.calc = setup_calculator(potential, device, logger)

    traj_file = os.path.join(output_dir, "pre_relaxation.traj")
    dyn = FIRE(atoms_copy, logfile='-', trajectory=traj_file)
    dyn.run(fmax=0.5, steps=pre_opt_steps)

    initial_file = os.path.join(output_dir, "initial_structure.cif")
    write(initial_file, atoms_copy)
    if logger:
        logger.info(f"Pre-relaxed structure saved to {initial_file}")

    return atoms_copy


def optimize_structure(atoms, potential, device, output_dir, fmax=0.1, steps=300, method='FIRE', logger=None):
    """
    Directly optimize atomic structure in a simple, straightforward way.

    Args:
        atoms: ASE Atoms object
        potential: Path to the model file
        device: Computation device ('cuda' or 'cpu')
        output_dir: Output directory path
        fmax: Force convergence threshold (eV/Å)
        steps: Maximum optimization steps
        method: Optimization method ('FIRE' or 'BFGS')
        logger: Logger instance

    Returns:
        atoms: Optimized ASE Atoms object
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

    # Run optimization
    dyn.run(fmax=fmax, steps=steps)

    # Log results
    if logger:
        final_energy = atoms.get_potential_energy()
        final_forces = np.linalg.norm(atoms.get_forces(), axis=1)
        max_force = np.max(final_forces)
        logger.info(f"Optimization complete: final energy = {final_energy:.2f} eV, max force = {max_force:.2f} eV/Å")

    # Save optimized structure
    opt_file = os.path.join(output_dir, "optimized_structure.cif")
    write(opt_file, atoms)
    if logger:
        logger.info(f"Optimized structure saved to {opt_file}")

    return atoms


def get_trajectory_paths(output_dir, temp):
    """
    Return trajectory file paths for a given temperature.

    Args:
        output_dir: Output directory path
        temp: Simulation temperature (K)

    Returns:
        Tuple of (xyz_path, traj_path) for the MD simulation
    """

    xyz_path = os.path.join(output_dir, "trajectories", f"md_{int(temp)}K.xyz")
    traj_path = os.path.join(output_dir, "trajectories", f"md_{int(temp)}K.traj")
    return xyz_path, traj_path


def run_md_simulation(atoms, potential, device, output_files, temp, time_step=1.0,
                      save_interval=10, total_steps=10000, friction=0.01,
                      initial_temp_factor=0.8, logger=None):
    """
    Run an MD simulation using Langevin dynamics.

    Args:
        atoms: ASE Atoms object
        potential: Path to the model file
        device: Computation device ('cuda' or 'cpu')
        output_files: Tuple of (xyz_file, traj_file) paths
        temp: Simulation temperature (K)
        time_step: MD time step (fs)
        save_interval: Steps between trajectory saves
        total_steps: Total number of MD steps
        friction: Langevin friction coefficient
        initial_temp_factor: Initial temperature scaling factor
        logger: Logger instance

    Returns:
        output_files: Tuple of paths to the saved trajectories or None if simulation fails
    """

    xyz_file, traj_file = output_files

    if temp <= 0 or time_step <= 0 or save_interval <= 0:
        if logger:
            logger.error(f"Invalid MD parameters: temp={temp}K, time_step={time_step}fs, save_interval={save_interval}")
        return None

    atoms = atoms.copy()
    atoms.calc = setup_calculator(potential, device, logger)

    # Initialize velocities
    np.random.seed(701)
    MaxwellBoltzmannDistribution(atoms, temperature_K=temp * initial_temp_factor)
    Stationary(atoms)
    ZeroRotation(atoms)
    if logger:
        logger.info(
            f"Initialized temperature to {temp * initial_temp_factor:.1f} K (i.e. {initial_temp_factor * 100:.0f}%)")

    # Setup MD
    dyn = Langevin(atoms, time_step * units.fs, temperature_K=temp, friction=friction)
    if logger:
        logger.info(f"MD setup: Temperature = {temp} K, Time Step = {time_step} fs, Friction = {friction}")

    # Prepare output files
    os.makedirs(os.path.dirname(xyz_file), exist_ok=True)
    for file_path in [xyz_file, traj_file]:
        if os.path.exists(file_path):
            os.remove(file_path)
            if logger:
                logger.info(f"Existing trajectory file removed: {file_path}")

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

        t_current = dyn.get_time() / units.fs
        time_fs.append(t_current)
        energies.append(dyn.atoms.get_potential_energy() / len(dyn.atoms))
        temperatures.append(dyn.atoms.get_temperature())
        if logger:
            logger.info(
                f"Step {dyn.get_number_of_steps()}: t = {t_current:.1f} fs, E/atom = {energies[-1]:.3f} eV, T = {temperatures[-1]:.1f} K")

    dyn.attach(save_frame, interval=save_interval)

    # Run MD
    t0 = time.time()
    if logger:
        logger.info(f"Starting MD at {temp}K for {total_steps} steps...")

    dyn.run(total_steps)

    # Close the trajectory file
    trajectory.close()

    t_elapsed = (time.time() - t0) / 60
    if logger:
        logger.info(f"MD simulation finished in {t_elapsed:.2f} minutes")

    # Save simulation info
    base_filename, ext = os.path.splitext(xyz_file)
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

    if logger:
        logger.info(f"MD simulation info saved to {info_file}")
        logger.info(f"XYZ trajectory saved to {xyz_file}")
        logger.info(f"TRAJ trajectory saved to {traj_file}")

    return (xyz_file, traj_file)


def run_single_md(args, logger):
    """
    Run a single-temperature MD simulation.

    Args:
        args: Command-line arguments
        logger: Logger instance

    Returns:
        md_result: Tuple of paths to the trajectory files or None if simulation fails
    """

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
        logger.info(f"Proton indices: {proton_indices}")

        # Save proton indices for analysis
        save_proton_indices(proton_indices, args.output_dir, logger)

        logger.info("Performing full-system pre-relaxation...")
        atoms = pre_relax_structure(atoms, args.model, args.device, args.output_dir, pre_opt_steps=50, logger=logger)

    # Optimize structure if requested
    if not args.skip_opt:
        logger.info("Starting structure optimization...")
        atoms = optimize_structure(atoms, args.model, args.device, args.output_dir,
                                   fmax=args.opt_fmax, steps=args.opt_steps,
                                   method=args.opt_method, logger=logger)
    else:
        logger.info("Skipping structure optimization as requested")

    # Run MD simulation
    xyz_file, traj_file = get_trajectory_paths(args.output_dir, args.temperature)
    logger.info(f"MD trajectories will be saved to: {xyz_file} and {traj_file}")

    md_result = run_md_simulation(atoms, args.model, args.device, (xyz_file, traj_file), args.temperature,
                                  time_step=args.time_step, save_interval=args.save_interval,
                                  total_steps=args.time, friction=0.01,
                                  initial_temp_factor=0.8, logger=logger)

    if md_result:
        xyz_path, traj_path = md_result
        logger.info(f"MD simulation complete; trajectories saved at: {xyz_path} and {traj_path}")
    else:
        logger.error("MD simulation failed")

    return md_result


def run_temperature_scan(args, logger):
    """
    Run MD simulations at multiple temperatures.

    Args:
        args: Command-line arguments
        logger: Logger instance

    Returns:
        traj_files: List of tuples of paths to trajectory files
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
        logger.info(f"Proton indices: {proton_indices}")

        # Save proton indices for analysis
        save_proton_indices(proton_indices, args.output_dir, logger)

        logger.info("Performing full-system pre-relaxation after proton addition...")
        atoms = pre_relax_structure(atoms, args.model, args.device, args.output_dir, pre_opt_steps=50, logger=logger)

    # Optimize structure if requested
    if not args.skip_opt:
        logger.info("Starting structure optimization...")
        atoms = optimize_structure(atoms, args.model, args.device, args.output_dir,
                                   fmax=args.opt_fmax, steps=args.opt_steps,
                                   method=args.opt_method, logger=logger)
    else:
        logger.info("Skipping structure optimization")

    # Run MD at each temperature
    result_files = []
    for temp in temperatures:
        logger.info(f"\nRunning MD simulation at {temp} K")
        xyz_file, traj_file = get_trajectory_paths(args.output_dir, temp)

        md_result = run_md_simulation(atoms.copy(), args.model, args.device, (xyz_file, traj_file), temp,
                                      time_step=args.time_step, save_interval=args.save_interval,
                                      total_steps=args.time, friction=0.01,
                                      initial_temp_factor=0.8, logger=logger)

        if md_result:
            result_files.append(md_result)
            xyz_path, traj_path = md_result
            logger.info(f"MD at {temp} K complete; trajectories saved at: {xyz_path} and {traj_path}")

    return result_files


def parse_args():
    """
    Parse command line arguments

    Returns:
        args: Parsed command line arguments
    """

    parser = argparse.ArgumentParser(description='MD Simulation using MACE')
    parser.add_argument('--structure', type=str, default='structure/bzy.cif',
                        help='Path to CIF structure file')
    parser.add_argument('--model', type=str, default='MACE_models/finetuned_MACE_compiled.model',
                        help='Path to the MACE model file')
    parser.add_argument('--temperature', '-T', type=int, default=400,
                        help='Simulation temperature (K)')
    parser.add_argument('--time', '-t', type=int, default=10000,
                        help='Number of MD simulation steps')
    parser.add_argument('--time_step', type=float, default=0.5,
                        help='Time step (fs)')
    parser.add_argument('--save_interval', '-s', type=int, default=10,
                        help='Trajectory save interval (steps)')
    parser.add_argument('--skip_opt', action='store_true',
                        help='Skip structure optimization')
    parser.add_argument('--temperature_scan', action='store_true',
                        help='Run simulations at multiple temperatures')
    parser.add_argument('--temp_range', type=str, default='600,700,800,900,1000',
                        help='Comma-separated temperatures (K) for scan')
    parser.add_argument('--n_protons', '-n', type=int, default=6,
                        help='Number of protons to add')
    parser.add_argument('--opt_method', type=str, default='FIRE',
                        choices=['FIRE', 'BFGS'],
                        help='Optimization method')
    parser.add_argument('--opt_steps', type=int, default=200,
                        help='Maximum optimization steps')
    parser.add_argument('--opt_fmax', type=float, default=0.1,
                        help='Force convergence threshold (eV/Å)')
    parser.add_argument('--output_dir', type=str, default='./moldyn',
                        help='Output directory')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cpu', 'cuda'],
                        help='Computation device')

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
    logger = setup_logging(output_dir, 'mace_md')

    # Log the configuration
    logger.info(f"MD simulation configuration: {args}")

    # Run simulation
    if args.temperature_scan:
        run_temperature_scan(args, logger)
    else:
        run_single_md(args, logger)

    logger.info("All simulations complete.")


if __name__ == "__main__":
    main()
