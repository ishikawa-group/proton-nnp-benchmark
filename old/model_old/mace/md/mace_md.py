import os
import sys
import time
import argparse
import numpy as np
from pathlib import Path

from ase.io import read, write
from ase import units
from ase.optimize import FIRE
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
from ase.io.trajectory import Trajectory

# Import the MACE calculator
from mace.calculators import MACECalculator

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.utils import setup_logging


def load_structure(structure_file, logger):
    """
    Load structure file and perform basic setup.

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
    atoms.set_pbc(True)

    logger.info(f"Structure contains {len(atoms)} atoms; formula: {atoms.get_chemical_formula()}")
    return atoms

def setup_calculator(potential, logger=None):
    """
    Initialize MACE calculator with CUDA.
    """

    if not os.path.exists(potential):
        logger.error(f"Model file does not exist: {potential}")
        return None

    logger.info(f"Loading MACE model: {potential}")
    calc = MACECalculator(model_paths=[potential], device='cuda')
    logger.info("Using CUDA")
    
    return calc


def optimize_structure(atoms, calculator, output_dir, fmax=0.1, steps=200, logger=None):
    """
    Optimize atomic structure using FIRE optimizer.
    """

    logger.info("Starting structure optimization...")

    atoms = atoms.copy()
    atoms.calc = calculator

    traj_file = os.path.join(output_dir, "optimization.traj")
    dyn = FIRE(atoms, trajectory=traj_file)
    dyn.run(fmax=fmax, steps=steps)

    # Save optimized structure
    opt_file = os.path.join(output_dir, "optimized_structure.cif")
    write(opt_file, atoms)
    logger.info(f"Optimization complete, saved to {opt_file}")

    return atoms

def run_md_simulation(atoms, calculator, output_files, temp, time_step=0.5,
                      save_interval=100, total_steps=10000, logger=None):
    """
    Run MD simulation using Langevin dynamics.
    """

    xyz_file, traj_file = output_files

    atoms = atoms.copy()
    atoms.calc = calculator

    # Initialize velocities  
    np.random.seed(701)
    MaxwellBoltzmannDistribution(atoms, temperature_K=temp * 0.8)
    Stationary(atoms)
    ZeroRotation(atoms)

    # Setup MD
    dyn = Langevin(atoms, time_step * units.fs, temperature_K=temp, friction=0.01)
    logger.info(f"Starting MD: {temp}K, {total_steps} steps")

    # Prepare output files
    for file_path in [xyz_file, traj_file]:
        if os.path.exists(file_path):
            os.remove(file_path)

    # Setup trajectory writer
    trajectory = Trajectory(traj_file, 'w', atoms)

    def save_frame():
        dyn.atoms.write(xyz_file, append=True, format='xyz')
        trajectory.write(dyn.atoms)
        
        # Log every 1000 steps
        if dyn.get_number_of_steps() % 1000 == 0:
            t = dyn.get_time() / units.fs
            e = dyn.atoms.get_potential_energy() / len(dyn.atoms)
            T = dyn.atoms.get_temperature()
            logger.info(f"Step {dyn.get_number_of_steps()}: {t:.0f}fs, {e:.3f}eV/atom, {T:.0f}K")

    dyn.attach(save_frame, interval=save_interval)

    # Run MD
    start_time = time.time()
    dyn.run(total_steps)
    trajectory.close()

    elapsed = (time.time() - start_time) / 60
    logger.info(f"MD completed in {elapsed:.1f} min")

    return (xyz_file, traj_file)

def parse_args():
    """
    Parse command line arguments
    """

    parser = argparse.ArgumentParser(description='Simplified MACE MD Simulation')
    parser.add_argument('--structure', type=str, default='structure/bzy.cif',
                        help='Path to structure file')
    parser.add_argument('--model', type=str, default='MACE_models/finetuned_MACE_compiled.model',
                        help='Path to MACE model file')
    parser.add_argument('--temperature', '-T', type=int, default=400,
                        help='Simulation temperature (K)')
    parser.add_argument('--time', '-t', type=int, default=10000,
                        help='Number of MD steps')
    parser.add_argument('--time_step', type=float, default=0.5,
                        help='Time step (fs)')
    parser.add_argument('--save_interval', '-s', type=int, default=100,
                        help='Trajectory save interval (steps)')
    parser.add_argument('--skip_opt', action='store_true',
                        help='Skip structure optimization')
    parser.add_argument('--temperature_scan', action='store_true',
                        help='Run temperature scan')
    parser.add_argument('--temp_range', type=str, default='500,750,1000,1250',
                        help='Temperature range for scan (K)')
    parser.add_argument('--opt_steps', type=int, default=200,
                        help='Optimization steps')
    parser.add_argument('--opt_fmax', type=float, default=0.1,
                        help='Force threshold (eV/Å)')
    parser.add_argument('--output_dir', type=str, default='./moldyn',
                        help='Output directory')

    return parser.parse_args()


def main():
    """
    Main function for MD simulation.
    """

    args = parse_args()
    
    # Setup output directory and logging
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "trajectories").mkdir(exist_ok=True)
    
    logger = setup_logging(output_dir, 'mace_md')
    logger.info(f"Starting MD simulation: {args}")

    # Load structure and setup calculator once
    atoms = load_structure(args.structure, logger)
    if atoms is None:
        logger.error("Failed to load structure")
        return

    calculator = setup_calculator(args.model, logger)
    if calculator is None:
        logger.error("Failed to setup calculator")
        return

    # Optimize structure if requested
    if not args.skip_opt:
        atoms = optimize_structure(atoms, calculator, args.output_dir,
                                   fmax=args.opt_fmax, steps=args.opt_steps, logger=logger)

    # Run simulation
    if args.temperature_scan:
        temperatures = [int(t) for t in args.temp_range.split(',')]
        logger.info(f"Temperature scan: {temperatures}")
        
        for temp in temperatures:
            logger.info(f"\nRunning MD at {temp}K")
            xyz_file = str(output_dir / "trajectories" / f"md_{temp}K.xyz")
            traj_file = str(output_dir / "trajectories" / f"md_{temp}K.traj")

            run_md_simulation(atoms.copy(), calculator, (xyz_file, traj_file), temp,
                              args.time_step, args.save_interval, args.time, logger=logger)
    else:
        # Single temperature simulation
        temp = args.temperature
        xyz_file = str(output_dir / "trajectories" / f"md_{temp}K.xyz")
        traj_file = str(output_dir / "trajectories" / f"md_{temp}K.traj")
        
        run_md_simulation(atoms, calculator, (xyz_file, traj_file), temp,
                          args.time_step, args.save_interval, args.time, logger=logger)

    logger.info("All simulations completed.")


if __name__ == "__main__":
    main()
