import argparse
import os
import pickle as pkl
import random
import time
import logging
from pathlib import Path

import numpy as np
import torch
import wandb
from ase.units import GPa, fs
from ase.io import read, write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
from ase.optimize import FIRE, BFGS
from ase.constraints import FixAtoms
from ase import Atom

from mattersim.datasets.utils.build import build_dataloader
from mattersim.forcefield.m3gnet.scaling import AtomScaling
from mattersim.forcefield.potential import Potential, MatterSimCalculator
from mattersim.utils.atoms_utils import AtomsAdaptor
from mattersim.utils.logger_utils import get_logger

logger = get_logger()

# Setup basic paths
BASE_DIR = "mattersim_md"
TRAJ_DIR = os.path.join(BASE_DIR, "trajectories")

def create_directories():
    """Create necessary directories for simulation"""
    Path(BASE_DIR).mkdir(exist_ok=True)
    Path(TRAJ_DIR).mkdir(exist_ok=True)
    logger.info("Created directory structure")

def load_structure(structure_path):
    """Load structure from file"""
    if not os.path.exists(structure_path):
        logger.error(f"Structure file does not exist: {structure_path}")
        return None
    
    logger.info(f"Loading structure file: {structure_path}")
    if structure_path.endswith(".pkl"):
        with open(structure_path, "rb") as f:
            atoms = pkl.load(f)[0]  # Take the first structure if it's a list
    else:
        atoms = read(structure_path)
    
    # Simple validation
    logger.info(f"Structure contains {len(atoms)} atoms, formula: {atoms.get_chemical_formula()}")
    
    # Ensure periodic boundary conditions
    atoms.set_pbc(True)
    
    # Save initial structure
    initial_structure = os.path.join(BASE_DIR, "initial_structure.cif")
    write(initial_structure, atoms)
    logger.info(f"Initial structure saved to {initial_structure}")
    
    return atoms

def add_protons(atoms, n_protons):
    """
    Add protons to the structure near oxygen atoms
    
    Args:
        atoms (Atoms): ASE Atoms object
        n_protons (int): Number of protons to add
        
    Returns:
        tuple: Modified structure and list of proton indices
    """
    OH_BOND_LENGTH = 0.95  # Å - Slightly shorter OH bond for stability
    MAX_NEIGHBOR_DIST = 3.0  # Å
    
    # Find all oxygen atom indices
    o_indices = [i for i, symbol in enumerate(atoms.get_chemical_symbols()) if symbol == 'O']
    
    if len(o_indices) < n_protons:
        logger.warning(f"Number of protons ({n_protons}) exceeds number of oxygen atoms ({len(o_indices)})")
        n_protons = len(o_indices)
    
    # Select more dispersed oxygen atoms to lower energy
    selected_o_indices = []
    for _ in range(min(n_protons * 3, len(o_indices))):
        idx = np.random.choice([i for i in o_indices if i not in selected_o_indices])
        selected_o_indices.append(idx)
    
    # Sort by atomic coordinates to select more spatially dispersed oxygen atoms
    if len(selected_o_indices) > n_protons:
        positions = atoms.get_positions()
        
        # Simple clustering to select dispersed points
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
                logger.warning(f"No more available oxygen atoms for proton doping, only added {i} protons")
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
                logger.warning(f"After multiple attempts, proton position near oxygen atom {o_idx} is still invalid, skipping this proton")
                continue
        
        # Add the proton
        atoms.append(Atom('H', position=h_pos))
        added_proton_indices.append(len(atoms) - 1)
        oh_dist = atoms.get_distance(-1, o_idx, mic=True)
        
        logger.info(f"Added proton {i+1}/{n_protons}:")
        logger.info(f"  Near oxygen atom: {o_idx}")
        logger.info(f"  Position: {h_pos}")
        logger.info(f"  OH distance: {oh_dist:.3f} Å")
    
    logger.info(f"Successfully added {len(added_proton_indices)} protons")
    logger.info(f"Final composition: {atoms.get_chemical_formula()}")
    
    proton_cif = os.path.join(BASE_DIR, "structure_with_protons.cif")
    write(proton_cif, atoms)
    logger.info(f"Structure with protons saved to {proton_cif}")
    
    return atoms, added_proton_indices

def setup_calculator(potential, device="cuda"):
    """Set up mattersim potential calculator"""
    logger.info(f"Setting up mattersim calculator on {device}")
    
    # Create calculator from potential without passing cutoff parameters
    # This avoids duplicate parameters in the build_dataloader call
    calculator = MatterSimCalculator.from_potential(
        potential=potential,
        args_dict={}  # Empty dictionary to avoid duplicate parameters
    )
    
    return calculator

def optimize_structure(atoms, potential, fmax=0.05, steps=200, method='FIRE'):
    """Optimize structure to get a more stable initial configuration"""
    logger.info("Starting structure optimization...")
    atoms = atoms.copy()
    
    # Create a calculator for the structure
    atoms.calc = setup_calculator(potential)
    
    if method.upper() == 'FIRE':
        dyn = FIRE(atoms, logfile='-', trajectory=os.path.join(BASE_DIR, "optimization.traj"))
        logger.info("Using FIRE optimizer (suitable for systems far from equilibrium)")
    else:
        dyn = BFGS(atoms, logfile='-', trajectory=os.path.join(BASE_DIR, "optimization.traj"))
        logger.info("Using BFGS optimizer")
    
    logger.info(f"First stage optimization: force threshold 1.0 eV/Å, max steps {min(50, steps//4)}")
    dyn.run(fmax=1.0, steps=min(50, steps//4))
    
    logger.info(f"Second stage optimization: force threshold {fmax} eV/Å, max steps {steps - min(50, steps//4)}")
    dyn.run(fmax=fmax, steps=steps - min(50, steps//4))
    
    final_energy = atoms.get_potential_energy()
    final_forces = np.linalg.norm(atoms.get_forces(), axis=1)
    max_force = np.max(final_forces)
    
    logger.info(f"Structure optimization complete, final energy: {final_energy:.2f} eV")
    logger.info(f"Maximum atomic force: {max_force:.2f} eV/Å")
    
    # If optimization still has large forces, try additional steps
    attempt = 0
    while max_force > fmax * 10 and attempt < 3:
        logger.warning(f"Optimized structure still has large forces ({max_force:.2f} eV/Å > {fmax*10:.2f} eV/Å), performing additional optimization steps...")
        dyn.run(fmax=fmax, steps=100)
        final_forces = np.linalg.norm(atoms.get_forces(), axis=1)
        max_force = np.max(final_forces)
        attempt += 1
        logger.info(f"Maximum atomic force after additional optimization: {max_force:.2f} eV/Å")
    
    if max_force > fmax * 10:
        logger.warning("After multiple optimization attempts, the structure still has large forces. Consider checking the initial structure or changing optimization strategy.")
    
    opt_struct = os.path.join(BASE_DIR, "optimized.cif")
    write(opt_struct, atoms)
    logger.info(f"Optimized structure saved to {opt_struct}")
    return atoms

def run_md_simulation(atoms, potential, output_file, temp, time_step=1.0, 
                     save_interval=10, total_steps=10000, friction=0.01,
                     initial_temp_factor=0.8):
    """Run molecular dynamics simulation and save trajectory"""
    if temp <= 0 or time_step <= 0 or save_interval <= 0:
        logger.error(f"Invalid simulation parameters: temperature={temp}K, time step={time_step}fs, save interval={save_interval} steps")
        return None
    
    atoms = atoms.copy()
    
    # Set up calculator for MD
    atoms.calc = setup_calculator(potential)
    
    np.random.seed(42)
    MaxwellBoltzmannDistribution(atoms, temperature_K=temp*initial_temp_factor)
    Stationary(atoms)
    ZeroRotation(atoms)
    logger.info(f"Initialized system temperature to {temp*initial_temp_factor:.1f}K ({initial_temp_factor*100:.0f}% of target temperature)")
    
    dyn = Langevin(atoms, time_step*fs, temperature_K=temp, friction=friction)
    logger.info(f"Set up Langevin dynamics: temperature={temp}K, time step={time_step}fs, friction coefficient={friction}")
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    if os.path.exists(output_file):
        os.remove(output_file)
        logger.info(f"Deleted existing trajectory file: {output_file}")
    
    base_filename, ext = os.path.splitext(output_file)
    if ext.lower() != '.xyz':
        logger.warning(f"Recommended to use .xyz as trajectory file extension, current is: {ext}")
    
    def save_frame():
        dyn.atoms.write(output_file, append=True, format='xyz')
        current_step = dyn.get_number_of_steps()
        if current_step % (save_interval * 10) == 0:
            progress = current_step / total_steps * 100
            logger.info(f"Simulation progress: {progress:.1f}% ({current_step}/{total_steps} steps)")
    
    dyn.attach(save_frame, interval=save_interval)
    
    t0 = time.time()
    success = False
    logger.info(f"Starting MD simulation at {temp}K for {total_steps} steps...")
    try:
        dyn.run(total_steps)
        success = True
    except Exception as e:
        logger.error(f"Error during MD simulation: {e}")
    
    run_time = (time.time() - t0) / 60
    logger.info(f"MD simulation completed in {run_time:.2f} minutes!")
    
    if success:
        info_file = f"{base_filename}_info.txt"
        with open(info_file, 'w', encoding='utf-8') as f:
            f.write(f"# MD Simulation Information\n")
            f.write(f"Temperature (K): {temp}\n")
            f.write(f"Time step (fs): {time_step}\n")
            f.write(f"Save interval (steps): {save_interval}\n")
            f.write(f"Total simulation steps: {total_steps}\n")
            f.write(f"Actual runtime (minutes): {run_time:.2f}\n")
            f.write(f"Number of atoms: {len(atoms)}\n")
            for symbol in set(atoms.get_chemical_symbols()):
                f.write(f"{symbol} atoms: {atoms.get_chemical_symbols().count(symbol)}\n")
        logger.info(f"Simulation information saved to {info_file}")
    
    return output_file if success else None

def get_trajectory_path(temp):
    """Get trajectory file path"""
    return os.path.join(TRAJ_DIR, f"md_{int(temp)}K.xyz")

def run_single_md(structure_path, potential, temperature=800, run_time=10000, 
                 skip_optimization=False, time_step=0.5, save_interval=10,
                 n_protons=0, opt_method='FIRE'):
    """Run a single temperature molecular dynamics simulation"""
    create_directories()
    
    struct = load_structure(structure_path)
    if struct is None:
        logger.error("Cannot continue simulation: structure loading failed")
        return None
    
    proton_indices = []
    if n_protons > 0:
        logger.info(f"Adding {n_protons} protons...")
        struct, proton_indices = add_protons(struct, n_protons)
        logger.info(f"Added {len(proton_indices)} protons, indices: {proton_indices}")
        
        if len(proton_indices) > 0 and not skip_optimization:
            logger.info("Due to added protons, performing simple pre-optimization...")
            constraint = FixAtoms(indices=[i for i in range(len(struct)) if i not in proton_indices])
            struct.set_constraint(constraint)
            
            # Set up the calculator for proton pre-optimization
            struct.calc = setup_calculator(potential)
            
            logger.info("Pre-optimization phase: only optimizing proton positions, fixing other atoms")
            dyn = FIRE(struct, logfile='-')
            dyn.run(fmax=0.5, steps=50)
            logger.info("Proton position pre-optimization complete")
            struct.set_constraint()
    
    if not skip_optimization:
        logger.info("Starting structure optimization")
        optimized = optimize_structure(struct, potential, fmax=0.1, steps=200, method=opt_method)
        if optimized is not None:
            struct = optimized
        else:
            logger.warning("Structure optimization failed, will use unoptimized structure")
    else:
        logger.info("Skipping structure optimization step")
    
    md_file = get_trajectory_path(temperature)
    logger.info(f"Trajectory will be saved to {md_file}")
    
    traj_file = run_md_simulation(
        atoms=struct,
        potential=potential,
        output_file=md_file,
        temp=temperature,
        time_step=time_step,
        save_interval=save_interval,
        total_steps=run_time,
        friction=0.01,
        initial_temp_factor=0.8
    )
    
    if traj_file:
        logger.info(f"MD simulation complete, trajectory file saved at: {traj_file}")
    else:
        logger.error("MD simulation failed")
    
    return traj_file

def run_temperature_scan(structure_path, potential, temperatures, run_time=10000, 
                        skip_optimization=False, time_step=0.5, save_interval=10,
                        n_protons=0, opt_method='FIRE'):
    """Run molecular dynamics simulations at multiple temperatures"""
    logger.info(f"Starting temperature scan for MD simulations: {temperatures}")
    create_directories()
    
    struct = load_structure(structure_path)
    if struct is None:
        logger.error("Cannot continue simulation: structure loading failed")
        return None
    
    proton_indices = []
    if n_protons > 0:
        logger.info(f"Adding {n_protons} protons...")
        struct, proton_indices = add_protons(struct, n_protons)
        logger.info(f"Added {len(proton_indices)} protons, indices: {proton_indices}")
        
        if len(proton_indices) > 0 and not skip_optimization:
            logger.info("Due to added protons, performing simple pre-optimization...")
            constraint = FixAtoms(indices=[i for i in range(len(struct)) if i not in proton_indices])
            struct.set_constraint(constraint)
            
            # Set up the calculator
            struct.calc = setup_calculator(potential)
            
            logger.info("Pre-optimization phase: only optimizing proton positions, fixing other atoms")
            dyn = FIRE(struct, logfile='-')
            dyn.run(fmax=0.5, steps=50)
            logger.info("Proton position pre-optimization complete")
            struct.set_constraint()
    
    if not skip_optimization:
        logger.info("Starting structure optimization")
        optimized = optimize_structure(struct, potential, fmax=0.1, steps=200, method=opt_method)
        if optimized is not None:
            struct = optimized
        else:
            logger.warning("Structure optimization failed, will use unoptimized structure")
    else:
        logger.info("Skipping structure optimization step")
    
    trajectory_files = []
    for temp in temperatures:
        logger.info(f"\nStarting simulation at {temp}K...")
        md_file = get_trajectory_path(temp)
        logger.info(f"Trajectory will be saved to {md_file}")
        
        traj_file = run_md_simulation(
            atoms=struct.copy(),
            potential=potential,
            output_file=md_file,
            temp=temp,
            time_step=time_step,
            save_interval=save_interval,
            total_steps=run_time,
            friction=0.01,
            initial_temp_factor=0.8
        )
        
        if traj_file:
            trajectory_files.append(traj_file)
            logger.info(f"Simulation at {temp}K complete, trajectory file saved at: {traj_file}")
    
    if trajectory_files:
        scan_info_file = os.path.join(BASE_DIR, "temperature_scan_info.txt")
        with open(scan_info_file, 'w') as f:
            f.write(f"# Temperature Scan MD Simulation Information\n")
            f.write(f"Structure file: {structure_path}\n")
            f.write(f"Temperature range (K): {temperatures}\n")
            f.write(f"Steps per temperature: {run_time}\n")
            f.write(f"Generated trajectory files:\n")
            for i, traj in enumerate(trajectory_files):
                f.write(f"{temperatures[i]}K: {traj}\n")
        logger.info(f"Temperature scan information saved to {scan_info_file}")
    
    return trajectory_files

def main(args):
    """Main function to run MD simulations"""
    # Set device
    device = f"cuda:{args.cuda_device}" if args.device == "cuda" else "cpu"
    
    # Set up wandb if requested
    args_dict = vars(args)
    if args.wandb:
        wandb_api_key = (
            args.wandb_api_key
            if args.wandb_api_key is not None
            else os.getenv("WANDB_API_KEY")
        )
        wandb.login(key=wandb_api_key)
        wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            config=args,
        )
        args_dict["wandb"] = wandb

    # Set random seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Load potential model
    potential = Potential.from_checkpoint(
        load_path=args.load_model_path,
        load_training_state=False,
        **args_dict,
    )
    
    # Move model to the specified device
    if args.device == "cuda":
        potential.model = potential.model.to(device)
    
    # Run simulation
    if args.temperature_scan:
        temperatures = [int(t) for t in args.temp_range.split(',')]
        logger.info(f"Running temperature scan: {temperatures}")
        trajectories = run_temperature_scan(
            structure_path=args.structure_path,
            potential=potential,
            temperatures=temperatures,
            run_time=args.md_steps,
            skip_optimization=args.skip_optimization,
            time_step=args.time_step,
            save_interval=args.save_interval,
            n_protons=args.n_protons,
            opt_method=args.opt_method
        )
    else:
        logger.info(f"Running single temperature simulation at {args.temperature}K")
        trajectory = run_single_md(
            structure_path=args.structure_path,
            potential=potential,
            temperature=args.temperature,
            run_time=args.md_steps,
            skip_optimization=args.skip_optimization,
            time_step=args.time_step,
            save_interval=args.save_interval,
            n_protons=args.n_protons,
            opt_method=args.opt_method
        )
    
    logger.info("MD simulation complete")
    
    if args.save_checkpoint and args.wandb:
        wandb.save(os.path.join(args.save_path, "md_results.traj"))

if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="MattersimMD: Molecular Dynamics with mattersim potentials")
    
    # Path parameters
    parser.add_argument(
        "--run_name", type=str, default="md_simulation", help="name of the run"
    )
    parser.add_argument(
        "--structure_path", type=str, default="./sample.xyz", help="structure file path"
    )
    parser.add_argument(
        "--load_model_path",
        type=str,
        default="mattersim-v1.0.0-1m",
        help="path to load the model",
    )
    parser.add_argument(
        "--save_path", type=str, default="./results", help="path to save results"
    )
    parser.add_argument(
        "--save_checkpoint",
        type=bool,
        default=False,
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--cuda_device", type=int, default=0, help="CUDA device index")
    
    # MD parameters
    parser.add_argument(
        "--temperature", type=int, default=300, help="simulation temperature (K)"
    )
    parser.add_argument(
        "--md_steps", type=int, default=10000, help="number of MD steps"
    )
    parser.add_argument(
        "--time_step", type=float, default=0.5, help="time step (fs)"
    )
    parser.add_argument(
        "--save_interval", type=int, default=10, help="trajectory save interval (steps)"
    )
    parser.add_argument(
        "--temperature_scan", action="store_true", help="run a temperature scan"
    )
    parser.add_argument(
        "--temp_range", type=str, default="300,400,500,600,700", 
        help="temperature range for scan, comma separated (K)"
    )
    parser.add_argument(
        "--n_protons", type=int, default=0, help="number of protons to add to structure"
    )
    
    # Optimization parameters
    parser.add_argument(
        "--skip_optimization", action="store_true", help="skip structure optimization"
    )
    parser.add_argument(
        "--opt_method", type=str, default="FIRE", choices=["FIRE", "BFGS"],
        help="structure optimization method"
    )
    parser.add_argument(
        "--opt_steps", type=int, default=200, help="maximum steps for optimization"
    )
    parser.add_argument(
        "--opt_fmax", type=float, default=0.1, help="force convergence threshold (eV/Å)"
    )
    
    # Model parameters
    parser.add_argument("--cutoff", type=float, default=5.0, help="cutoff radius")
    parser.add_argument(
        "--threebody_cutoff",
        type=float,
        default=4.0,
        help="cutoff radius for three-body term, which should be smaller than cutoff (two-body)",
    )
    
    # Other parameters
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb_api_key", type=str, default=None)
    parser.add_argument("--wandb_project", type=str, default="mattersim_md")
    
    args = parser.parse_args()
    main(args)