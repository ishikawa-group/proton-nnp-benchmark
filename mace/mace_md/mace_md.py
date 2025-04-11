import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from ase.io import read, write
from ase import units
from ase.optimize import BFGS
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import Stationary, ZeroRotation, MaxwellBoltzmannDistribution
import time
from mace.calculators import MACECalculator


def create_directories():
    """Create required directories"""
    dirs = ["moldyn", "moldyn/analysis", "moldyn/trajectories"]
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    return "moldyn"


def optimize_structure(atoms, calc, fmax=0.05, steps=200):
    """
    Optimize structure to obtain more stable initial configuration

    Args:
        atoms (ase.Atoms): Atoms object representing the structure
        calc (MACECalculator): MACE calculator for energy calculations
        fmax (float): Maximum force for optimization
        steps (int): Number of optimization steps

    Returns:
        atoms (ase.Atoms): Optimized atoms object
        """
    print("Starting structure optimization...")
    atoms = atoms.copy()
    atoms.set_calculator(calc)

    # Use BFGS optimizer
    dyn = BFGS(atoms)

    try:
        trajectory_file = 'moldyn/optimization.traj'
        dyn.attach(trajectory_file)
        dyn.run(fmax=fmax, steps=steps)
        print(f"Structure optimization completed, final energy: {atoms.get_potential_energy()} eV")
        write('moldyn/optimized.cif', atoms)
        return atoms
    except Exception as e:
        print(f"Error during optimization: {e}")
        return atoms


def setup_md_simulation(init_conf, temp, calc, fname, time_step=1.0, save_interval=10, total_steps=10000):
    """
    Set up and run molecular dynamics simulation

    Args:
        init_conf (ase.Atoms): Initial configuration of the system
        temp (float): Temperature in K
        calc (MACECalculator): MACE calculator for energy calculations
        fname (str): Output filename for trajectory
        time_step (float): MD time step in fs
        save_interval (int): Interval for saving trajectory frames
        total_steps (int): Total number of MD steps

    Returns:
        time_fs (list): Time in fs
        temperature (list): Temperature in K
        energies (list): Potential energy in eV/atom
    """
    atoms = init_conf.copy()
    atoms.set_calculator(calc)

    # Initialize temperature distribution
    np.random.seed(701)  # Ensure MD simulation is reproducible
    MaxwellBoltzmannDistribution(atoms, temperature_K=temp*0.8)
    Stationary(atoms)
    ZeroRotation(atoms)

    # Set up Langevin dynamics
    dyn = Langevin(atoms, time_step*units.fs, temperature_K=temp, friction=0.1)

    # Data storage
    time_fs = []
    temperature = []
    energies = []

    # If file exists, delete it
    if os.path.exists(fname):
        os.remove(fname)

    def write_frame():
        """Save trajectory and update data arrays"""
        # Save trajectory
        dyn.atoms.write(fname, append=True)

        # Record data
        current_time = dyn.get_time()/units.fs
        time_fs.append(current_time)
        temperature.append(dyn.atoms.get_temperature())
        energies.append(dyn.atoms.get_potential_energy()/len(dyn.atoms))

        # Print progress periodically
        if len(time_fs) % 100 == 0:
            print(
                f"MD step: {len(time_fs)*save_interval}/{total_steps}, T={temperature[-1]:.1f}K, E={energies[-1]:.4f}eV/atom")

    # Call write_frame function every save_interval steps
    dyn.attach(write_frame, interval=save_interval)

    # Run simulation
    t0 = time.time()
    try:
        dyn.run(total_steps)
    except Exception as e:
        print(f"Error during MD simulation: {e}")
    finally:
        t1 = time.time()
        print(f"MD simulation completed in {(t1-t0)/60:.2f} minutes!")

        # Save raw data
        np.savez(f"{fname.split('.')[0]}_data.npz",
                 time=np.array(time_fs),
                 temperature=np.array(temperature),
                 energy=np.array(energies))

    return time_fs, temperature, energies


def calculate_proton_msd(traj_file, skip_frames=50, time_step=1.0, save_interval=10):
    """
    Calculate mean square displacement (MSD) of protons (H atoms) over time

    Args:
        traj_file (str): Path to the trajectory file
        skip_frames (int): Number of frames to skip for equilibration
        time_step (float): Time step in fs
        save_interval (int): Interval for saving trajectory frames

    Returns:
        times (np.ndarray): Time array
        msd_h (np.ndarray): Mean square displacement of protons
    """
    print(f"Reading trajectory file: {traj_file}")

    # Read trajectory, skip equilibration phase
    try:
        traj = read(traj_file, index=f'{skip_frames}:')
    except Exception as e:
        print(f"Error reading file: {e}")
        return None, None

    print(f"Successfully read {len(traj)} frames")
    if len(traj) < 2:
        print("Too few trajectory frames, cannot calculate MSD")
        return None, None

    # Get system information
    symbols = traj[0].get_chemical_symbols()
    h_indices = [i for i, symbol in enumerate(symbols) if symbol == 'H']

    if not h_indices:
        print("Error: No hydrogen atoms (H) found in trajectory")
        return None, None

    print(f"Found {len(h_indices)} hydrogen atoms (H)")

    # Get cell information
    cell = traj[0].get_cell()
    cell_lengths = np.linalg.norm(cell, axis=1)

    # Initialize data
    n_frames = len(traj)
    times = np.zeros(n_frames)
    msd_h = np.zeros(n_frames)

    # Cumulative displacement calculation
    accumulated_dr = np.zeros((len(h_indices), 3))
    last_positions = traj[0].get_positions()[h_indices].copy()

    # Calculate time step (fs)
    dt = time_step * save_interval

    # Calculate MSD
    print("Calculating proton MSD...")
    t0 = time.time()

    for i, frame in enumerate(traj):
        times[i] = i * dt

        # Get hydrogen atom positions in current frame
        current_positions = frame.get_positions()[h_indices]

        # Handle periodic boundary crossings
        delta = current_positions - last_positions

        if np.all(frame.pbc):  # If system uses periodic boundary conditions
            # Apply minimum image convention
            for dim in range(3):
                if frame.pbc[dim]:  # Only apply in periodic directions
                    delta[:, dim] -= np.round(delta[:, dim] / cell_lengths[dim]) * cell_lengths[dim]

        accumulated_dr += delta
        last_positions = current_positions.copy()

        # Calculate hydrogen atoms' MSD
        squared_disp = np.sum(accumulated_dr**2, axis=1)
        msd_h[i] = np.mean(squared_disp)

        # Show progress periodically
        if (i+1) % 500 == 0 or i == n_frames-1:
            print(f"MSD calculation progress: {(i+1)/n_frames*100:.1f}% ({i+1}/{n_frames})")

    t1 = time.time()
    print(f"MSD calculation completed in {t1-t0:.2f} seconds")

    # Save MSD data
    np.savez(f"{traj_file.split('.')[0]}_msd.npz", times=times, msd=msd_h)

    return times, msd_h


def analyze_proton_diffusion(traj_file, skip_frames=50, time_step=1.0, save_interval=10, output_dir="moldyn/analysis"):
    """
    Analyze proton diffusion and calculate diffusion coefficient

    Args:
        traj_file (str): Path to the trajectory file
        skip_frames (int): Number of frames to skip for equilibration
        time_step (float): Time step in fs
        save_interval (int): Interval for saving trajectory frames
        output_dir (str): Directory for saving analysis results

    Returns:
        D_cm2_s (float): Diffusion coefficient in cm²/s
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Calculate proton MSD
    times, msd_h = calculate_proton_msd(traj_file, skip_frames, time_step, save_interval)

    if times is None or msd_h is None:
        print("Cannot calculate proton MSD, analysis terminated")
        return None

    # Convert time units to ps for calculation
    times_ps = times / 1000.0

    # Use the latter half of the data for fitting (skip initial non-diffusive region)
    fit_start_idx = len(times_ps) // 2
    x_fit = times_ps[fit_start_idx:]
    y_fit = msd_h[fit_start_idx:]

    # Linear fitting - Einstein relation: MSD = 6Dt
    coeffs = np.polyfit(x_fit, y_fit, 1)
    slope = coeffs[0]
    intercept = coeffs[1]

    # Calculate diffusion coefficient D = slope/6 (3D system)
    D_angstrom_ps = slope / 6.0

    # Convert to cm²/s: 1 Å²/ps = 10^-8 cm²/s
    D_cm2_s = D_angstrom_ps * 1e-8

    # Calculate R² value to assess fitting quality
    y_pred = np.polyval(coeffs, x_fit)
    ss_total = np.sum((y_fit - np.mean(y_fit))**2)
    ss_residual = np.sum((y_fit - y_pred)**2)
    r_squared = 1 - (ss_residual / ss_total)

    # Calculate theoretical error based on number of atoms and samples
    N_atoms = len([i for i, s in enumerate(read(traj_file, index=0).get_chemical_symbols()) if s == 'H'])
    N_frames = len(x_fit)
    relative_error = np.sqrt(2 / (3 * N_atoms * N_frames))
    D_error = D_angstrom_ps * relative_error

    print(f"\nProton diffusion coefficient: {D_angstrom_ps:.6f} ± {D_error:.6f} Å²/ps = {D_cm2_s:.6e} cm²/s")
    print(
        f"Fitting R² value: {r_squared:.4f}, using {len(x_fit)} points (time range: {min(x_fit):.2f}-{max(x_fit):.2f} ps)")

    # Plot MSD vs time
    plt.figure(figsize=(10, 6))
    plt.plot(times_ps, msd_h, 'o', markersize=2, alpha=0.5, label='MSD data')

    # Highlight fitting region
    plt.axvspan(min(x_fit), max(x_fit), alpha=0.2, color='blue', label='Fitting region')

    # Add fitting line
    t_line = np.linspace(0, max(times_ps), 100)
    msd_line = intercept + slope * t_line
    plt.plot(t_line, msd_line, '--', color='red', linewidth=2,
             label=f'Linear fit: D = {D_angstrom_ps:.6f} Å²/ps\nR² = {r_squared:.4f}')

    plt.xlabel('Time (ps)', fontsize=12)
    plt.ylabel('MSD (Å²)', fontsize=12)
    plt.title('Proton Mean Square Displacement (MSD) vs Time', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)

    plt.tight_layout()
    output_file = os.path.join(output_dir, "proton_diffusion_analysis.png")
    plt.savefig(output_file, dpi=300)
    plt.close()

    # Save diffusion coefficient data
    result_file = os.path.join(output_dir, "diffusion_coefficient.txt")
    with open(result_file, 'w') as f:
        f.write(f"# Y-doped BaZrO3 Proton Diffusion Coefficient\n")
        f.write(f"# Trajectory file: {traj_file}\n")
        f.write(f"# Analysis time range: {min(x_fit):.3f} - {max(x_fit):.3f} ps\n\n")
        f.write(f"Diffusion coefficient (Å²/ps): {D_angstrom_ps:.6f} ± {D_error:.6f}\n")
        f.write(f"Diffusion coefficient (cm²/s): {D_cm2_s:.6e}\n")
        f.write(f"Fitting R² value: {r_squared:.6f}\n")

    return D_cm2_s


def run_bzy_proton_diffusion(cif_file, model_path, temperature=800, run_time=10000, skip_optimization=False,
                             time_step=1.0, save_interval=10):
    """
    Run Y-doped BaZrO3 proton diffusion MD simulation

    Args:
        cif_file (str): Path to the CIF structure file
        model_path (str): Path to the MACE model file
        temperature (int): Simulation temperature in K
        run_time (int): Total simulation steps
        skip_optimization (bool): Skip structure optimization if True
        time_step (float): MD time step in fs
        save_interval (int): Interval for saving trajectory frames

    Returns:
        None
    """
    # Create directories
    create_directories()

    # 1. Load structure
    try:
        print(f"Loading structure file: {cif_file}")
        struct = read(cif_file)
        print(f"Structure loaded successfully, contains {len(struct)} atoms")
        print(f"Chemical formula: {struct.get_chemical_formula()}")

        # Check basic structure
        symbols = struct.get_chemical_symbols()
        h_count = symbols.count('H')
        if h_count == 0:
            print("Warning: No protons (H) found in structure, cannot analyze proton diffusion")
            return

        # Ensure periodic boundary conditions
        struct.set_pbc(True)

    except Exception as e:
        print(f"Failed to load structure file: {e}")
        return

    # 2. Set up MACE calculator
    try:
        print(f"Loading MACE model: {model_path}")
        # Try GPU, otherwise use CPU
        try:
            mace_calc = MACECalculator(model_paths=[model_path], device='cuda', default_dtype="float32")
            print("Using CUDA device for calculations")
        except:
            mace_calc = MACECalculator(model_paths=[model_path], device='cpu', default_dtype="float32")
            print("Using CPU device for calculations")
    except Exception as e:
        print(f"Failed to load MACE model: {e}")
        return

    # 3. Structure optimization
    if not skip_optimization:
        try:
            struct = optimize_structure(struct, mace_calc, fmax=0.1, steps=100)
        except Exception as e:
            print(f"Structure optimization failed: {e}")
            print("Will continue with unoptimized structure")
    else:
        print("Skipping structure optimization step")

    # 4. Run MD simulation
    print(f"\nStarting MD simulation, temperature {temperature}K, running {run_time} steps...")
    md_file = f'moldyn/trajectories/bzy_md_{temperature}K.xyz'
    time_fs, temp, energies = setup_md_simulation(
        init_conf=struct,
        temp=temperature,
        calc=mace_calc,
        fname=md_file,
        time_step=time_step,
        save_interval=save_interval,
        total_steps=run_time
    )

    # 5. Analyze proton diffusion
    print("\nStarting proton diffusion analysis...")
    output_dir = f"moldyn/analysis/{temperature}K"
    proton_diffusion = analyze_proton_diffusion(
        md_file,
        skip_frames=50,
        time_step=time_step,
        save_interval=save_interval,
        output_dir=output_dir
    )

    return proton_diffusion


def analyze_temperature_dependence(cif_file, model_path, temperatures=[600, 700, 800, 900, 1000], run_time=5000,
                                   time_step=1.0, save_interval=10):
    """
    Analyze proton diffusion coefficients at different temperatures, calculate activation energy

    Args:
        cif_file (str): Path to the CIF structure file
        model_path (str): Path to the MACE model file
        temperatures (list): List of temperatures in K
        run_time (int): Total simulation steps
        time_step (float): MD time step in fs
        save_interval (int): Interval for saving trajectory frames

    Returns:
        Ea (float): Activation energy in eV
        D0 (float): Pre-exponential
        factor in cm²/s
    """
    print(
        f"Starting analysis of proton diffusion at different temperatures, range: {min(temperatures)}-{max(temperatures)}K")

    # Load and optimize structure (only once)
    try:
        print(f"Loading structure file: {cif_file}")
        struct = read(cif_file)
        print(f"Structure loaded successfully, contains {len(struct)} atoms")

        # Ensure periodic boundary conditions
        struct.set_pbc(True)

        # Set up MACE calculator
        try:
            mace_calc = MACECalculator(model_paths=[model_path], device='cuda', default_dtype="float32")
            print("Using CUDA device")
        except:
            mace_calc = MACECalculator(model_paths=[model_path], device='cpu', default_dtype="float32")
            print("Using CPU device")

        # Optimize structure
        struct = optimize_structure(struct, mace_calc)
        write('moldyn/bzy_optimized.cif', struct)
    except Exception as e:
        print(f"Initialization failed: {e}")
        return

    # Run simulation for each temperature
    diffusion_data = []
    for temp in temperatures:
        print(f"\nStarting simulation at {temp}K...")
        md_file = f'moldyn/trajectories/bzy_md_{temp}K.xyz'

        try:
            # Run MD
            setup_md_simulation(
                init_conf=struct.copy(),
                temp=temp,
                calc=mace_calc,
                fname=md_file,
                time_step=time_step,
                save_interval=save_interval,
                total_steps=run_time
            )

            # Analyze proton diffusion
            D = analyze_proton_diffusion(
                md_file,
                skip_frames=50,
                time_step=time_step,
                save_interval=save_interval,
                output_dir=f"moldyn/analysis/{temp}K"
            )

            if D is not None:
                diffusion_data.append((temp, D))
                print(f"Diffusion coefficient at {temp}K: {D:.6e} cm²/s")
        except Exception as e:
            print(f"Simulation at {temp}K failed: {e}")

    # Calculate activation energy (Arrhenius plot)
    if len(diffusion_data) >= 2:
        temps = np.array([t for t, _ in diffusion_data])
        d_values = np.array([d for _, d in diffusion_data])
        inv_temps = 1000 / temps  # 1000/T (K^-1)
        ln_d = np.log(d_values)   # ln(D)

        # Linear fit of ln(D) vs 1000/T
        coeffs = np.polyfit(inv_temps, ln_d, 1)
        slope = coeffs[0]
        intercept = coeffs[1]

        # Calculate activation energy (eV)
        k_B = 8.617333262e-5  # eV/K, Boltzmann constant
        Ea = -slope * k_B * 1000  # eV
        D0 = np.exp(intercept)    # cm^2/s

        # Calculate R² value
        y_pred = slope * inv_temps + intercept
        ss_total = np.sum((ln_d - np.mean(ln_d))**2)
        ss_residual = np.sum((ln_d - y_pred)**2)
        r_squared = 1 - (ss_residual / ss_total)

        print(f"\nProton diffusion activation energy: {Ea:.4f} eV (R² = {r_squared:.4f})")
        print(f"Pre-exponential factor D0: {D0:.4e} cm²/s")

        # Plot Arrhenius plot
        plt.figure(figsize=(10, 6))
        plt.semilogy(inv_temps, d_values, 'ro', markersize=10, label='MD simulation data')

        # Add fitting line
        x_fit = np.linspace(min(inv_temps), max(inv_temps), 100)
        y_fit = np.exp(intercept + slope * x_fit)
        plt.semilogy(x_fit, y_fit, 'b-', linewidth=2,
                     label=f'Arrhenius fit:\nE_a = {Ea:.4f} eV\nD_0 = {D0:.4e} cm²/s\nR² = {r_squared:.4f}')

        plt.xlabel('1000/T (K$^{-1}$)', fontsize=14)
        plt.ylabel('Diffusion coefficient D (cm$^2$/s)', fontsize=14)
        plt.title('Arrhenius Plot of Proton Diffusion in Y-doped BaZrO3', fontsize=16)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=12)

        output_file = "moldyn/analysis/proton_diffusion_arrhenius.png"
        plt.savefig(output_file, dpi=300)
        print(f"Arrhenius plot saved to: {output_file}")
        plt.close()

        # Save activation energy results
        with open("moldyn/analysis/activation_energy.txt", 'w') as f:
            f.write(f"Activation energy: {Ea:.4f} eV\n")
            f.write(f"Pre-exponential factor D0: {D0:.4e} cm²/s\n")
            f.write(f"Fitting R² value: {r_squared:.4f}\n")
            f.write("\nTemperature dependence data:\n")
            f.write("Temperature(K)\tDiffusion coefficient(cm²/s)\n")
            for temp, d in diffusion_data:
                f.write(f"{temp}\t{d:.6e}\n")

        return Ea, D0
    else:
        print("Insufficient data points, cannot calculate activation energy")
        return None, None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Y-doped BaZrO3 Proton Diffusion MD Simulation')
    parser.add_argument('--cif', type=str, default='structure/bzy.cif',
                        help='CIF structure file path')
    parser.add_argument('--model', type=str, default='MACE_models/finetuned_MACE_run-345_stagetwo.model',
                        help='MACE model path')
    parser.add_argument('--temperature', '-T', type=int, default=800,
                        help='Simulation temperature (K)')
    parser.add_argument('--time', '-t', type=int, default=200000,
                        help='Simulation steps')
    parser.add_argument('--time_step', type=float, default=0.5,
                        help='MD time step (fs)')
    parser.add_argument('--save_interval', '-s', type=int, default=10,
                        help='Trajectory save interval (steps)')
    parser.add_argument('--analyze_only', '-a', action='store_true',
                        help='Only analyze existing trajectory file')
    parser.add_argument('--trajectory', type=str, default='moldyn/trajectories/bzy_md.xyz',
                        help='Trajectory file path to analyze')
    parser.add_argument('--skip_opt', action='store_true',
                        help='Skip structure optimization')
    parser.add_argument('--temperature_scan', action='store_true',
                        help='Scan different temperatures, calculate activation energy')
    parser.add_argument('--temp_range', type=str, default='600,700,800,900,1000',
                        help='Temperature scan range, comma separated (K)')

    args = parser.parse_args()

    if args.analyze_only:
        print(f"Only analyzing trajectory file: {args.trajectory}")
        analyze_proton_diffusion(
            args.trajectory,
            skip_frames=50,
            time_step=args.time_step,
            save_interval=args.save_interval
        )
    elif args.temperature_scan:
        # Parse temperature range
        temperatures = [int(t) for t in args.temp_range.split(',')]
        print(f"Scanning temperature range: {temperatures}")

        # Scan different temperatures, calculate activation energy
        analyze_temperature_dependence(
            args.cif,
            args.model,
            temperatures=temperatures,
            run_time=args.time,
            time_step=args.time_step,
            save_interval=args.save_interval
        )
    else:
        # Run normal single temperature simulation
        run_bzy_proton_diffusion(
            args.cif,
            args.model,
            temperature=args.temperature,
            run_time=args.time,
            skip_optimization=args.skip_opt,
            time_step=args.time_step,
            save_interval=args.save_interval
        )
