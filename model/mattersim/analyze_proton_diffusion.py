import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.constants import Boltzmann, electron_volt
from pathlib import Path
import tempfile
import glob
import re
from ase.io import read, write

import MDAnalysis as mda
from MDAnalysis.analysis import msd


def parse_args():
    """
    Parse command line arguments

    Args:
        None

    Returns:
        argparse.Namespace: Parsed arguments
    """

    parser = argparse.ArgumentParser(description='MatterSim MD proton diffusion analysis')
    parser.add_argument('--traj_dir', type=str, required=True,
                        help='Directory containing trajectory files')
    parser.add_argument('--pattern', type=str, default='md_*K.traj',
                        help='Pattern to match trajectory files')
    parser.add_argument('--proton_selection', type=str, default='name H',
                        help='MDAnalysis selection for protons')
    parser.add_argument('--proton_indices', type=str, default='',
                        help='Comma-separated proton indices (legacy compatibility)')
    parser.add_argument('--start_fraction', type=float, default=0.1,
                        help='Fraction of trajectory to skip at start')
    parser.add_argument('--start_time', type=int, default=None,
                        help='Start frame (backward compatibility)')
    parser.add_argument('--fit_range', type=str, default='0.3,0.8',
                        help='Fraction range for fitting (start,end)')
    parser.add_argument('--output_dir', type=str, default='./diffusion_analysis',
                        help='Output directory')
    parser.add_argument('--time_step', type=float, default=0.5,
                        help='Time step between frames in ps')
    parser.add_argument('--msd_type', type=str, default='xyz',
                        choices=['xyz', 'xy', 'yz', 'xz', 'x', 'y', 'z'],
                        help='MSD dimensionality')
    parser.add_argument('--use_fft', action='store_true',
                        help='Use FFT algorithm')
    return parser.parse_args()


def create_directories(output_dir):
    """
    Create output directories

    Args:
        output_dir (str): Base output directory

    Returns:
        None
    """

    dirs = [output_dir,
            f"{output_dir}/msd_plots",
            f"{output_dir}/diffusion_data",
            f"{output_dir}/temp"]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def extract_temperature(filename):
    """
    Extract temperature from filename (md_300K.traj -> 300)

    Args:
        filename (str): Trajectory filename

    Returns:    
        int: Extracted temperature in Kelvin, or None if not found
    """

    match = re.search(r'(\d+)K', filename)
    if match:
        return int(match.group(1))
    else:
        print(f"Warning: Could not extract temperature from {filename}")
        return None


def get_proton_indices_from_structure(traj_file, n_protons_expected=None):
    """
    Extract proton indices from trajectory file

    Args:
        traj_file (str): Path to trajectory file
        n_protons_expected (int, optional): Expected number of protons to return

    Returns:
        list: List of indices of hydrogen atoms, or None if error occurs
    """

    try:
        # Read first frame to get structure info
        atoms = read(traj_file, index=0)
        symbols = atoms.get_chemical_symbols()

        # Find all hydrogen atoms
        h_indices = [i for i, symbol in enumerate(symbols) if symbol == 'H']

        print(f"Found {len(h_indices)} hydrogen atoms in structure")

        if n_protons_expected and len(h_indices) >= n_protons_expected:
            # Take the last n_protons_expected H atoms (assuming they were added last)
            return h_indices[-n_protons_expected:]
        else:
            return h_indices

    except Exception as e:
        print(f"Error reading structure: {e}")
        return None


def calculate_msd_ase(traj_file, proton_indices, start_fraction=0.1, time_step=0.5):
    """
    Calculate MSD using ASE (fallback when MDAnalysis not available)

    Args:
        traj_file (str): Path to trajectory file
        proton_indices (list): List of indices of protons to analyze
        start_fraction (float): Fraction of trajectory to skip at start
        time_step (float): Time step between frames in ps

    Returns:
        tuple: (time_points, msd_values) where:
            time_points (np.ndarray): Time points for MSD calculation
            msd_values (np.ndarray): Calculated MSD values
    """

    try:
        # Read trajectory
        print(f"Reading trajectory: {traj_file}")
        trajectory = read(traj_file, index=':')
        n_frames = len(trajectory)
        print(f"Trajectory contains {n_frames} frames")

        if len(proton_indices) == 0:
            print("No proton indices provided")
            return None, None

        # Calculate start frame
        start_frame = int(n_frames * start_fraction)
        print(f"Using frames {start_frame} to {n_frames-1}")

        # Extract proton positions
        n_protons = len(proton_indices)
        n_frames_used = n_frames - start_frame
        positions = np.zeros((n_frames_used, n_protons, 3))

        for i, frame_idx in enumerate(range(start_frame, n_frames)):
            atoms = trajectory[frame_idx]
            for j, p_idx in enumerate(proton_indices):
                if p_idx < len(atoms):
                    positions[i, j] = atoms.positions[p_idx]
                else:
                    print(f"Warning: Proton index {p_idx} out of range")
                    return None, None

        # Calculate MSD
        msd_values = []
        time_points = []

        for dt in range(1, n_frames_used // 2):  # Use up to half the trajectory
            msd_sum = 0
            count = 0

            for start_idx in range(n_frames_used - dt):
                end_idx = start_idx + dt

                # Calculate displacement for all protons
                displacement = positions[end_idx] - positions[start_idx]

                # Handle periodic boundary conditions (simplified)
                # This is a basic implementation - you might need more sophisticated PBC handling

                # Calculate squared displacement
                sq_displacement = np.sum(displacement**2, axis=1)
                msd_sum += np.mean(sq_displacement)
                count += 1

            if count > 0:
                msd_values.append(msd_sum / count)
                time_points.append(dt * time_step)

        return np.array(time_points), np.array(msd_values)

    except Exception as e:
        print(f"Error in ASE MSD calculation: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def calculate_msd_from_trajectory(traj_file, args, temp_dir):
    """
    Calculate MSD from a single trajectory file

    Args:
        traj_file (str): Path to trajectory file
        args (argparse.Namespace): Parsed command line arguments
        temp_dir (str): Temporary directory for intermediate files

    Returns:
        tuple: (time_points, msd_values) where:
            time_points (np.ndarray): Time points for MSD calculation
            msd_values (np.ndarray): Calculated MSD values
    """

    print(f"Processing {traj_file}...")

    # Parse proton indices if provided
    proton_indices = []
    if args.proton_indices:
        try:
            proton_indices = [int(i.strip()) for i in args.proton_indices.split(',') if i.strip()]
            print(f"Using specific proton indices: {proton_indices}")
        except ValueError:
            print(f"Error parsing proton indices: {args.proton_indices}")
            proton_indices = []

    # Auto-detect proton indices if not provided
    if not proton_indices and not args.proton_indices:
        proton_indices = get_proton_indices_from_structure(traj_file)
        if proton_indices:
            print(f"Auto-detected proton indices: {proton_indices}")

    # Use start_fraction, but handle legacy start_time parameter
    start_frac = args.start_fraction
    if args.start_time is not None and args.start_time > 0:
        # Convert start_time (frame number) to fraction
        try:
            total_frames = len(read(traj_file, index=':'))
            start_frac = args.start_time / total_frames
            print(f"Converted start_time {args.start_time} to start_fraction {start_frac:.3f}")
        except:
            print("Could not convert start_time to start_fraction, using default")

    # Try MDAnalysis first, fallback to ASE if it fails
    try:
        return calculate_msd_mdanalysis(traj_file, proton_indices, start_frac,
                                        args.time_step, temp_dir, args)
    except Exception as e:
        print(f"MDAnalysis failed: {e}, falling back to ASE")

    # Use ASE-based calculation as fallback
    if proton_indices:
        return calculate_msd_ase(traj_file, proton_indices, start_frac, args.time_step)
    else:
        return None, None


def calculate_msd_mdanalysis(traj_file, proton_indices, start_fraction, time_step, temp_dir, args):
    """
    Calculate MSD using MDAnalysis

    Args:
        traj_file (str): Path to trajectory file
        proton_indices (list): List of indices of protons to analyze
        start_fraction (float): Fraction of trajectory to skip at start
        time_step (float): Time step between frames in ps
        temp_dir (str): Temporary directory for intermediate files
        args (argparse.Namespace): Parsed command line arguments

    Returns:
        tuple: (time_points, msd_values) where:
            time_points (np.ndarray): Time points for MSD calculation
            msd_values (np.ndarray): Calculated MSD values
    """

    # Convert ASE trajectory to XYZ if needed
    if traj_file.endswith('.traj'):
        xyz_file = convert_ase_to_mdanalysis(traj_file, temp_dir)
    else:
        xyz_file = traj_file

    # Load trajectory with MDAnalysis
    u = mda.Universe(xyz_file)
    print(f"Loaded trajectory with {len(u.trajectory)} frames, {len(u.atoms)} atoms")

    # Select protons using multiple strategies
    protons = None

    # Strategy 1: Use provided selection string
    if hasattr(args, 'proton_selection') and args.proton_selection != 'name H':
        try:
            protons = u.select_atoms(args.proton_selection)
            print(f"Selected {len(protons)} atoms using: {args.proton_selection}")
        except Exception as e:
            print(f"Failed to use proton_selection '{args.proton_selection}': {e}")

    # Strategy 2: Use specific indices if provided
    if (protons is None or len(protons) == 0) and proton_indices:
        try:
            # Filter indices to only include valid ones
            valid_indices = [i for i in proton_indices if i < len(u.atoms)]
            if valid_indices:
                protons = u.atoms[valid_indices]
                print(f"Selected {len(protons)} atoms using indices: {valid_indices}")
            else:
                print(f"No valid proton indices found (max index: {len(u.atoms)-1})")
        except Exception as e:
            print(f"Failed to select by indices: {e}")

    # Strategy 3: Default hydrogen selection with fallbacks
    if protons is None or len(protons) == 0:
        selection_strategies = [
            'name H',
            'name H*',
            'type H*',
            'mass < 2.0',
            'element H'
        ]

        for strategy in selection_strategies:
            try:
                protons = u.select_atoms(strategy)
                if len(protons) > 0:
                    print(f"Selected {len(protons)} atoms using fallback: {strategy}")
                    break
            except:
                continue

    if protons is None or len(protons) == 0:
        print(f"Warning: No protons found with any selection strategy")
        print(f"Available atom names: {set(u.atoms.names)}")
        return None, None

    # Calculate start frame
    n_frames = len(u.trajectory)
    start_frame = int(n_frames * start_fraction)

    if start_frame >= n_frames - 5:  # Ensure at least 5 frames for analysis
        start_frame = max(0, n_frames - 10)
        print(f"Adjusted start frame to {start_frame} to ensure sufficient data")

    print(f"Using frames {start_frame} to {n_frames-1} ({n_frames-start_frame} frames)")

    # Set up MSD analysis
    msd_analysis = msd.EinsteinMSD(protons,
                                   select='all',
                                   msd_type=args.msd_type,
                                   fft=args.use_fft)

    # Run analysis on selected frames
    msd_analysis.run(start=start_frame)

    # Get results
    time_points = np.arange(len(msd_analysis.results.timeseries)) * time_step
    msd_values = msd_analysis.results.timeseries

    print(f"MSD calculation completed: {len(time_points)} time points")

    return time_points, msd_values


def convert_ase_to_mdanalysis(traj_file, temp_dir):
    """
    Convert ASE trajectory to XYZ format for MDAnalysis

    Args:
        traj_file (str): Path to ASE trajectory file
        temp_dir (str): Temporary directory for intermediate files

    Returns:
        str: Path to temporary XYZ file
    """

    # Read ASE trajectory
    atoms_list = read(traj_file, index=':')

    # Create temporary XYZ file
    xyz_file = os.path.join(temp_dir, f"temp_{os.path.basename(traj_file)}.xyz")

    # Write XYZ trajectory
    write(xyz_file, atoms_list)

    return xyz_file


def linear_fit(x, a, b):
    """Linear function for MSD fitting"""
    return a * x + b


def fit_diffusion_coefficient(time_points, msd_values, fit_range='0.3,0.8', dimensionality='3d'):
    """
    Fit MSD data to extract diffusion coefficient

    Args:
        time_points (np.ndarray): Time points for MSD calculation
        msd_values (np.ndarray): Calculated MSD values
        fit_range (str): Fraction range for fitting (start,end)
        dimensionality (str): Dimensionality of the system ('3d', 'xy', 'yz', 'xz', '1d')

    Returns:
        tuple: (D_cm2_s, D_err_cm2_s, slope, slope_err) where:
            D_cm2_s (float): Diffusion coefficient in cm²/s
            D_err_cm2_s (float): Error in diffusion coefficient
            slope (float): Fitted slope in Å²/ps
            slope_err (float): Error in fitted slope
    """

    # Parse fit range
    try:
        start_frac, end_frac = map(float, fit_range.split(','))
    except:
        start_frac, end_frac = 0.3, 0.8
        print(f"Using default fit range: {start_frac} to {end_frac}")

    # Use specified range of data for fitting
    n_points = len(time_points)
    start_idx = int(n_points * start_frac)
    end_idx = int(n_points * end_frac)

    if start_idx >= end_idx or end_idx > n_points:
        print("Invalid fit range, using middle 50% of data")
        start_idx = n_points // 4
        end_idx = 3 * n_points // 4

    t_fit = time_points[start_idx:end_idx]
    msd_fit = msd_values[start_idx:end_idx]

    print(f"Fitting MSD using {len(t_fit)} points from t={t_fit[0]:.1f} to t={t_fit[-1]:.1f} ps")

    # Linear fit
    try:
        popt, pcov = curve_fit(linear_fit, t_fit, msd_fit)
        slope = popt[0]
        slope_err = np.sqrt(pcov[0, 0])

        # Convert to diffusion coefficient
        # MSD = 2*n*D*t, where n is dimensionality
        if dimensionality == '3d' or dimensionality == 'xyz':
            factor = 6.0
        elif dimensionality in ['xy', 'yz', 'xz']:
            factor = 4.0
        else:  # 1D
            factor = 2.0

        D = slope / factor  # Å²/ps
        D_err = slope_err / factor

        # Convert to cm²/s
        D_cm2_s = D * 1e-4  # 1 Å²/ps = 1e-4 cm²/s
        D_err_cm2_s = D_err * 1e-4

        print(f"Fitted slope: {slope:.2e} ± {slope_err:.2e} Å²/ps")
        print(f"Diffusion coefficient: {D_cm2_s:.2e} ± {D_err_cm2_s:.2e} cm²/s")

        return D_cm2_s, D_err_cm2_s, slope, slope_err

    except Exception as e:
        print(f"Error in fitting: {e}")
        return None, None, None, None


def plot_msd(time_points, msd_values, temperature, output_dir, fit_params=None, fit_range='0.3,0.8'):
    """
    Plot MSD vs time

    Args:
        time_points (np.ndarray): Time points for MSD calculation
        msd_values (np.ndarray): Calculated MSD values
        temperature (int): Temperature in Kelvin
        output_dir (str): Output directory for plots
        fit_params (tuple): Fitting parameters (D, D_err, slope, slope_err)
        fit_range (str): Fraction range for fitting (start,end)

    Returns:
        str: Path to saved plot file
    """

    plt.figure(figsize=(10, 8))
    plt.plot(time_points, msd_values, 'b-', linewidth=2, label='MSD data')

    if fit_params and fit_params[0] is not None:
        D, D_err, slope, slope_err = fit_params

        # Parse fit range and plot fit line
        try:
            start_frac, end_frac = map(float, fit_range.split(','))
        except:
            start_frac, end_frac = 0.3, 0.8

        n_points = len(time_points)
        start_idx = int(n_points * start_frac)
        end_idx = int(n_points * end_frac)

        t_fit = time_points[start_idx:end_idx]
        msd_fit = slope * t_fit + (msd_values[start_idx] - slope * t_fit[0])
        plt.plot(t_fit, msd_fit, 'r--', linewidth=2,
                 label=f'Linear fit: D = {D:.2e}±{D_err:.2e} cm²/s')

        # Mark fit region
        plt.axvspan(t_fit[0], t_fit[-1], alpha=0.2, color='red', label='Fit region')

    plt.xlabel('Time (ps)', fontsize=14)
    plt.ylabel('MSD (Å²)', fontsize=14)
    plt.title(f'Proton MSD at {temperature}K', fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plot_file = f"{output_dir}/msd_plots/msd_{temperature}K.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()

    return plot_file


def arrhenius_fit(T, D0, Ea):
    """
    Arrhenius equation: D = D0 * exp(-Ea / (kB * T))

    Args:
        T (np.ndarray): Temperature in Kelvin
        D0 (float): Pre-exponential factor (cm²/s)
        Ea (float): Activation energy in eV

    Returns:
        np.ndarray: Diffusion coefficient at temperature T
    """

    kB_eV = 8.617e-5  # Boltzmann constant in eV/K
    return D0 * np.exp(-Ea / (kB_eV * T))


def plot_arrhenius(temperatures, diffusion_coeffs, errors, output_dir):
    """
    Plot Arrhenius plot and fit activation energy

    Args:
        temperatures (list): List of temperatures in Kelvin
        diffusion_coeffs (list): List of diffusion coefficients in cm²/s
        errors (list): List of errors in diffusion coefficients
        output_dir (str): Output directory for plots

    Returns:
        dict: Fitting results with keys 'D0', 'D0_err', 'Ea', 'Ea_err'
    """

    # Convert to numpy arrays
    T = np.array(temperatures)
    D = np.array(diffusion_coeffs)
    D_err = np.array(errors)

    # Remove any invalid data points
    valid_mask = (D > 0) & np.isfinite(D) & np.isfinite(D_err)
    T = T[valid_mask]
    D = D[valid_mask]
    D_err = D_err[valid_mask]

    if len(T) < 2:
        print("Warning: Not enough valid data points for Arrhenius fit")
        return None

    # Arrhenius plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Linear scale plot
    ax1.errorbar(T, D, yerr=D_err, fmt='bo', markersize=8, capsize=5)
    ax1.set_xlabel('Temperature (K)', fontsize=14)
    ax1.set_ylabel('Diffusion Coefficient (cm²/s)', fontsize=14)
    ax1.set_title('Diffusion vs Temperature', fontsize=16)
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')

    # Arrhenius plot (log D vs 1/T)
    inv_T = 1000 / T  # Use 1000/T for better units
    log_D = np.log(D)
    log_D_err = D_err / D  # Error propagation for log

    ax2.errorbar(inv_T, log_D, yerr=log_D_err, fmt='ro', markersize=8, capsize=5)

    # Fit Arrhenius equation
    try:
        # Use curve_fit on original scale
        popt, pcov = curve_fit(arrhenius_fit, T, D,
                               p0=[1e-4, 0.5],
                               sigma=D_err,
                               absolute_sigma=True,
                               maxfev=5000)

        D0, Ea = popt
        D0_err, Ea_err = np.sqrt(np.diag(pcov))

        # Plot fit
        T_fit = np.linspace(T.min(), T.max(), 100)
        D_fit = arrhenius_fit(T_fit, D0, Ea)
        ax1.plot(T_fit, D_fit, 'r-', linewidth=2,
                 label=f'Arrhenius fit\nEa = {Ea:.3f}±{Ea_err:.3f} eV\nD₀ = {D0:.2e} cm²/s')

        # Linear fit on Arrhenius plot
        inv_T_fit = 1000 / T_fit
        log_D_fit = np.log(arrhenius_fit(T_fit, D0, Ea))
        ax2.plot(inv_T_fit, log_D_fit, 'r-', linewidth=2)

        ax1.legend(fontsize=12)

        fit_results = {'D0': D0, 'D0_err': D0_err, 'Ea': Ea, 'Ea_err': Ea_err}

        print(f"Arrhenius fit results:")
        print(f"  Activation Energy: {Ea:.3f} ± {Ea_err:.3f} eV")
        print(f"  Pre-exponential: {D0:.2e} ± {D0_err:.2e} cm²/s")

    except Exception as e:
        print(f"Error in Arrhenius fitting: {e}")
        fit_results = None

    ax2.set_xlabel('1000/T (K⁻¹)', fontsize=14)
    ax2.set_ylabel('ln(D)', fontsize=14)
    ax2.set_title('Arrhenius Plot', fontsize=16)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    plot_file = f"{output_dir}/diffusion_data/arrhenius_plot.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()

    return fit_results


def save_results(results, output_dir, fit_range):
    """
    Save analysis results to files

    Args:
        results (dict): Analysis results containing diffusion data and Arrhenius fit
        output_dir (str): Output directory for results
        fit_range (str): Fraction range used for fitting (start,end)

    Returns:
        None
    """

    data_dir = f"{output_dir}/diffusion_data"

    # Save diffusion coefficients
    with open(f"{data_dir}/diffusion_coefficients.txt", 'w') as f:
        f.write("# Temperature(K) D(cm²/s) D_error(cm²/s)\n")
        for temp, D, D_err in results['diffusion_data']:
            f.write(f"{temp} {D:.6e} {D_err:.6e}\n")

    # Save Arrhenius fit results
    if results['arrhenius_fit']:
        with open(f"{data_dir}/arrhenius_parameters.txt", 'w') as f:
            fit = results['arrhenius_fit']
            f.write("# Arrhenius fit results\n")
            f.write(f"# D = D0 * exp(-Ea / (kB * T))\n")
            f.write(f"Pre-exponential D0 = {fit['D0']:.6e} ± {fit['D0_err']:.6e} cm²/s\n")
            f.write(f"Activation energy Ea = {fit['Ea']:.6f} ± {fit['Ea_err']:.6f} eV\n")

    # Create summary report
    with open(f"{output_dir}/analysis_summary.txt", 'w') as f:
        f.write("MatterSim Proton Diffusion Analysis Summary\n")
        f.write("=" * 50 + "\n\n")

        f.write(f"Fitting parameters:\n")
        f.write(f"  Fit range: {fit_range}\n")
        f.write(f"  Number of temperatures: {len(results['diffusion_data'])}\n\n")

        f.write("Diffusion Coefficients:\n")
        f.write("-" * 25 + "\n")
        for temp, D, D_err in results['diffusion_data']:
            f.write(f"{temp:4d}K: D = {D:.2e} ± {D_err:.2e} cm²/s\n")

        if results['arrhenius_fit']:
            fit = results['arrhenius_fit']
            f.write(f"\nArrhenius Analysis:\n")
            f.write("-" * 20 + "\n")
            f.write(f"Activation Energy: {fit['Ea']:.3f} ± {fit['Ea_err']:.3f} eV\n")
            f.write(f"Pre-exponential: {fit['D0']:.2e} ± {fit['D0_err']:.2e} cm²/s\n")


def main():
    """
    Main analysis function
    """

    args = parse_args()

    print("MatterSim Proton Diffusion Analysis")
    print("=" * 40)
    print(f"Trajectory directory: {args.traj_dir}")
    print(f"Pattern: {args.pattern}")
    print(f"Proton indices: {args.proton_indices}")
    print(f"Start fraction: {args.start_fraction}")
    print(f"Time step: {args.time_step} ps")
    print(f"Fit range: {args.fit_range}")

    # Create output directories
    create_directories(args.output_dir)
    temp_dir = f"{args.output_dir}/temp"

    # Find trajectory files
    traj_pattern = os.path.join(args.traj_dir, args.pattern)
    traj_files = glob.glob(traj_pattern)

    if not traj_files:
        print(f"No trajectory files found matching pattern: {traj_pattern}")
        return

    print(f"\nFound {len(traj_files)} trajectory files:")
    for f in sorted(traj_files):
        print(f"  {os.path.basename(f)}")

    # Process each trajectory
    results = {'diffusion_data': [], 'arrhenius_fit': None}

    for traj_file in sorted(traj_files):
        temperature = extract_temperature(traj_file)
        if temperature is None:
            continue

        print(f"\n" + "="*50)
        print(f"Processing temperature: {temperature}K")
        print("="*50)

        # Calculate MSD
        time_points, msd_values = calculate_msd_from_trajectory(traj_file, args, temp_dir)

        if time_points is None or msd_values is None:
            print(f"Failed to calculate MSD for {temperature}K")
            continue

        print(f"MSD calculated: {len(time_points)} time points")

        # Fit diffusion coefficient
        fit_params = fit_diffusion_coefficient(time_points, msd_values,
                                               args.fit_range, args.msd_type)

        if fit_params[0] is not None:
            D, D_err, slope, slope_err = fit_params
            results['diffusion_data'].append((temperature, D, D_err))

            # Plot MSD
            plot_msd(time_points, msd_values, temperature, args.output_dir,
                     fit_params, args.fit_range)

            print(f"Result: T = {temperature}K, D = {D:.2e} ± {D_err:.2e} cm²/s")
        else:
            print(f"Failed to fit diffusion coefficient for T = {temperature}K")

    print(f"\n" + "="*50)
    print("Summary of Results")
    print("="*50)

    if len(results['diffusion_data']) == 0:
        print("No successful diffusion coefficient calculations!")
        return

    for temp, D, D_err in results['diffusion_data']:
        print(f"T = {temp:4d}K: D = {D:.2e} ± {D_err:.2e} cm²/s")

    # Arrhenius analysis
    if len(results['diffusion_data']) >= 2:
        print(f"\nPerforming Arrhenius analysis with {len(results['diffusion_data'])} data points...")

        temperatures = [item[0] for item in results['diffusion_data']]
        diffusion_coeffs = [item[1] for item in results['diffusion_data']]
        errors = [item[2] for item in results['diffusion_data']]

        arrhenius_results = plot_arrhenius(temperatures, diffusion_coeffs, errors, args.output_dir)
        results['arrhenius_fit'] = arrhenius_results

        if arrhenius_results:
            print(f"Arrhenius fit successful!")
            print(f"  Activation Energy: {arrhenius_results['Ea']:.3f} ± {arrhenius_results['Ea_err']:.3f} eV")
        else:
            print("Arrhenius fitting failed")
    else:
        print("Warning: Need at least 2 temperature points for Arrhenius analysis")

    # Save results
    save_results(results, args.output_dir, args.fit_range)

    print(f"\nAnalysis complete! Results saved to: {args.output_dir}")
    print("Check the following files:")
    print(f"  - analysis_summary.txt")
    print(f"  - msd_plots/")
    print(f"  - diffusion_data/arrhenius_plot.png")
    print(f"  - diffusion_data/")


if __name__ == "__main__":
    main()
