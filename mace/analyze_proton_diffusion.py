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

import MDAnalysis as mda
from MDAnalysis.analysis import msd

from ase.io import read, write


def parse_args():
    """
    Parse command line arguments

    Args:
        None

    Returns:
        argparse.Namespace: Parsed command line arguments
    fitting parameters, and output directories. The arguments include:
        - `traj_dir`: Directory containing trajectory files
        - `pattern`: Pattern to match trajectory files (default: 'md_*K.traj')
        - `proton_selection`: MDAnalysis selection string for protons (default: 'name H')
        - `proton_indices`: Comma-separated indices of protons (legacy support)
        - `start_fraction`: Fraction of trajectory to skip at the start (default: 0.1)
        - `fit_range`: Fraction range for MSD fitting (default: '0.3,0.8')
        - `output_dir`: Directory to save output files (default: './diffusion_analysis')
        - `time_step`: Time step between frames in ps (default: 0.5)
        - `msd_type`: Type of MSD to calculate (default: 'xyz', options: 'xyz', 'xy', 'yz', 'xz', 'x', 'y', 'z')
        - `use_fft`: Use FFT algorithm for MSD calculation (default: False)
        - `min_fit_points`: Minimum number of points required for fitting (default: 10)
    The function also includes legacy support for the `start_time` parameter, which is converted to a fraction.
    """

    parser = argparse.ArgumentParser(description='MACE MD proton diffusion analysis')

    parser.add_argument('--traj_dir', type=str, required=True,
                        help='Directory containing trajectory files')
    parser.add_argument('--pattern', type=str, default='md_*K.traj',
                        help='Pattern to match trajectory files')
    parser.add_argument('--proton_selection', type=str, default='name H',
                        help='MDAnalysis selection for protons')
    parser.add_argument('--proton_indices', type=str, default='',
                        help='Comma-separated proton indices (converted to selection)')
    parser.add_argument('--start_fraction', type=float, default=0.1,
                        help='Fraction of trajectory to skip at start (default: 0.1 = 10%)')
    parser.add_argument('--fit_range', type=str, default='0.3,0.8',
                        help='Fraction range for MSD fitting (start,end), e.g., "0.3,0.8"')
    parser.add_argument('--output_dir', type=str, default='./diffusion_analysis',
                        help='Output directory')
    parser.add_argument('--time_step', type=float, default=0.5,
                        help='Time step between frames in ps')
    parser.add_argument('--msd_type', type=str, default='xyz',
                        choices=['xyz', 'xy', 'yz', 'xz', 'x', 'y', 'z'],
                        help='MSD dimensionality')
    parser.add_argument('--use_fft', action='store_true',
                        help='Use FFT algorithm (requires tidynamics)')
    parser.add_argument('--min_fit_points', type=int, default=10,
                        help='Minimum number of points required for fitting')

    # Legacy compatibility
    parser.add_argument('--start_time', type=int, default=0,
                        help='Legacy: Starting frame (converted to fraction)')

    return parser.parse_args()


def create_directories(output_dir):
    """
    Create output directories

    Args:
        output_dir (str): Base output directory

    Returns:
        None
    """

    dirs = [output_dir, f"{output_dir}/msd_plots", f"{output_dir}/diffusion_data", f"{output_dir}/temp"]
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
        print(f"Warning: Cannot extract temperature from {filename}")
        return None


def convert_trajectory_format(traj_file, temp_dir):
    """
    Convert trajectory to format compatible with MDAnalysis

    Args:
        traj_file (str): Input trajectory file path
        temp_dir (str): Temporary directory for conversion

    Returns:
        str: Path to converted trajectory file in XYZ format, or None if conversion fails
    """

    base_name = Path(traj_file).stem
    xyz_file = os.path.join(temp_dir, f"{base_name}.xyz")

    try:
        # Read trajectory
        atoms_list = read(traj_file, index=':')

        # Convert to XYZ (most reliable format for MDAnalysis)
        write(xyz_file, atoms_list, format='xyz')

        print(f"  Converted {len(atoms_list)} frames to XYZ format")
        return xyz_file
    except Exception as e:
        print(f"  Conversion failed: {e}")
        return None


def parse_fit_range(fit_range_str):
    """
    Parse fit range string and validate

    Args:
        fit_range_str (str): Fit range string in format 'start,end'

    Returns:
        tuple: (start_fraction, end_fraction) as floats
    """

    try:
        start_frac, end_frac = map(float, fit_range_str.split(','))

        # Validate range
        if start_frac < 0 or end_frac > 1 or start_frac >= end_frac:
            raise ValueError("Invalid range values")

        return start_frac, end_frac
    except Exception as e:
        print(f"Error parsing fit range '{fit_range_str}': {e}")
        print("Using default range: 0.3 to 0.8")
        return 0.3, 0.8


def analyze_single_trajectory(traj_file, proton_selection, start_fraction, time_step,
                              msd_type, use_fft, fit_range, min_fit_points, temp_dir):
    """
    Analyze single trajectory using MDAnalysis

    Args:
        traj_file (str): Path to trajectory file
        proton_selection (str): MDAnalysis selection string for protons
        start_fraction (float): Fraction of trajectory to skip at start
        time_step (float): Time step between frames in ps
        msd_type (str): Type of MSD to calculate ('xyz', 'xy', 'yz', 'xz', 'x', 'y', 'z')
        use_fft (bool): Use FFT algorithm for MSD calculation
        fit_range (str): Fraction range for MSD fitting (start,end)
        min_fit_points (int): Minimum number of points required for fitting
        temp_dir (str): Temporary directory for conversions

    Returns:
        tuple: (temperature, diffusion_coefficient, error, timeseries, fit_quality)
    """

    temperature = extract_temperature(os.path.basename(traj_file))
    if temperature is None:
        print(f"Warning: Cannot extract temperature from {traj_file}")
        return None, None, None, None, None

    print(f"\nAnalyzing {temperature}K trajectory: {traj_file}")

    try:
        # Convert trajectory format if needed
        if traj_file.endswith('.traj'):
            converted_file = convert_trajectory_format(traj_file, temp_dir)
            if converted_file is None:
                return temperature, None, None, None, None
        else:
            converted_file = traj_file

        # Load with MDAnalysis
        u = mda.Universe(converted_file)
        print(f"  Loaded {len(u.trajectory)} frames with {len(u.atoms)} atoms")

        # Select protons with multiple fallback strategies
        protons = select_protons_robust(u, proton_selection)

        if len(protons) == 0:
            print(f"  Error: No protons found with any selection strategy")
            print(f"  Available atom names: {set(u.atoms.names)}")
            return temperature, None, None, None, None

        print(f"  Selected {len(protons)} protons")

        # Calculate start_frame based on fraction
        total_frames = len(u.trajectory)
        start_frame = int(total_frames * start_fraction)

        # Ensure we have enough frames for analysis
        effective_frames = total_frames - start_frame
        if effective_frames < min_fit_points:
            print(f"  Warning: Only {effective_frames} frames available after skipping {start_fraction*100:.1f}%")
            # Reduce start fraction to ensure at least min_fit_points frames
            start_frame = max(0, total_frames - min_fit_points)
            effective_frames = total_frames - start_frame
            actual_fraction = start_frame / total_frames if total_frames > 0 else 0
            print(f"  Adjusted to skip {actual_fraction*100:.1f}% ({start_frame} frames)")

        print(f"  Using frames {start_frame} to {total_frames-1} ({effective_frames} frames)")

        # Calculate MSD using MDAnalysis
        msd_analyzer = msd.EinsteinMSD(
            protons,
            msd_type=msd_type,
            fft=use_fft
        )

        # Run analysis
        print(f"  Running MSD analysis from frame {start_frame}...")
        msd_analyzer.run(start=start_frame, stop=None, step=1, verbose=True)

        # Extract results
        timeseries = msd_analyzer.results.timeseries
        n_frames = msd_analyzer.n_frames

        print(
            f"  MSD analysis completed: {n_frames} frames, timeseries length: {len(timeseries) if timeseries is not None else 'None'}")

        # Debug: print first few MSD values
        if timeseries is not None and len(timeseries) > 0:
            print(f"  First few MSD values: {timeseries[:min(5, len(timeseries))]}")

        if n_frames < min_fit_points or timeseries is None or len(timeseries) < min_fit_points:
            print(f"  Error: Insufficient data for analysis (need at least {min_fit_points} points)")
            return temperature, None, None, None, None

        # Fit diffusion coefficient
        D, D_error, fit_quality = fit_diffusion_coefficient(timeseries, time_step, msd_type, fit_range, min_fit_points)

        if D is None:
            print("  Error: Diffusion fit failed")
            return temperature, None, None, None, None

        # Convert units
        D_cm2s = D * 1e-4  # Å²/ps to cm²/s
        D_error_cm2s = D_error * 1e-4

        print(f"  Diffusion coefficient: {D_cm2s:.2e} ± {D_error_cm2s:.2e} cm²/s")
        print(f"  Fit quality (R²): {fit_quality:.4f}")

        return temperature, D, D_error, timeseries, fit_quality

    except Exception as e:
        print(f"  Analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return temperature, None, None, None, None


def select_protons_robust(universe, proton_selection):
    """Robust proton selection with multiple fallback strategies"""

    # Strategy 1: Use provided selection string
    if proton_selection != 'name H':
        try:
            protons = universe.select_atoms(proton_selection)
            if len(protons) > 0:
                print(f"  Selected {len(protons)} protons using: {proton_selection}")
                return protons
        except Exception as e:
            print(f"  Failed to use proton_selection '{proton_selection}': {e}")

    # Strategy 2-6: Fallback selections
    fallback_strategies = [
        'name H',
        'name H*',
        'type H*',
        'mass < 2.0',
        'element H'
    ]

    for strategy in fallback_strategies:
        try:
            protons = universe.select_atoms(strategy)
            if len(protons) > 0:
                print(f"  Selected {len(protons)} protons using fallback: {strategy}")
                return protons
        except Exception as e:
            continue

    # Return empty selection if all strategies fail
    return universe.select_atoms('index -1')  # Empty selection


def fit_diffusion_coefficient(msd_values, time_step, msd_type, fit_range, min_fit_points):
    """
    Enhanced diffusion coefficient fitting with configurable range

    Args:
        msd_values (np.ndarray): Mean square displacement values
        time_step (float): Time step in ps
        msd_type (str): Type of MSD ('xyz', 'xy', 'yz', 'xz', 'x', 'y', 'z')
        fit_range (str): Fraction range for fitting, e.g., '0.3,0.8'
        min_fit_points (int): Minimum number of points required for fitting

    Returns:
        tuple: (diffusion_coefficient, error, fit_quality)    
    """

    try:
        n_points = len(msd_values)
        print(f"    Fitting diffusion: {n_points} data points")

        if n_points < min_fit_points:
            print(f"    Error: Too few points for fitting ({n_points} < {min_fit_points})")
            return None, None, None

        # Parse fit range
        start_frac, end_frac = parse_fit_range(fit_range)

        # Calculate fitting indices
        start_idx = max(1, int(n_points * start_frac))
        end_idx = min(n_points, int(n_points * end_frac))

        # Ensure we have at least min_fit_points for fitting
        if end_idx - start_idx < min_fit_points:
            print(f"    Warning: Fit range too small, adjusting...")
            # Try to expand the range while keeping it reasonable
            center = (start_idx + end_idx) // 2
            half_range = max(min_fit_points // 2, 5)
            start_idx = max(1, center - half_range)
            end_idx = min(n_points, center + half_range)

            if end_idx - start_idx < min_fit_points:
                # Last resort: use all data except first point
                start_idx = 1
                end_idx = n_points

        # Time array and MSD data for fitting
        time_array = np.arange(start_idx, end_idx) * time_step
        msd_fit_data = msd_values[start_idx:end_idx]

        print(
            f"    Using fit range: {start_idx/n_points*100:.1f}% to {end_idx/n_points*100:.1f}% (frames {start_idx} to {end_idx-1})")
        print(f"    Time range: {time_array[0]:.2f} to {time_array[-1]:.2f} ps")
        print(f"    MSD range: {msd_fit_data[0]:.6f} to {msd_fit_data[-1]:.6f} Å²")

        # Remove any NaN or inf values
        valid_mask = np.isfinite(time_array) & np.isfinite(msd_fit_data) & (msd_fit_data >= 0)
        time_array = time_array[valid_mask]
        msd_fit_data = msd_fit_data[valid_mask]

        if len(time_array) < 3:
            print(f"    Error: Too few valid points after filtering ({len(time_array)})")
            return None, None, None

        # Dimensionality factor
        dim_factor = get_dimensionality_factor(msd_type)
        print(f"    Dimensionality factor: {dim_factor}")

        # Fit diffusion coefficient
        D, D_error, r_squared = perform_diffusion_fit(time_array, msd_fit_data, dim_factor)

        return D, D_error, r_squared

    except Exception as e:
        print(f"    Fit error: {e}")
        return None, None, None


def get_dimensionality_factor(msd_type):
    """
    Get dimensionality factor for MSD fitting

    Args:
        msd_type (str): Type of MSD ('xyz', 'xy', 'yz', 'xz', 'x', 'y', 'z')

    Returns:
        int: Dimensionality factor (1 for 1D, 2 for 2D, 3 for 3D)   
    """

    if msd_type == 'xyz':
        return 3
    elif msd_type in ['xy', 'yz', 'xz']:
        return 2
    else:  # x, y, z
        return 1


def perform_diffusion_fit(time_array, msd_fit_data, dim_factor):
    """
    Perform the actual diffusion coefficient fitting

    Args:
        time_array (np.ndarray): Time array for fitting
        msd_fit_data (np.ndarray): MSD data for fitting
        dim_factor (int): Dimensionality factor (1, 2, or 3)

    Returns:
        tuple: (diffusion_coefficient, error, r_squared)
    """

    # Linear model: MSD = 2*d*D*t
    def linear_model(t, D):
        return 2 * dim_factor * D * t

    # Method 1: Curve fitting with bounds
    try:
        popt, pcov = curve_fit(linear_model, time_array, msd_fit_data,
                               bounds=(0, np.inf), maxfev=5000)
        D = popt[0]
        D_error = np.sqrt(pcov[0, 0])

        # Calculate R-squared for fit quality
        y_pred = linear_model(time_array, D)
        ss_res = np.sum((msd_fit_data - y_pred) ** 2)
        ss_tot = np.sum((msd_fit_data - np.mean(msd_fit_data)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

        print(f"    Curve fit results: D = {D:.6e} Å²/ps, R² = {r_squared:.6f}")

        if r_squared > 0.8:  # Good fit
            return D, D_error, r_squared
        else:
            print(f"    Warning: Poor fit quality (R² = {r_squared:.4f}), trying alternative method")

    except Exception as fit_error:
        print(f"    Curve fit failed: {fit_error}")

    # Method 2: Fallback to linear regression through origin
    try:
        # Force fit through origin: MSD = slope * t
        slope = np.sum(time_array * msd_fit_data) / np.sum(time_array**2)
        D = slope / (2 * dim_factor)

        # Estimate error
        y_pred = slope * time_array
        residuals = msd_fit_data - y_pred
        mse = np.mean(residuals**2)
        D_error = np.sqrt(mse / np.sum(time_array**2)) / (2 * dim_factor)

        # Calculate R-squared
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((msd_fit_data - np.mean(msd_fit_data))**2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

        print(f"    Linear regression fit: D = {D:.6e} Å²/ps, R² = {r_squared:.6f}")
        return D, D_error, r_squared

    except Exception as e:
        print(f"    All fitting methods failed: {e}")
        return None, None, None


def plot_individual_msd(temperature, timeseries, time_step, D, D_error, fit_quality,
                        fit_range, msd_type, output_dir):
    """
    Plot individual MSD curve with fit visualization

    Args:
        temperature (int): Temperature in Kelvin
        timeseries (np.ndarray): MSD data
        time_step (float): Time step in ps
        D (float): Diffusion coefficient in Å²/ps
        D_error (float): Error in diffusion coefficient
        fit_quality (float): Fit quality (R²)
        fit_range (str): Fraction range for fitting (start,end)
        msd_type (str): Type of MSD ('xyz', 'xy', 'yz', 'xz', 'x', 'y', 'z')
        output_dir (str): Directory to save plots

    Returns:
        None
    """

    if timeseries is None or len(timeseries) == 0:
        return

    time_array = np.arange(len(timeseries)) * time_step

    plt.figure(figsize=(12, 8))

    # Plot MSD data
    plt.plot(time_array, timeseries, 'o-', markersize=3, alpha=0.7,
             color='blue', label='MSD data')

    # Plot fit line if diffusion coefficient available
    if D is not None and D > 0:
        # Parse fit range for visualization
        start_frac, end_frac = parse_fit_range(fit_range)
        n_points = len(timeseries)
        start_idx = max(1, int(n_points * start_frac))
        end_idx = min(n_points, int(n_points * end_frac))

        # Highlight fit region
        fit_time = time_array[start_idx:end_idx]
        plt.axvspan(fit_time[0], fit_time[-1], alpha=0.2, color='red',
                    label=f'Fit region ({start_frac*100:.0f}%-{end_frac*100:.0f}%)')

        # Plot fit line - using actual msd_type
        dim_factor = get_dimensionality_factor(msd_type)
        fit_line = 2 * dim_factor * D * time_array
        plt.plot(time_array, fit_line, '--', color='red', linewidth=2,
                 label=f'Fit: D = {D*1e-4:.2e} cm²/s (R² = {fit_quality:.3f})')

    plt.xlabel('Time (ps)', fontsize=14)
    plt.ylabel('MSD (Å²)', fontsize=14)
    plt.title(f'Mean Square Displacement at {temperature}K ({msd_type.upper()})', fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plot_file = os.path.join(output_dir, "msd_plots", f"msd_{temperature}K.png")
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  Individual MSD plot saved: {plot_file}")


def plot_msd_results(results, output_dir, time_step):
    """
    Plot MSD curves for all temperatures

    Args:
        results (list): List of tuples containing (temperature, D, D_error, timeseries, fit_quality)
        output_dir (str): Directory to save combined plot
        time_step (float): Time step in ps

    Returns:
        None
    """

    plt.figure(figsize=(14, 10))

    colors = plt.cm.viridis(np.linspace(0, 1, len(results)))

    for i, (temp, D, D_error, timeseries, fit_quality) in enumerate(results):
        if timeseries is not None:
            time_array = np.arange(len(timeseries)) * time_step
            plt.plot(time_array, timeseries, 'o-', color=colors[i],
                     markersize=2, alpha=0.7,
                     label=f'{temp}K (D={D*1e-4:.1e} cm²/s)')

    plt.xlabel('Time (ps)', fontsize=14)
    plt.ylabel('MSD (Å²)', fontsize=14)
    plt.title('Mean Square Displacement vs Temperature', fontsize=16)
    plt.legend(fontsize=10, bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plot_file = os.path.join(output_dir, "msd_plots", "msd_all_temperatures.png")
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Combined MSD plot saved: {plot_file}")


def fit_arrhenius(temperatures, diffusion_coeffs, errors=None):
    """
    Fit Arrhenius equation with improved error handling

    Args:
        temperatures (list): List of temperatures in Kelvin
        diffusion_coeffs (list): List of diffusion coefficients in cm²/s
        errors (list, optional): List of errors in diffusion coefficients in cm²/s

    Returns:
        tuple: (D0, Ea, D0_error, Ea_error)
    """

    kB_eV = Boltzmann / electron_volt

    # Convert to numpy arrays and filter valid data
    T = np.array(temperatures, dtype=float)
    D = np.array(diffusion_coeffs, dtype=float)

    # Remove invalid data points
    valid_mask = (T > 0) & (D > 0) & np.isfinite(T) & np.isfinite(D)
    T = T[valid_mask]
    D = D[valid_mask]

    if errors is not None:
        errors = np.array(errors)[valid_mask]
        # Remove points with invalid errors
        valid_errors = np.isfinite(errors) & (errors > 0)
        T = T[valid_errors]
        D = D[valid_errors]
        errors = errors[valid_errors]

    if len(T) < 2:
        print("Warning: Insufficient valid data for Arrhenius fitting")
        return None, None, None, None

    x = 1.0 / (kB_eV * T)
    y = np.log(D)

    weights = None
    if errors is not None and len(errors) == len(D):
        # Weights based on relative errors
        weights = D / errors
        weights = weights / np.sum(weights) * len(weights)  # Normalize

    try:
        # Linear fit: ln(D) = ln(D0) - Ea/(kB*T)
        if weights is not None:
            params, cov = np.polyfit(x, y, 1, w=weights, cov=True)
        else:
            params, cov = np.polyfit(x, y, 1, cov=True)

        slope, intercept = params
        Ea = -slope  # eV
        D0 = np.exp(intercept)

        # Error estimation
        Ea_error = np.sqrt(cov[0, 0]) if cov is not None else 0.0
        D0_error = D0 * np.sqrt(cov[1, 1]) if cov is not None else 0.0

        return D0, Ea, D0_error, Ea_error

    except Exception as e:
        print(f"Arrhenius fitting failed: {e}")
        return None, None, None, None


def plot_arrhenius(temperatures, diffusion_coeffs, errors, D0, Ea, D0_error, Ea_error, output_file):
    """Create Arrhenius plot"""
    x_data = 1000 / np.array(temperatures)
    y_data = np.log10(diffusion_coeffs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Plot 1: Linear scale
    ax1.errorbar(temperatures, diffusion_coeffs, yerr=errors,
                 fmt='o', markersize=8, capsize=5, label='Data')

    # Fit line for linear plot
    T_fit = np.linspace(min(temperatures), max(temperatures), 100)
    kB_eV = Boltzmann / electron_volt
    D_fit = D0 * np.exp(-Ea / (kB_eV * T_fit))
    ax1.plot(T_fit, D_fit, '-', color='red', linewidth=2, label='Arrhenius fit')

    ax1.set_xlabel('Temperature (K)', fontsize=14)
    ax1.set_ylabel('Diffusion Coefficient (cm²/s)', fontsize=14)
    ax1.set_title('Diffusion vs Temperature', fontsize=14)
    ax1.set_yscale('log')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Arrhenius plot
    if errors is not None:
        y_errors = np.array(errors) / (np.array(diffusion_coeffs) * np.log(10))
        ax2.errorbar(x_data, y_data, yerr=y_errors, fmt='o', markersize=8,
                     capsize=5, label='Data')
    else:
        ax2.plot(x_data, y_data, 'o', markersize=8, label='Data')

    # Plot fit line
    x_fit = np.linspace(min(x_data) * 0.9, max(x_data) * 1.1, 100)
    T_fit_arr = 1000 / x_fit
    y_fit = np.log10(D0 * np.exp(-Ea / (kB_eV * T_fit_arr)))
    ax2.plot(x_fit, y_fit, '-', color='red', linewidth=2, label='Arrhenius fit')

    # Add text box with parameters
    textstr = f'D₀ = ({D0*1e-4:.2e} ± {D0_error*1e-4:.2e}) cm²/s\n'
    textstr += f'Ea = {Ea:.3f} ± {Ea_error:.3f} eV\n'
    textstr += f'Ea = {Ea*96.485:.1f} ± {Ea_error*96.485:.1f} kJ/mol'

    ax2.text(0.05, 0.95, textstr, transform=ax2.transAxes,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
             verticalalignment='top', fontsize=12)

    ax2.set_xlabel('1000/T (K⁻¹)', fontsize=14)
    ax2.set_ylabel('log₁₀(D) [cm²/s]', fontsize=14)
    ax2.set_title('Arrhenius Plot', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()


def save_results(results, output_dir, fit_range, args):
    """
    Save analysis results to files

    Args:
        results (list): List of tuples containing (temperature, D, D_error, timeseries, fit_quality)
        output_dir (str): Directory to save output files
        fit_range (str): Fraction range for MSD fitting
        args (argparse.Namespace): Parsed command line arguments
    Returns:
        None
    """

    data_dir = os.path.join(output_dir, "diffusion_data")

    # Save diffusion coefficients with fit quality info
    csv_file = os.path.join(data_dir, "diffusion_coefficients.csv")
    with open(csv_file, 'w') as f:
        f.write("Temperature(K),D(Å²/ps),Error(Å²/ps),D(cm²/s),Error(cm²/s),R_squared\n")
        for temp, D, D_error, _, fit_quality in results:
            if D is not None:
                D_cm2s = D * 1e-4
                D_error_cm2s = D_error * 1e-4
                f.write(f"{temp},{D},{D_error},{D_cm2s},{D_error_cm2s},{fit_quality}\n")

    # Save analysis summary
    summary_file = os.path.join(output_dir, "analysis_summary.txt")
    with open(summary_file, 'w') as f:
        f.write("MACE Proton Diffusion Analysis Summary\n")
        f.write("=" * 40 + "\n\n")

        f.write("Analysis Parameters:\n")
        f.write("-" * 20 + "\n")
        f.write(f"Trajectory directory: {args.traj_dir}\n")
        f.write(f"Pattern: {args.pattern}\n")
        f.write(f"Start fraction: {args.start_fraction}\n")
        f.write(f"Fit range: {fit_range}\n")
        f.write(f"MSD type: {args.msd_type}\n")
        f.write(f"Time step: {args.time_step} ps\n")
        f.write(f"Use FFT: {args.use_fft}\n")
        f.write(f"Min fit points: {args.min_fit_points}\n\n")

        f.write("Diffusion Coefficients:\n")
        f.write("-" * 25 + "\n")
        f.write("Temp(K)    D(cm²/s)           Error(cm²/s)       R²\n")
        f.write("-" * 55 + "\n")
        for temp, D, D_error, _, fit_quality in results:
            if D is not None:
                D_cm2s = D * 1e-4
                D_error_cm2s = D_error * 1e-4
                f.write(f"{temp:4d}   {D_cm2s:.3e}   {D_error_cm2s:.3e}   {fit_quality:.4f}\n")

    print(f"Results saved to: {csv_file}")
    print(f"Analysis summary saved to: {summary_file}")


def main():
    """
    Main analysis function
    """

    args = parse_args()
    create_directories(args.output_dir)

    print("MACE Proton Diffusion Analysis")
    print("=" * 35)

    # Handle legacy proton_indices parameter
    if args.proton_indices and not args.proton_selection:
        proton_indices = [int(idx) for idx in args.proton_indices.split(',')]
        args.proton_selection = f"index {' '.join(map(str, proton_indices))}"
        print(f"Converted legacy proton_indices to selection: '{args.proton_selection}'")

    # Handle legacy start_time parameter
    if args.start_time > 0 and args.start_fraction == 0.1:
        print(f"Warning: Converting legacy start_time ({args.start_time}) to start_fraction")
        # This is a rough conversion - user should update their scripts
        args.start_fraction = 0.1  # Keep default for safety

    # Find trajectory files
    traj_dir = Path(args.traj_dir)
    traj_files = sorted(list(traj_dir.glob(args.pattern)))

    if not traj_files:
        print(f"No files found matching pattern: {args.pattern}")
        return

    print(f"Found {len(traj_files)} trajectory files:")
    for f in traj_files:
        print(f"  {f.name}")

    # Create temporary directory for conversions
    temp_dir = os.path.join(args.output_dir, "temp")

    # Analyze each trajectory
    results = []
    failed_analyses = []

    for traj_file in traj_files:
        result = analyze_single_trajectory(
            str(traj_file),
            args.proton_selection,
            args.start_fraction,
            args.time_step,
            args.msd_type,
            args.use_fft,
            args.fit_range,
            args.min_fit_points,
            temp_dir
        )

        if len(result) >= 5 and result[1] is not None:
            results.append(result)
            # Plot individual MSD
            plot_individual_msd(result[0], result[3], args.time_step,
                                result[1], result[2], result[4],
                                args.fit_range, args.msd_type, args.output_dir)
        else:
            failed_analyses.append((result[0], str(traj_file)))

    print(f"\n" + "="*50)
    print("ANALYSIS SUMMARY")
    print("="*50)

    if not results:
        print("No successful analyses!")
        print("\nFailed analyses:")
        for temp, traj_file in failed_analyses:
            print(f"  {temp}K: {traj_file}")
        return

    print(f"Successfully analyzed: {len(results)} trajectories")
    if failed_analyses:
        print(f"Failed analyses: {len(failed_analyses)}")
        for temp, traj_file in failed_analyses:
            print(f"  {temp}K: {os.path.basename(traj_file)}")

    # Sort by temperature
    results.sort(key=lambda x: x[0])

    # Save results
    save_results(results, args.output_dir, args.fit_range, args)

    # Plot combined MSD curves
    plot_msd_results(results, args.output_dir, args.time_step)

    # Arrhenius analysis
    if len(results) >= 2:
        print(f"\nPerforming Arrhenius analysis with {len(results)} data points...")

        temperatures = [r[0] for r in results]
        diffusion_coeffs = [r[1] * 1e-4 for r in results]  # Convert to cm²/s
        errors = [r[2] * 1e-4 for r in results]

        D0, Ea, D0_error, Ea_error = fit_arrhenius(temperatures, diffusion_coeffs, errors)

        if D0 is not None and Ea is not None:
            print(f"\nArrhenius Analysis Results:")
            print(f"D₀ = {D0:.3e} ± {D0_error:.3e} cm²/s")
            print(f"Ea = {Ea:.3f} ± {Ea_error:.3f} eV ({Ea*96.485:.1f} ± {Ea_error*96.485:.1f} kJ/mol)")

            # Plot Arrhenius
            arrhenius_file = os.path.join(args.output_dir, "diffusion_data", "arrhenius_plot.png")
            plot_arrhenius(temperatures, diffusion_coeffs, errors,
                           D0, Ea, D0_error, Ea_error, arrhenius_file)

            print(f"Arrhenius plot saved: {arrhenius_file}")

            # Save Arrhenius parameters
            params_file = os.path.join(args.output_dir, "diffusion_data", "arrhenius_parameters.txt")
            with open(params_file, 'w') as f:
                f.write("MACE Arrhenius Analysis Results\n")
                f.write("=" * 35 + "\n\n")
                f.write(f"Arrhenius Equation: D = D₀ × exp(-Ea / (kB × T))\n\n")
                f.write(f"Pre-exponential factor (D₀): {D0:.6e} ± {D0_error:.6e} cm²/s\n")
                f.write(f"Activation energy (Ea): {Ea:.6f} ± {Ea_error:.6f} eV\n")
                f.write(f"                      : {Ea*96.485:.2f} ± {Ea_error*96.485:.2f} kJ/mol\n\n")
                f.write("Temperature-dependent data points:\n")
                f.write("-" * 35 + "\n")
                for i, temp in enumerate(temperatures):
                    f.write(f"{temp:4d} K: D = {diffusion_coeffs[i]:.6e} ± {errors[i]:.6e} cm²/s\n")

                f.write(f"\nFit quality statistics:\n")
                f.write("-" * 23 + "\n")
                avg_r2 = np.mean([r[4] for r in results if r[4] is not None])
                f.write(f"Average R² for MSD fits: {avg_r2:.4f}\n")
                f.write(f"Number of data points: {len(temperatures)}\n")
                f.write(f"Temperature range: {min(temperatures)} - {max(temperatures)} K\n")

            print(f"Arrhenius parameters saved: {params_file}")
        else:
            print("Arrhenius fitting failed!")
    else:
        print(f"Warning: Need at least 2 temperature points for Arrhenius analysis (got {len(results)})")

    # Final summary
    print(f"\n" + "="*50)
    print("ANALYSIS COMPLETED SUCCESSFULLY!")
    print("="*50)
    print(f"Results directory: {args.output_dir}")
    print("Key files generated:")
    print(f"  • analysis_summary.txt")
    print(f"  • diffusion_data/diffusion_coefficients.csv")
    print(f"  • msd_plots/ (individual MSD plots)")
    if len(results) >= 2:
        print(f"  • diffusion_data/arrhenius_plot.png")
        print(f"  • diffusion_data/arrhenius_parameters.txt")

    # Cleanup temp files
    try:
        import shutil
        shutil.rmtree(temp_dir)
        print(f"Cleaned up temporary files")
    except:
        pass

    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()
