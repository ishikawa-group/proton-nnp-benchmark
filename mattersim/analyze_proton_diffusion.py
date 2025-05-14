#!/usr/bin/env python3
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.constants import Boltzmann, electron_volt
from pathlib import Path

from ase.io import read
from ase.geometry import analysis


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Analyze proton diffusion from MD trajectories')
    
    # Input parameters
    parser.add_argument('--traj_dir', type=str, required=True,
                       help='Directory containing MD trajectory files')
    parser.add_argument('--pattern', type=str, default='md_*K.traj',
                       help='Pattern to match trajectory files (default: md_*K.traj)')
    parser.add_argument('--proton_indices', type=str, required=True,
                       help='Comma-separated list of proton indices to track')
    parser.add_argument('--start_time', type=int, default=0,
                       help='Starting time (steps) for MSD analysis (for equilibration exclusion)')
    parser.add_argument('--output_dir', type=str, default='./diffusion_analysis',
                       help='Output directory for analysis results')
    parser.add_argument('--fit_range', type=str, default='0.3,0.8',
                       help='Fraction range of trajectory to use for diffusion fit (default: 0.3,0.8)')
    parser.add_argument('--time_step', type=float, default=0.5,
                       help='Time step between frames in ps (default: 0.5)')
    
    return parser.parse_args()


def create_directories(output_dir):
    """Create necessary directories for analysis results."""
    for directory in [output_dir, f"{output_dir}/msd_plots", f"{output_dir}/diffusion_data"]:
        os.makedirs(directory, exist_ok=True)


def extract_temperature_from_filename(filename):
    """Extract temperature value from trajectory filename (format: md_xxxK.*)."""
    try:
        # Extract the part between 'md_' and 'K'
        temp_str = filename.split('md_')[1].split('K')[0]
        return int(temp_str)
    except (IndexError, ValueError):
        return None


def read_time_step_from_info(traj_file):
    """Read time step from the MD simulation info file."""
    base_filename = os.path.splitext(traj_file)[0]
    info_file = f"{base_filename}_info.txt"
    if os.path.exists(info_file):
        with open(info_file, 'r') as f:
            for line in f:
                if 'Time step (fs)' in line:
                    try:
                        time_step = float(line.split(':')[1].strip())
                        return time_step / 1000.0  # Convert fs to ps
                    except:
                        pass
    return None  # Return None if not found


def calculate_msd(trajectory, proton_indices, start_frame=0):
    """
    Calculate Mean Square Displacement (MSD) for specified proton indices.
    
    Args:
        trajectory: List of ASE Atoms objects
        proton_indices: List of indices for protons to track
        start_frame: Starting frame to use (for equilibration exclusion)
        
    Returns:
        time_steps: Array of time steps
        msd_values: Array of MSD values
    """
    n_frames = len(trajectory)
    if start_frame >= n_frames:
        start_frame = 0
        print(f"Warning: Start frame {start_frame} exceeds trajectory length {n_frames}, using start_frame=0 instead")
    
    # Extract relevant trajectory portion
    traj = trajectory[start_frame:]
    n_frames = len(traj)
    
    # Get reference positions (first frame)
    first_atoms = traj[0]
    cell = first_atoms.get_cell()
    pbc = first_atoms.get_pbc()
    
    # Check proton indices validity
    max_index = len(first_atoms) - 1
    for idx in proton_indices:
        if idx > max_index or idx < 0:
            print(f"Error: Proton index {idx} out of range (0-{max_index})")
            return np.zeros(1), np.zeros(1)
    
    # Calculate MSD for each frame, with proper periodic boundary conditions
    msd_values = np.zeros(n_frames)
    displacements = np.zeros((len(proton_indices), 3))
    
    # Track initial positions
    initial_positions = first_atoms.get_positions()[proton_indices].copy()
    last_wrapped_positions = initial_positions.copy()
    
    for i, atoms in enumerate(traj):
        # Get current positions
        curr_positions = atoms.get_positions()[proton_indices]
        
        if i == 0:
            # For the first frame, displacement is zero
            pass
        else:
            # Calculate displacement with PBC correction
            cell = atoms.get_cell()
            
            for j, (prev_pos, curr_pos) in enumerate(zip(last_wrapped_positions, curr_positions)):
                # Calculate minimal image vector
                diff = curr_pos - prev_pos
                
                # Apply periodic boundary conditions
                if np.any(pbc):
                    # Convert to fractional coordinates, apply periodicity, then convert back
                    scaled_diff = np.linalg.solve(cell.T, diff)
                    for k in range(3):
                        if pbc[k]:
                            scaled_diff[k] -= np.round(scaled_diff[k])
                    real_diff = cell.T @ scaled_diff
                    
                    # Update displacement
                    displacements[j] += real_diff
                else:
                    displacements[j] += diff
            
            # Update previous positions for next step
            last_wrapped_positions = curr_positions.copy()
        
        # Calculate squared displacements and average over all protons
        squared_disp = np.sum(displacements**2, axis=1)
        msd_values[i] = np.mean(squared_disp)
    
    # Create time steps array (in frame numbers, will be converted to time later)
    time_steps = np.arange(n_frames)
    
    return time_steps, msd_values


def fit_diffusion_coefficient(time_steps, msd_values, time_step, fit_range=(0.3, 0.8)):
    """
    Fit the MSD curve to extract diffusion coefficient.
    Uses Einstein relation: MSD = 6*D*t
    
    Args:
        time_steps: Array of time steps
        msd_values: Array of MSD values
        time_step: Time step between frames in ps
        fit_range: Tuple with start and end fraction of trajectory to use for fitting
        
    Returns:
        D: Diffusion coefficient in Å²/ps
        D_error: Error in the diffusion coefficient
        fit_times: Time points used for the fit
        fit_msd: MSD values used for the fit
    """
    n_points = len(time_steps)
    start_idx = int(n_points * fit_range[0])
    end_idx = int(n_points * fit_range[1])
    
    if start_idx >= end_idx or start_idx < 0 or end_idx > n_points:
        raise ValueError(f"Invalid fit range: {fit_range}")
    
    # Extract portion of data for fitting
    fit_times = time_steps[start_idx:end_idx] * time_step  # Convert to actual time in ps
    fit_msd = msd_values[start_idx:end_idx]
    
    # Define linear fit function (MSD = 6*D*t)
    def msd_fit_func(t, D):
        return 6 * D * t
    
    # Perform fit
    params, cov = curve_fit(msd_fit_func, fit_times, fit_msd)
    D = params[0]  # Diffusion coefficient in Å²/ps
    D_error = np.sqrt(np.diag(cov))[0]
    
    return D, D_error, fit_times, fit_msd


def convert_diffusion_units(D):
    """
    Convert diffusion coefficient from Å²/ps to cm²/s.
    
    Args:
        D: Diffusion coefficient in Å²/ps
        
    Returns:
        D_converted: Diffusion coefficient in cm²/s
    """
    # 1 Å²/ps = 10⁻⁴ cm²/s (1Å = 10⁻⁸cm, 1ps = 10⁻¹²s)
    return D * 1e-4


def fit_arrhenius(temperatures, diffusion_coeffs, diff_errors=None):
    """
    Fit diffusion coefficients to Arrhenius equation: D = D₀ * exp(-Ea/kT)
    
    Args:
        temperatures: Array of temperatures in K
        diffusion_coeffs: Array of diffusion coefficients
        diff_errors: Array of errors in diffusion coefficients (optional)
        
    Returns:
        D0: Pre-exponential factor
        Ea: Activation energy in eV
        D0_error: Error in D0
        Ea_error: Error in Ea
    """
    # Convert to 1/kT for Arrhenius plot (in 1/eV)
    kB_eV = Boltzmann / electron_volt  # Boltzmann constant in eV/K
    temperatures_array = np.array(temperatures)
    x = 1.0 / (kB_eV * temperatures_array)
    y = np.log(np.array(diffusion_coeffs))
    
    # Define weights if errors are provided
    if diff_errors is not None:
        # Error propagation for logarithm: σ_ln(D) = σ_D / D
        weights = np.array(diffusion_coeffs) / np.array(diff_errors)
    else:
        weights = None
    
    # Perform linear fit: ln(D) = ln(D₀) - Ea/kT
    params, cov = np.polyfit(x, y, 1, w=weights, cov=True)
    
    # Extract parameters
    slope, intercept = params
    Ea = -slope  # Activation energy in eV
    D0 = np.exp(intercept)  # Pre-exponential factor
    
    # Calculate errors
    try:
        Ea_error = np.sqrt(cov[0, 0])
        D0_error = D0 * np.sqrt(cov[1, 1])  # Error propagation for exponential
    except:
        Ea_error = None
        D0_error = None
    
    return D0, Ea, D0_error, Ea_error


def plot_msd(time_steps, msd_values, fit_times, fit_msd, fit_func, temperature, 
             D_value, D_error, output_file):
    """
    Plot MSD curve with the fitted line.
    
    Args:
        time_steps: Array of time steps
        msd_values: Array of MSD values
        fit_times: Time points used for the fit
        fit_msd: MSD values used for the fit
        fit_func: Function to generate the fit line
        temperature: Temperature in K
        D_value: Diffusion coefficient
        D_error: Error in diffusion coefficient
        output_file: Path to save the plot
    """
    plt.figure(figsize=(10, 6))
    
    # Plot MSD data
    plt.plot(time_steps, msd_values, 'o', markersize=3, label='MSD data')
    
    # Plot fitted region
    plt.plot(fit_times, fit_msd, 'o', markersize=3, color='red', label='Fitted region')
    
    # Plot fit line
    fit_line_x = np.linspace(0, max(time_steps), 100)
    fit_line_y = fit_func(fit_line_x, D_value)
    plt.plot(fit_line_x, fit_line_y, '-', color='black', 
             label=f'Fit: D = {D_value:.4e} ± {D_error:.2e} Å²/ps')
    
    # Add conversion to cm²/s for reference
    D_cm2s = convert_diffusion_units(D_value)
    D_error_cm2s = convert_diffusion_units(D_error)
    plt.annotate(f'D = {D_cm2s:.4e} ± {D_error_cm2s:.2e} cm²/s', 
                xy=(0.05, 0.85), xycoords='axes fraction',
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))
    
    plt.xlabel('Time (ps)')
    plt.ylabel('MSD (Å²)')
    plt.title(f'Mean Square Displacement at {temperature} K')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def plot_arrhenius(temperatures, diffusion_coeffs, diff_errors, D0, Ea, D0_error, Ea_error, output_file):
    """
    Create Arrhenius plot of diffusion coefficients.
    
    Args:
        temperatures: Array of temperatures in K
        diffusion_coeffs: Array of diffusion coefficients
        diff_errors: Array of errors in diffusion coefficients
        D0: Pre-exponential factor
        Ea: Activation energy in eV
        D0_error: Error in D0
        Ea_error: Error in Ea
        output_file: Path to save the plot
    """
    # Convert to 1/kT for Arrhenius plot
    kB_eV = Boltzmann / electron_volt  # Boltzmann constant in eV/K
    temperatures_array = np.array(temperatures)  # Convert to numpy array
    x_data = 1000 / temperatures_array  # Plot in 1000/T for better readability
    y_data = np.log10(np.array(diffusion_coeffs))  # Use log10 for clarity
    
    # Calculate error bars for log values
    if diff_errors is not None:
        # Error propagation for logarithm: σ_log10(D) = σ_D / (D * ln(10))
        y_errors = np.array(diff_errors) / (np.array(diffusion_coeffs) * np.log(10))
    else:
        y_errors = None
    
    # Create plot
    plt.figure(figsize=(10, 8))
    
    # Plot data points with error bars
    plt.errorbar(x_data, y_data, yerr=y_errors, fmt='o', markersize=8, 
                 capsize=5, color='blue', label='Diffusion data')
    
    # Generate and plot fit line
    x_fit = np.linspace(min(x_data) * 0.9, max(x_data) * 1.1, 100)
    # Convert back to 1/kT for the calculation
    x_fit_kT = x_fit * 1e-3
    y_fit = np.log10(D0 * np.exp(-Ea / (kB_eV / x_fit_kT)))
    plt.plot(x_fit, y_fit, '-', color='red', 
             label=f'Arrhenius fit: $E_a$ = {Ea:.2f} ± {Ea_error:.2f} eV')
    
    # Add text box with fit parameters
    textstr = '\n'.join((
        r'$D_0 = %.2e \pm %.2e$ cm$^2$/s' % (convert_diffusion_units(D0), convert_diffusion_units(D0_error)),
        r'$E_a = %.2f \pm %.2f$ eV' % (Ea, Ea_error),
        r'$E_a = %.2f \pm %.2f$ kJ/mol' % (Ea*96.485, Ea_error*96.485),  # Convert eV to kJ/mol
    ))
    props = dict(boxstyle='round', facecolor='white', alpha=0.5)
    plt.text(0.05, 0.05, textstr, transform=plt.gca().transAxes, fontsize=12,
             verticalalignment='bottom', bbox=props)
    
    plt.xlabel('1000/T (K$^{-1}$)')
    plt.ylabel('log$_{10}$D (cm$^2$/s)')
    plt.title('Arrhenius Plot of Proton Diffusion')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def analyze_trajectory(traj_file, proton_indices, start_time, time_step, fit_range, output_dir):
    """
    Analyze a single trajectory file for proton diffusion.
    
    Args:
        traj_file: Path to trajectory file
        proton_indices: List of proton indices to track
        start_time: Starting time step for analysis
        time_step: Time step between frames in ps
        fit_range: Range for diffusion coefficient fitting
        output_dir: Directory for output files
        
    Returns:
        temperature: Temperature of the simulation
        D: Diffusion coefficient
        D_error: Error in diffusion coefficient
    """
    # Extract temperature from filename
    temperature = extract_temperature_from_filename(os.path.basename(traj_file))
    if temperature is None:
        print(f"Warning: Could not extract temperature from {traj_file}")
        temperature = 0
    
    print(f"Analyzing trajectory at {temperature} K: {traj_file}")
    
    # Try to read time step from info file if not provided
    file_time_step = read_time_step_from_info(traj_file)
    if file_time_step is not None and time_step is None:
        time_step = file_time_step
        print(f"  Using time step from info file: {time_step} ps")
    elif time_step is None:
        time_step = 0.5  # Default fallback
        print(f"  No time step found, using default: {time_step} ps")
    else:
        print(f"  Using provided time step: {time_step} ps")
    
    # Read trajectory
    try:
        trajectory = read(traj_file, index=':')
        print(f"  Loaded trajectory with {len(trajectory)} frames")
        if len(trajectory) < 10:  # Add minimum frames check
            print(f"  Skipping: File contains only {len(trajectory)} frames, need at least 10")
            return temperature, None, None
    except Exception as e:
        print(f"  Error reading trajectory: {e}")
        return temperature, None, None
    
    # Verify proton indices are valid
    max_index = len(trajectory[0]) - 1
    invalid_indices = [idx for idx in proton_indices if idx > max_index or idx < 0]
    if invalid_indices:
        print(f"  Error: Invalid proton indices: {invalid_indices}, max index is {max_index}")
        return temperature, None, None
    
    # Calculate Mean Square Displacement
    time_steps, msd_values = calculate_msd(trajectory, proton_indices, start_frame=start_time)
    if len(time_steps) <= 1:
        print("  Error in MSD calculation, skipping trajectory")
        return temperature, None, None
        
    print(f"  Calculated MSD over {len(time_steps)} frames")
    
    # Fit diffusion coefficient
    try:
        def msd_fit_func(t, D):
            return 6 * D * t
        
        D, D_error, fit_times, fit_msd = fit_diffusion_coefficient(
            time_steps, msd_values, time_step, fit_range)
        
        # Convert to more common units
        D_cm2s = convert_diffusion_units(D)
        D_error_cm2s = convert_diffusion_units(D_error)
        
        print(f"  Diffusion coefficient: {D_cm2s:.4e} ± {D_error_cm2s:.2e} cm²/s")
        
        # Plot MSD curve
        msd_plot_file = os.path.join(output_dir, "msd_plots", f"msd_{temperature}K.png")
        plot_msd(
            time_steps * time_step,  # Convert to ps
            msd_values,
            fit_times,
            fit_msd,
            msd_fit_func,
            temperature,
            D,
            D_error,
            msd_plot_file
        )
        print(f"  MSD plot saved to {msd_plot_file}")
        
        return temperature, D, D_error
        
    except Exception as e:
        print(f"  Error fitting diffusion coefficient: {e}")
        return temperature, None, None


def main():
    """Main function to analyze proton diffusion from MD trajectories."""
    # Parse command line arguments
    args = parse_args()
    
    # Create output directories
    create_directories(args.output_dir)
    
    # Parse proton indices
    proton_indices = [int(idx) for idx in args.proton_indices.split(',')]
    print(f"Analyzing diffusion for protons with indices: {proton_indices}")
    
    # Parse fit range
    fit_range = tuple(float(x) for x in args.fit_range.split(','))
    
    # Get trajectory files
    traj_dir = Path(args.traj_dir)
    traj_files = sorted(list(traj_dir.glob(args.pattern)))
    
    if not traj_files:
        print(f"No trajectory files found matching pattern '{args.pattern}' in {traj_dir}")
        return 1
    
    print(f"Found {len(traj_files)} trajectory files")
    
    # Time step between frames in ps
    time_step = args.time_step
    
    # Analyze each trajectory
    results = []
    for traj_file in traj_files:
        temperature, D, D_error = analyze_trajectory(
            str(traj_file),
            proton_indices,
            args.start_time,
            time_step,
            fit_range,
            args.output_dir
        )
        
        if D is not None:
            results.append((temperature, D, D_error))
    
    if not results:
        print("No valid diffusion results obtained from any trajectory")
        return 1
    
    # Sort results by temperature
    results.sort(key=lambda x: x[0])
    
    # Write diffusion data to file
    diffusion_data_file = os.path.join(args.output_dir, "diffusion_data", "diffusion_coefficients.csv")
    with open(diffusion_data_file, 'w') as f:
        f.write("Temperature(K),Diffusion_Coefficient(Å²/ps),Error(Å²/ps),Diffusion_Coefficient(cm²/s),Error(cm²/s)\n")
        for temp, D, D_error in results:
            D_cm2s = convert_diffusion_units(D)
            D_error_cm2s = convert_diffusion_units(D_error)
            f.write(f"{temp},{D},{D_error},{D_cm2s},{D_error_cm2s}\n")
    
    print(f"Diffusion data saved to {diffusion_data_file}")
    
    # If we have at least 3 data points, fit Arrhenius equation
    if len(results) >= 3:
        temperatures = [r[0] for r in results]
        diffusion_coeffs = [convert_diffusion_units(r[1]) for r in results]
        diff_errors = [convert_diffusion_units(r[2]) for r in results]
        
        # Fit Arrhenius equation
        D0, Ea, D0_error, Ea_error = fit_arrhenius(temperatures, diffusion_coeffs, diff_errors)
        
        print(f"Arrhenius fit results:")
        print(f"  D₀ = {D0:.4e} ± {D0_error:.2e} cm²/s")
        print(f"  Ea = {Ea:.4f} ± {Ea_error:.4f} eV")
        print(f"  Ea = {Ea*96.485:.2f} ± {Ea_error*96.485:.2f} kJ/mol")
        
        # Write Arrhenius parameters to file
        arrhenius_file = os.path.join(args.output_dir, "diffusion_data", "arrhenius_parameters.txt")
        with open(arrhenius_file, 'w') as f:
            f.write("Arrhenius Equation Parameters for Proton Diffusion\n")
            f.write("=================================================\n\n")
            f.write(f"Pre-exponential factor (D₀): {D0:.6e} ± {D0_error:.6e} cm²/s\n")
            f.write(f"Activation energy (Ea): {Ea:.6f} ± {Ea_error:.6f} eV\n")
            f.write(f"                      : {Ea*96.485:.2f} ± {Ea_error*96.485:.2f} kJ/mol\n\n")
            f.write("Arrhenius equation: D = D₀ * exp(-Ea/kT)\n")
            f.write(f"In logarithmic form: log₁₀(D) = log₁₀(D₀) - Ea/(kB*T*ln(10))\n\n")
            f.write("Temperature points used for fitting:\n")
            for i, temp in enumerate(temperatures):
                f.write(f"  {temp} K: D = {diffusion_coeffs[i]:.6e} ± {diff_errors[i]:.6e} cm²/s\n")
        
        print(f"Arrhenius parameters saved to {arrhenius_file}")
        
        # Create Arrhenius plot
        arrhenius_plot_file = os.path.join(args.output_dir, "diffusion_data", "arrhenius_plot.png")
        plot_arrhenius(
            temperatures,
            diffusion_coeffs,
            diff_errors,
            D0,
            Ea,
            D0_error,
            Ea_error,
            arrhenius_plot_file
        )
        print(f"Arrhenius plot saved to {arrhenius_plot_file}")
    else:
        print("Not enough temperature points for Arrhenius analysis (minimum 3 required)")
    
    print("Analysis complete.")
    return 0


if __name__ == "__main__":
    main()