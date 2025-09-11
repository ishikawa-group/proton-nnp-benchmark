#!/usr/bin/env python3
"""
MatterSim proton diffusion analysis using ASE
"""

import argparse
import os
import glob
import re
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.constants import Boltzmann, electron_volt
from ase.io import read


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='MatterSim proton diffusion analysis (ASE version)')
    
    parser.add_argument('--traj_dir', required=True, help='Directory containing trajectory files')
    parser.add_argument('--pattern', default='md_*K.xyz', help='Pattern to match trajectory files')
    parser.add_argument('--start_fraction', type=float, default=0.1, help='Fraction of trajectory to skip')
    parser.add_argument('--fit_range', default='0.1,0.8', help='MSD fitting range (start,end)')
    parser.add_argument('--output_dir', default='./diffusion_analysis', help='Output directory')
    parser.add_argument('--time_step', type=float, default=0.5, help='Time step in ps')
    
    return parser.parse_args()


def create_output_dirs(output_dir):
    """Create output directories."""
    for subdir in ['msd_plots', 'diffusion_data']:
        os.makedirs(os.path.join(output_dir, subdir), exist_ok=True)


def extract_temperature(filename):
    """Extract temperature from filename."""
    match = re.search(r'(\d+)K', filename)
    return int(match.group(1)) if match else None


def calculate_msd_ase(traj_file, time_step=0.5, start_fraction=0.1):
    """
    Calculate MSD using ASE
    
    Args:
        traj_file: Path to trajectory file
        time_step: Time step in ps
        start_fraction: Fraction of trajectory to skip for equilibration
        
    Returns:
        time_points: Array of time values in ps
        msd_values: Array of MSD values in Å²
    """
    # Read trajectory
    print(f"  Reading trajectory: {traj_file}")
    if traj_file.endswith('.xyz'):
        atoms_list = read(traj_file, index=':', format='xyz')
    elif traj_file.endswith('.traj'):
        atoms_list = read(traj_file, index=':')
    else:
        atoms_list = read(traj_file, index=':')
    
    n_frames = len(atoms_list)
    print(f"  Total frames: {n_frames}")
    
    # Find hydrogen atoms
    symbols = atoms_list[0].get_chemical_symbols()
    h_indices = [i for i, s in enumerate(symbols) if s == 'H']
    n_h = len(h_indices)
    print(f"  Found {n_h} hydrogen atoms")
    
    if n_h == 0:
        raise ValueError("No hydrogen atoms found")
    
    # Skip equilibration
    start_frame = int(n_frames * start_fraction)
    atoms_list = atoms_list[start_frame:]
    n_frames_used = len(atoms_list)
    print(f"  Using frames {start_frame} to {n_frames-1} ({n_frames_used} frames)")
    
    # Extract positions
    positions = np.zeros((n_frames_used, n_h, 3))
    for i, atoms in enumerate(atoms_list):
        positions[i] = atoms.positions[h_indices]
    
    # Get cell parameters (assume constant)
    cell = atoms_list[0].get_cell()
    
    # Unwrap trajectories for periodic boundary conditions
    unwrapped = unwrap_trajectory(positions, cell)
    
    # Calculate MSD
    msd_values, time_points = calculate_msd_from_positions(unwrapped, time_step)
    
    return time_points, msd_values


def unwrap_trajectory(positions, cell):
    """
    Unwrap trajectory to handle periodic boundary conditions
    
    Args:
        positions: (n_frames, n_atoms, 3) array of positions
        cell: ASE cell object
        
    Returns:
        unwrapped: Unwrapped positions
    """
    n_frames, n_atoms, _ = positions.shape
    unwrapped = np.zeros_like(positions)
    unwrapped[0] = positions[0]
    
    # Get cell lengths
    cell_lengths = cell.lengths()
    
    for i in range(1, n_frames):
        # Calculate displacement from previous frame
        disp = positions[i] - positions[i-1]
        
        # Apply minimum image convention
        for j in range(3):
            if cell_lengths[j] > 0:
                disp[:, j] -= np.round(disp[:, j] / cell_lengths[j]) * cell_lengths[j]
        
        # Update unwrapped positions
        unwrapped[i] = unwrapped[i-1] + disp
    
    return unwrapped


def calculate_msd_from_positions(positions, time_step):
    """
    Calculate MSD from unwrapped positions
    
    Args:
        positions: (n_frames, n_atoms, 3) array of unwrapped positions
        time_step: Time step in ps
        
    Returns:
        msd_values: MSD values in Å²
        time_points: Time values in ps
    """
    n_frames, n_atoms, _ = positions.shape
    
    # Limit max lag for efficiency and statistics
    # For 100ps trajectory with 0.0005ps timestep, we want to analyze up to ~50ps
    max_lag = n_frames // 2  # Use up to half of the trajectory for good statistics
    
    msd_values = []
    time_points = []
    
    for lag in range(1, max_lag):
        # Calculate all possible displacements for this lag
        displacements = []
        
        for t0 in range(n_frames - lag):
            dr = positions[t0 + lag] - positions[t0]
            dr2 = np.sum(dr**2, axis=1)  # Sum over xyz for each atom
            displacements.extend(dr2)
        
        # Average over all atoms and time origins
        msd = np.mean(displacements)
        msd_values.append(msd)
        time_points.append(lag * time_step)
    
    return np.array(msd_values), np.array(time_points)


def fit_diffusion_coefficient(time_points, msd_values, fit_range):
    """
    Fit MSD to extract diffusion coefficient
    
    Args:
        time_points: Time values in ps
        msd_values: MSD values in Å²
        fit_range: String "start_frac,end_frac" for fitting range
        
    Returns:
        D: Diffusion coefficient in cm²/s
        D_err: Error estimate in cm²/s
        fit_info: Dictionary with fit details
    """
    start_frac, end_frac = map(float, fit_range.split(','))
    n_points = len(time_points)
    
    start_idx = int(n_points * start_frac)
    end_idx = int(n_points * end_frac)
    
    # Ensure we have enough points
    if end_idx - start_idx < 5:
        start_idx = max(0, end_idx - 10)
    
    t_fit = time_points[start_idx:end_idx]
    msd_fit = msd_values[start_idx:end_idx]
    
    print(f"  Fitting MSD using {len(t_fit)} points from t={t_fit[0]:.1f} to t={t_fit[-1]:.1f} ps")
    
    # Linear fit: MSD = 6*D*t for 3D diffusion
    coeffs = np.polyfit(t_fit, msd_fit, 1)
    slope = coeffs[0]
    intercept = coeffs[1]
    
    # Calculate R²
    y_pred = np.polyval(coeffs, t_fit)
    ss_res = np.sum((msd_fit - y_pred)**2)
    ss_tot = np.sum((msd_fit - np.mean(msd_fit))**2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    # Diffusion coefficient
    D = slope / 6  # Å²/ps
    D_cm2_s = D * 1e-4  # Convert to cm²/s
    
    # Simple error estimate based on fit quality
    residuals = msd_fit - y_pred
    std_residuals = np.std(residuals)
    D_err_cm2_s = (std_residuals / np.mean(msd_fit)) * D_cm2_s
    
    print(f"  D = {D_cm2_s:.2e} ± {D_err_cm2_s:.2e} cm²/s (R² = {r2:.3f})")
    
    fit_info = {
        'slope': slope,
        'intercept': intercept,
        'r2': r2,
        'fit_range': (start_idx, end_idx)
    }
    
    return D_cm2_s, D_err_cm2_s, fit_info


def plot_msd(time_points, msd_values, temperature, output_dir, D, D_err, fit_info):
    """Plot MSD vs time with fit."""
    plt.figure(figsize=(10, 8))
    
    # Plot MSD data
    plt.plot(time_points, msd_values, 'b-', linewidth=2, alpha=0.7, label='MSD data')
    
    # Plot fit
    start_idx, end_idx = fit_info['fit_range']
    t_fit = time_points[start_idx:end_idx]
    msd_fit = fit_info['slope'] * t_fit + fit_info['intercept']
    
    plt.plot(t_fit, msd_fit, 'r--', linewidth=2, 
            label=f'Linear fit: D = {D:.2e} cm²/s (R² = {fit_info["r2"]:.3f})')
    
    # Highlight fit region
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
    print(f"  Saved plot: {plot_file}")


def analyze_trajectory(traj_file, args):
    """Analyze single trajectory file."""
    temperature = extract_temperature(traj_file)
    if temperature is None:
        print(f"Warning: Cannot extract temperature from {traj_file}")
        return None
    
    print(f"\nProcessing {temperature}K: {traj_file}")
    
    try:
        # Calculate MSD
        time_points, msd_values = calculate_msd_ase(
            traj_file, args.time_step, args.start_fraction
        )
        
        # Fit diffusion coefficient
        D, D_err, fit_info = fit_diffusion_coefficient(
            time_points, msd_values, args.fit_range
        )
        
        # Plot MSD
        plot_msd(time_points, msd_values, temperature, args.output_dir, 
                D, D_err, fit_info)
        
        return (temperature, D, D_err)
        
    except Exception as e:
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
        return None


def fit_arrhenius(temperatures, diffusion_coeffs, errors):
    """Fit Arrhenius equation to get activation energy."""
    T = np.array(temperatures)
    D = np.array(diffusion_coeffs)
    D_err = np.array(errors)
    
    # Arrhenius equation: D = D0 * exp(-Ea/(kB*T))
    # Linear form: ln(D) = ln(D0) - Ea/(kB*T)
    
    kB_eV = Boltzmann / electron_volt  # Boltzmann constant in eV/K
    
    # Prepare data for linear fit
    x = 1 / (kB_eV * T)  # 1/(kB*T) in 1/eV
    y = np.log(D)
    
    # Weighted linear regression (weight by 1/error²)
    weights = 1 / (D_err / D)**2
    
    # Perform weighted fit
    coeffs = np.polyfit(x, y, 1, w=weights)
    slope = coeffs[0]
    intercept = coeffs[1]
    
    # Extract parameters
    Ea = -slope  # Activation energy in eV
    D0 = np.exp(intercept)  # Pre-exponential factor in cm²/s
    
    # Calculate R²
    y_pred = np.polyval(coeffs, x)
    ss_res = np.sum(weights * (y - y_pred)**2)
    ss_tot = np.sum(weights * (y - np.mean(y))**2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    # Error estimation (simplified)
    residuals = y - y_pred
    std_err = np.sqrt(np.sum(weights * residuals**2) / (len(y) - 2))
    Ea_err = std_err * np.sqrt(1 / np.sum(weights * (x - np.mean(x))**2))
    D0_err = D0 * std_err
    
    return {
        'D0': D0,
        'D0_err': D0_err,
        'Ea': Ea,
        'Ea_err': Ea_err,
        'r2': r2
    }


def plot_arrhenius(temperatures, diffusion_coeffs, errors, arrhenius_params, output_dir):
    """Create Arrhenius plot."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    T = np.array(temperatures)
    D = np.array(diffusion_coeffs)
    D_err = np.array(errors)
    
    # Left plot: D vs T (log scale)
    ax1.errorbar(T, D, yerr=D_err, fmt='bo', markersize=8, capsize=5, label='Data')
    
    # Add fit line
    if arrhenius_params:
        T_fit = np.linspace(T.min() * 0.9, T.max() * 1.1, 100)
        kB_eV = Boltzmann / electron_volt
        D_fit = arrhenius_params['D0'] * np.exp(-arrhenius_params['Ea'] / (kB_eV * T_fit))
        ax1.plot(T_fit, D_fit, 'r-', linewidth=2, label='Arrhenius fit')
    
    ax1.set_xlabel('Temperature (K)', fontsize=14)
    ax1.set_ylabel('D (cm²/s)', fontsize=14)
    ax1.set_yscale('log')
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.set_title('Diffusion Coefficient vs Temperature', fontsize=16)
    
    # Right plot: Arrhenius plot
    inv_T = 1000 / T
    log_D = np.log10(D)
    log_D_err = 0.434 * D_err / D  # Error in log10
    
    ax2.errorbar(inv_T, log_D, yerr=log_D_err, fmt='ro', markersize=8, capsize=5, label='Data')
    
    # Add fit line
    if arrhenius_params:
        inv_T_fit = 1000 / T_fit
        log_D_fit = np.log10(D_fit)
        ax2.plot(inv_T_fit, log_D_fit, 'r-', linewidth=2, label='Fit')
        
        # Add text box with parameters
        textstr = f'Ea = {arrhenius_params["Ea"]:.3f} ± {arrhenius_params["Ea_err"]:.3f} eV\n'
        textstr += f'D₀ = {arrhenius_params["D0"]:.2e} cm²/s\n'
        textstr += f'R² = {arrhenius_params["r2"]:.3f}'
        
        props = dict(boxstyle='round', facecolor='white', alpha=0.8)
        ax2.text(0.05, 0.95, textstr, transform=ax2.transAxes, fontsize=12,
                verticalalignment='top', bbox=props)
    
    ax2.set_xlabel('1000/T (K⁻¹)', fontsize=14)
    ax2.set_ylabel('log₁₀(D) [cm²/s]', fontsize=14)
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.set_title('Arrhenius Plot', fontsize=16)
    
    plt.tight_layout()
    plot_file = f"{output_dir}/diffusion_data/arrhenius_plot.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved Arrhenius plot: {plot_file}")


def save_results(results, arrhenius_params, output_dir):
    """Save analysis results to files."""
    # Save diffusion coefficients
    with open(f"{output_dir}/diffusion_data/diffusion_coefficients.txt", 'w') as f:
        f.write("# Temperature(K)  D(cm²/s)  D_error(cm²/s)\n")
        for temp, D, D_err in results:
            f.write(f"{temp:6d}  {D:12.6e}  {D_err:12.6e}\n")
    
    # Save Arrhenius parameters
    if arrhenius_params:
        with open(f"{output_dir}/diffusion_data/arrhenius_parameters.txt", 'w') as f:
            f.write("# Arrhenius fit results\n")
            f.write(f"# D = D0 * exp(-Ea/(kB*T))\n")
            f.write(f"#\n")
            f.write(f"D0 = {arrhenius_params['D0']:.6e} ± {arrhenius_params['D0_err']:.6e} cm²/s\n")
            f.write(f"Ea = {arrhenius_params['Ea']:.6f} ± {arrhenius_params['Ea_err']:.6f} eV\n")
            f.write(f"Ea = {arrhenius_params['Ea']*96.485:.2f} ± {arrhenius_params['Ea_err']*96.485:.2f} kJ/mol\n")
            f.write(f"R² = {arrhenius_params['r2']:.6f}\n")
    
    # Create summary report
    with open(f"{output_dir}/analysis_summary.txt", 'w') as f:
        f.write("MatterSim Proton Diffusion Analysis Summary (ASE Version)\n")
        f.write("=" * 60 + "\n\n")
        
        f.write("Diffusion Coefficients:\n")
        f.write("-" * 30 + "\n")
        for temp, D, D_err in sorted(results):
            f.write(f"{temp:4d}K: D = {D:.2e} ± {D_err:.2e} cm²/s\n")
        
        if arrhenius_params and len(results) >= 2:
            f.write(f"\nArrhenius Analysis:\n")
            f.write("-" * 30 + "\n")
            f.write(f"Activation Energy: {arrhenius_params['Ea']:.3f} ± {arrhenius_params['Ea_err']:.3f} eV\n")
            f.write(f"                   ({arrhenius_params['Ea']*96.485:.1f} ± {arrhenius_params['Ea_err']*96.485:.1f} kJ/mol)\n")
            f.write(f"Pre-exponential:   {arrhenius_params['D0']:.2e} ± {arrhenius_params['D0_err']:.2e} cm²/s\n")
            f.write(f"Fit quality (R²):  {arrhenius_params['r2']:.3f}\n")


def main():
    """Main analysis function."""
    args = parse_arguments()
    create_output_dirs(args.output_dir)
    
    print("MatterSim Proton Diffusion Analysis (Pure ASE Version)")
    print("=" * 60)
    print(f"Trajectory directory: {args.traj_dir}")
    print(f"Pattern: {args.pattern}")
    print(f"Time step: {args.time_step} ps")
    print(f"Start fraction: {args.start_fraction}")
    print(f"Fit range: {args.fit_range}")
    print(f"Output directory: {args.output_dir}")
    
    # Find trajectory files
    traj_pattern = os.path.join(args.traj_dir, args.pattern)
    traj_files = glob.glob(traj_pattern)
    
    if not traj_files:
        print(f"\nError: No trajectory files found matching: {traj_pattern}")
        return
    
    print(f"\nFound {len(traj_files)} trajectory files")
    
    # Analyze each trajectory
    results = []
    for traj_file in sorted(traj_files):
        result = analyze_trajectory(traj_file, args)
        if result:
            results.append(result)
    
    if not results:
        print("\nNo successful analyses")
        return
    
    # Sort by temperature
    results.sort(key=lambda x: x[0])
    
    # Print summary
    print(f"\nSummary of Results")
    print("=" * 50)
    for temp, D, D_err in results:
        print(f"T = {temp:4d}K: D = {D:.2e} ± {D_err:.2e} cm²/s")
    
    # Arrhenius analysis if we have enough data points
    arrhenius_params = None
    if len(results) >= 2:
        print("\nPerforming Arrhenius analysis...")
        temperatures = [r[0] for r in results]
        diffusion_coeffs = [r[1] for r in results]
        errors = [r[2] for r in results]
        
        try:
            arrhenius_params = fit_arrhenius(temperatures, diffusion_coeffs, errors)
            print(f"Activation Energy: {arrhenius_params['Ea']:.3f} ± {arrhenius_params['Ea_err']:.3f} eV")
            print(f"Pre-exponential: {arrhenius_params['D0']:.2e} cm²/s")
            
            # Create Arrhenius plot
            plot_arrhenius(temperatures, diffusion_coeffs, errors, arrhenius_params, args.output_dir)
        except Exception as e:
            print(f"Arrhenius fitting failed: {e}")
    else:
        print("\nNeed at least 2 temperature points for Arrhenius analysis")
    
    # Save all results
    save_results(results, arrhenius_params, args.output_dir)
    
    print(f"\nAnalysis complete! Results saved to: {args.output_dir}/")
    print("  - MSD plots: msd_plots/")
    print("  - Diffusion data: diffusion_data/")
    print("  - Summary: analysis_summary.txt")


if __name__ == "__main__":
    main()
