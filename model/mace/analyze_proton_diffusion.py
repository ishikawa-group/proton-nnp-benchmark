import argparse
import os
import glob
import re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.constants import Boltzmann, electron_volt

from ase.io import read, write
import MDAnalysis as mda
from MDAnalysis.analysis import msd


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='MACE proton diffusion analysis')
    
    parser.add_argument('--traj_dir', required=True, help='Directory containing trajectory files')
    parser.add_argument('--pattern', default='md_*K.traj', help='Pattern to match trajectory files')
    parser.add_argument('--proton_selection', default='name H', help='MDAnalysis selection for protons')
    parser.add_argument('--proton_indices', default='', help='Comma-separated proton indices')
    parser.add_argument('--start_fraction', type=float, default=0.1, help='Fraction of trajectory to skip')
    parser.add_argument('--fit_range', default='0.3,0.8', help='MSD fitting range (start,end)')
    parser.add_argument('--output_dir', default='./diffusion_analysis', help='Output directory')
    parser.add_argument('--time_step', type=float, default=0.5, help='Time step in ps')
    parser.add_argument('--msd_type', default='xyz', choices=['xyz', 'xy', 'yz', 'xz', 'x', 'y', 'z'])
    parser.add_argument('--use_fft', action='store_true', help='Use FFT algorithm')
    parser.add_argument('--min_fit_points', type=int, default=10, help='Minimum points for fitting')
    
    return parser.parse_args()


def create_output_dirs(output_dir):
    """Create output directories."""
    for subdir in ['msd_plots', 'diffusion_data', 'temp']:
        os.makedirs(os.path.join(output_dir, subdir), exist_ok=True)


def extract_temperature(filename):
    """Extract temperature from filename (md_300K.traj -> 300)."""
    match = re.search(r'(\d+)K', filename)
    return int(match.group(1)) if match else None


def get_proton_indices(traj_file, n_protons_expected=None):
    """Extract proton indices from trajectory file."""
    atoms = read(traj_file, index=0)
    symbols = atoms.get_chemical_symbols()
    h_indices = [i for i, symbol in enumerate(symbols) if symbol == 'H']
    
    print(f"Found {len(h_indices)} hydrogen atoms")
    
    if n_protons_expected and len(h_indices) >= n_protons_expected:
        return h_indices[-n_protons_expected:]
    return h_indices


def convert_traj_to_xyz(traj_file, temp_dir):
    """Convert ASE trajectory to XYZ format."""
    atoms_list = read(traj_file, index=':')
    xyz_file = os.path.join(temp_dir, f"temp_{os.path.basename(traj_file)}.xyz")
    write(xyz_file, atoms_list)
    return xyz_file


def select_protons(universe, selection, proton_indices=None):
    """Select protons with multiple strategies."""
    # Try specific indices first
    if proton_indices:
        valid_indices = [i for i in proton_indices if i < len(universe.atoms)]
        if valid_indices:
            return universe.atoms[valid_indices]
    
    # Try selection strategies
    strategies = [selection, 'name H*', 'type H*', 'mass < 2.0', 'element H']
    
    for strategy in strategies:
        try:
            protons = universe.select_atoms(strategy)
            if len(protons) > 0:
                print(f"Selected {len(protons)} protons using: {strategy}")
                return protons
        except:
            continue
    
    raise ValueError("No protons found with any selection strategy")


def calculate_msd_mdanalysis(traj_file, args, temp_dir):
    """Calculate MSD using MDAnalysis."""
    # Convert trajectory if needed
    if traj_file.endswith('.traj'):
        xyz_file = convert_traj_to_xyz(traj_file, temp_dir)
    else:
        xyz_file = traj_file
    
    # Load trajectory
    universe = mda.Universe(xyz_file)
    
    # Set the timestep to avoid MDAnalysis warning
    # XYZ files don't contain time information, so we need to set it manually
    for ts in universe.trajectory:
        ts.dt = args.time_step  # in ps
    
    print(f"Loaded {len(universe.trajectory)} frames, {len(universe.atoms)} atoms")
    print(f"Set timestep dt = {args.time_step} ps for all frames")
    
    # Parse proton indices
    proton_indices = []
    if args.proton_indices:
        try:
            proton_indices = [int(i.strip()) for i in args.proton_indices.split(',') if i.strip()]
        except ValueError:
            print(f"Error parsing proton indices: {args.proton_indices}")
    
    # Select protons
    protons = select_protons(universe, args.proton_selection, proton_indices)
    
    # Calculate frames to use
    n_frames = len(universe.trajectory)
    start_frame = int(n_frames * args.start_fraction)
    
    if start_frame >= n_frames - args.min_fit_points:
        start_frame = max(0, n_frames - args.min_fit_points)
    
    print(f"Using frames {start_frame} to {n_frames-1} ({n_frames-start_frame} frames)")
    
    # Calculate MSD
    msd_analysis = msd.EinsteinMSD(protons, msd_type=args.msd_type, fft=args.use_fft)
    msd_analysis.run(start=start_frame, verbose=False)
    
    time_points = np.arange(len(msd_analysis.results.timeseries)) * args.time_step
    msd_values = msd_analysis.results.timeseries
    
    print(f"MSD calculation completed: {len(time_points)} time points")
    return time_points, msd_values


def calculate_msd_ase(traj_file, proton_indices, start_fraction, time_step):
    """Calculate MSD using ASE (fallback method)."""
    trajectory = read(traj_file, index=':')
    n_frames = len(trajectory)
    
    if not proton_indices:
        return None, None
    
    start_frame = int(n_frames * start_fraction)
    n_frames_used = n_frames - start_frame
    n_protons = len(proton_indices)
    positions = np.zeros((n_frames_used, n_protons, 3))
    
    # Extract positions
    for i, frame_idx in enumerate(range(start_frame, n_frames)):
        atoms = trajectory[frame_idx]
        for j, p_idx in enumerate(proton_indices):
            if p_idx < len(atoms):
                positions[i, j] = atoms.positions[p_idx]
    
    # Calculate MSD
    msd_values = []
    time_points = []
    
    for dt in range(1, n_frames_used // 2):
        msd_sum = 0
        count = 0
        
        for start_idx in range(n_frames_used - dt):
            end_idx = start_idx + dt
            displacement = positions[end_idx] - positions[start_idx]
            sq_displacement = np.sum(displacement**2, axis=1)
            msd_sum += np.mean(sq_displacement)
            count += 1
        
        if count > 0:
            msd_values.append(msd_sum / count)
            time_points.append(dt * time_step)
    
    return np.array(time_points), np.array(msd_values)


def fit_diffusion_coefficient(time_points, msd_values, fit_range, dimensionality, min_fit_points):
    """Fit MSD to extract diffusion coefficient."""
    start_frac, end_frac = map(float, fit_range.split(','))
    n_points = len(time_points)
    
    start_idx = max(1, int(n_points * start_frac))
    end_idx = min(n_points, int(n_points * end_frac))
    
    # Ensure minimum fit points
    if end_idx - start_idx < min_fit_points:
        start_idx = 1
        end_idx = n_points
        if end_idx - start_idx < min_fit_points:
            raise ValueError(f"Too few points for fitting: {end_idx - start_idx} < {min_fit_points}")
    
    t_fit = time_points[start_idx:end_idx]
    msd_fit = msd_values[start_idx:end_idx]
    
    print(f"Fitting MSD using {len(t_fit)} points from t={t_fit[0]:.1f} to t={t_fit[-1]:.1f} ps")
    
    # Linear fit through origin: MSD = slope * t
    slope = np.sum(t_fit * msd_fit) / np.sum(t_fit**2)
    
    # Calculate R-squared
    y_pred = slope * t_fit
    ss_res = np.sum((msd_fit - y_pred) ** 2)
    ss_tot = np.sum((msd_fit - np.mean(msd_fit)) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    # Estimate error
    residuals = msd_fit - y_pred
    mse = np.mean(residuals**2)
    slope_err = np.sqrt(mse / np.sum(t_fit**2))
    
    # Convert to diffusion coefficient
    if dimensionality == 'xyz':
        factor = 6.0
    elif dimensionality in ['xy', 'yz', 'xz']:
        factor = 4.0
    else:
        factor = 2.0
    
    D = slope / factor  # Å²/ps
    D_err = slope_err / factor
    
    # Convert to cm²/s
    D_cm2_s = D * 1e-4
    D_err_cm2_s = D_err * 1e-4
    
    print(f"Diffusion coefficient: {D_cm2_s:.2e} ± {D_err_cm2_s:.2e} cm²/s (R² = {r_squared:.4f})")
    return D_cm2_s, D_err_cm2_s, slope, slope_err, r_squared


def analyze_trajectory(traj_file, args, temp_dir):
    """Analyze single trajectory file."""
    temperature = extract_temperature(traj_file)
    if temperature is None:
        return None
    
    print(f"\nProcessing {temperature}K: {os.path.basename(traj_file)}")
    
    # Try MDAnalysis first, fallback to ASE
    try:
        time_points, msd_values = calculate_msd_mdanalysis(traj_file, args, temp_dir)
    except Exception as e:
        print(f"MDAnalysis failed: {e}, trying ASE fallback")
        proton_indices = get_proton_indices(traj_file) if not args.proton_indices else [
            int(i.strip()) for i in args.proton_indices.split(',') if i.strip()
        ]
        time_points, msd_values = calculate_msd_ase(traj_file, proton_indices, args.start_fraction, args.time_step)
    
    if time_points is None or msd_values is None:
        print(f"Failed to calculate MSD for {temperature}K")
        return None
    
    # Fit diffusion coefficient
    try:
        D, D_err, slope, slope_err, r_squared = fit_diffusion_coefficient(
            time_points, msd_values, args.fit_range, args.msd_type, args.min_fit_points
        )
        
        # Plot MSD
        plot_msd(time_points, msd_values, temperature, args.output_dir, 
                (D, D_err, slope, slope_err, r_squared), args.fit_range)
        
        return (temperature, D, D_err, r_squared)
    except Exception as e:
        print(f"Fitting failed for {temperature}K: {e}")
        return None


def plot_msd(time_points, msd_values, temperature, output_dir, fit_params, fit_range):
    """Plot MSD vs time."""
    plt.figure(figsize=(10, 8))
    plt.plot(time_points, msd_values, 'b-', linewidth=2, label='MSD data')
    
    if fit_params and fit_params[0] is not None:
        D, D_err, slope, slope_err, r_squared = fit_params
        
        start_frac, end_frac = map(float, fit_range.split(','))
        n_points = len(time_points)
        start_idx = max(1, int(n_points * start_frac))
        end_idx = min(n_points, int(n_points * end_frac))
        
        t_fit = time_points[start_idx:end_idx]
        msd_fit = slope * t_fit
        plt.plot(t_fit, msd_fit, 'r--', linewidth=2, 
                label=f'Linear fit: D = {D:.2e}±{D_err:.2e} cm²/s (R² = {r_squared:.3f})')
        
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


def fit_arrhenius(temperatures, diffusion_coeffs, errors):
    """Fit Arrhenius equation."""
    T = np.array(temperatures)
    D = np.array(diffusion_coeffs)
    D_err = np.array(errors)
    
    # Remove invalid data
    valid_mask = (D > 0) & np.isfinite(D) & np.isfinite(D_err)
    T, D, D_err = T[valid_mask], D[valid_mask], D_err[valid_mask]
    
    if len(T) < 2:
        return None
    
    def arrhenius_fit(T, D0, Ea):
        kB_eV = 8.617e-5
        return D0 * np.exp(-Ea / (kB_eV * T))
    
    try:
        popt, pcov = curve_fit(arrhenius_fit, T, D, p0=[1e-4, 0.5], sigma=D_err, maxfev=5000)
        D0, Ea = popt
        D0_err, Ea_err = np.sqrt(np.diag(pcov))
        
        print(f"\nArrhenius fit results:")
        print(f"  Activation Energy: {Ea:.3f} ± {Ea_err:.3f} eV ({Ea*96.485:.1f} ± {Ea_err*96.485:.1f} kJ/mol)")
        print(f"  Pre-exponential: {D0:.2e} ± {D0_err:.2e} cm²/s")
        
        return {'D0': D0, 'D0_err': D0_err, 'Ea': Ea, 'Ea_err': Ea_err}
    except Exception as e:
        print(f"Arrhenius fitting failed: {e}")
        return None


def plot_arrhenius(temperatures, diffusion_coeffs, errors, output_dir, arrhenius_results):
    """Create Arrhenius plot."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    T = np.array(temperatures)
    D = np.array(diffusion_coeffs)
    D_err = np.array(errors)
    
    # Linear scale plot
    ax1.errorbar(T, D, yerr=D_err, fmt='bo', markersize=8, capsize=5)
    ax1.set_xlabel('Temperature (K)', fontsize=14)
    ax1.set_ylabel('Diffusion Coefficient (cm²/s)', fontsize=14)
    ax1.set_title('Diffusion vs Temperature', fontsize=16)
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    # Arrhenius plot
    inv_T = 1000 / T
    log_D = np.log(D)
    log_D_err = D_err / D
    
    ax2.errorbar(inv_T, log_D, yerr=log_D_err, fmt='ro', markersize=8, capsize=5)
    ax2.set_xlabel('1000/T (K⁻¹)', fontsize=14)
    ax2.set_ylabel('ln(D)', fontsize=14)
    ax2.set_title('Arrhenius Plot', fontsize=16)
    ax2.grid(True, alpha=0.3)
    
    # Plot fit if available
    if arrhenius_results:
        D0, Ea = arrhenius_results['D0'], arrhenius_results['Ea']
        T_fit = np.linspace(T.min(), T.max(), 100)
        D_fit = D0 * np.exp(-Ea / (8.617e-5 * T_fit))
        ax1.plot(T_fit, D_fit, 'r-', linewidth=2, 
                label=f'Arrhenius fit\nEa = {Ea:.3f} eV\nD₀ = {D0:.2e} cm²/s')
        ax1.legend(fontsize=12)
        
        inv_T_fit = 1000 / T_fit
        log_D_fit = np.log(D_fit)
        ax2.plot(inv_T_fit, log_D_fit, 'r-', linewidth=2)
    
    plt.tight_layout()
    plot_file = f"{output_dir}/diffusion_data/arrhenius_plot.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()


def save_results(results, arrhenius_results, output_dir, args):
    """Save analysis results."""
    # Save diffusion coefficients
    with open(f"{output_dir}/diffusion_data/diffusion_coefficients.txt", 'w') as f:
        f.write("# Temperature(K) D(cm²/s) D_error(cm²/s) R_squared\n")
        for temp, D, D_err, r_squared in results:
            f.write(f"{temp} {D:.6e} {D_err:.6e} {r_squared:.6f}\n")
    
    # Save Arrhenius parameters
    if arrhenius_results:
        with open(f"{output_dir}/diffusion_data/arrhenius_parameters.txt", 'w') as f:
            f.write("# MACE Arrhenius Analysis Results\n")
            f.write(f"Pre-exponential D0 = {arrhenius_results['D0']:.6e} ± {arrhenius_results['D0_err']:.6e} cm²/s\n")
            f.write(f"Activation energy Ea = {arrhenius_results['Ea']:.6f} ± {arrhenius_results['Ea_err']:.6f} eV\n")
            f.write(f"Activation energy Ea = {arrhenius_results['Ea']*96.485:.2f} ± {arrhenius_results['Ea_err']*96.485:.2f} kJ/mol\n")
    
    # Create summary
    with open(f"{output_dir}/analysis_summary.txt", 'w') as f:
        f.write("MACE Proton Diffusion Analysis Summary\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("Analysis Parameters:\n")
        f.write(f"  Start fraction: {args.start_fraction}\n")
        f.write(f"  Fit range: {args.fit_range}\n")
        f.write(f"  MSD type: {args.msd_type}\n")
        f.write(f"  Time step: {args.time_step} ps\n")
        f.write(f"  Min fit points: {args.min_fit_points}\n\n")
        
        f.write("Diffusion Coefficients:\n")
        f.write("-" * 25 + "\n")
        f.write("Temp(K)    D(cm²/s)           Error(cm²/s)       R²\n")
        f.write("-" * 55 + "\n")
        for temp, D, D_err, r_squared in results:
            f.write(f"{temp:4d}   {D:.3e}   {D_err:.3e}   {r_squared:.4f}\n")
        
        if arrhenius_results:
            f.write(f"\nArrhenius Analysis:\n")
            f.write("-" * 20 + "\n")
            f.write(f"Activation Energy: {arrhenius_results['Ea']:.3f} ± {arrhenius_results['Ea_err']:.3f} eV\n")
            f.write(f"                 : {arrhenius_results['Ea']*96.485:.1f} ± {arrhenius_results['Ea_err']*96.485:.1f} kJ/mol\n")
            f.write(f"Pre-exponential: {arrhenius_results['D0']:.2e} ± {arrhenius_results['D0_err']:.2e} cm²/s\n")


def main():
    """Main analysis function."""
    args = parse_arguments()
    create_output_dirs(args.output_dir)
    
    print("MACE Proton Diffusion Analysis")
    print("=" * 40)
    print(f"Trajectory directory: {args.traj_dir}")
    print(f"Pattern: {args.pattern}")
    print(f"Start fraction: {args.start_fraction}")
    print(f"Fit range: {args.fit_range}")
    print(f"Time step: {args.time_step} ps")
    print(f"Min fit points: {args.min_fit_points}")
    
    # Find trajectory files
    temp_dir = f"{args.output_dir}/temp"
    traj_pattern = os.path.join(args.traj_dir, args.pattern)
    traj_files = glob.glob(traj_pattern)
    
    if not traj_files:
        print(f"No trajectory files found matching: {traj_pattern}")
        return
    
    print(f"\nFound {len(traj_files)} trajectory files")
    
    # Process trajectories
    results = []
    for traj_file in sorted(traj_files):
        result = analyze_trajectory(traj_file, args, temp_dir)
        if result:
            results.append(result)
    
    if not results:
        print("No successful analyses")
        return
    
    # Sort by temperature
    results.sort(key=lambda x: x[0])
    
    print(f"\nSummary of Results")
    print("=" * 50)
    for temp, D, D_err, r_squared in results:
        print(f"T = {temp:4d}K: D = {D:.2e} ± {D_err:.2e} cm²/s (R² = {r_squared:.3f})")
    
    # Arrhenius analysis
    arrhenius_results = None
    if len(results) >= 2:
        temperatures = [r[0] for r in results]
        diffusion_coeffs = [r[1] for r in results]
        errors = [r[2] for r in results]
        
        arrhenius_results = fit_arrhenius(temperatures, diffusion_coeffs, errors)
        plot_arrhenius(temperatures, diffusion_coeffs, errors, args.output_dir, arrhenius_results)
    
    # Save results
    save_results(results, arrhenius_results, args.output_dir, args)
    
    print(f"\nAnalysis complete! Results saved to: {args.output_dir}")
    
    # Cleanup temp files
    import shutil
    try:
        shutil.rmtree(temp_dir)
    except:
        pass


if __name__ == "__main__":
    main()
