import argparse
import os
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
    parser = argparse.ArgumentParser(description='CHGNet proton diffusion analysis')
    
    parser.add_argument('--traj_dir', required=True, help='Directory containing trajectory files')
    parser.add_argument('--pattern', default='md_*K.traj', help='Pattern to match trajectory files')
    parser.add_argument('--proton_selection', default='name H', help='MDAnalysis selection for protons')
    parser.add_argument('--start_fraction', type=float, default=0.1, help='Fraction of trajectory to skip')
    parser.add_argument('--fit_range', default='0.1,0.9', help='MSD fitting range (start,end)')
    parser.add_argument('--output_dir', default='./diffusion_analysis', help='Output directory')
    parser.add_argument('--time_step', type=float, default=0.5, help='Time step in ps')
    parser.add_argument('--msd_type', default='xyz', choices=['xyz', 'xy', 'yz', 'xz', 'x', 'y', 'z'])
    parser.add_argument('--use_fft', action='store_true', help='Use FFT algorithm')
    
    return parser.parse_args()


def create_output_dirs(output_dir):
    """Create output directories."""
    for subdir in ['msd_plots', 'data', 'temp']:
        os.makedirs(os.path.join(output_dir, subdir), exist_ok=True)


def extract_temperature(filename):
    """Extract temperature from filename (md_300K.traj -> 300)."""
    try:
        return int(filename.split('md_')[1].split('K')[0])
    except (IndexError, ValueError):
        return None


def convert_traj_to_xyz(traj_file, temp_dir):
    """Convert ASE trajectory to XYZ format."""
    base_name = Path(traj_file).stem
    xyz_file = os.path.join(temp_dir, f"{base_name}.xyz")
    
    atoms_list = read(traj_file, index=':')
    write(xyz_file, atoms_list, format='xyz')
    print(f"  Converted {len(atoms_list)} frames to XYZ")
    return xyz_file


def select_protons(universe, selection):
    """Select protons with fallback strategies."""
    strategies = [selection, 'name H*', 'type H*', 'mass < 2.0']
    
    for strategy in strategies:
        try:
            protons = universe.select_atoms(strategy)
            if len(protons) > 0:
                return protons
        except:
            continue
    
    raise ValueError("No protons found with any selection strategy")


def calculate_msd(protons, start_frame, msd_type, use_fft):
    """Calculate mean square displacement."""
    msd_analyzer = msd.EinsteinMSD(protons, msd_type=msd_type, fft=use_fft)
    msd_analyzer.run(start=start_frame, verbose=False)
    return msd_analyzer.results.timeseries


def fit_diffusion_coefficient(msd_values, time_step, msd_type, fit_range):
    """Fit MSD to extract diffusion coefficient."""
    start_frac, end_frac = map(float, fit_range.split(','))
    n_points = len(msd_values)
    
    start_idx = max(1, int(n_points * start_frac))
    end_idx = min(n_points, int(n_points * end_frac))
    
    if end_idx - start_idx < 5:
        raise ValueError("Insufficient points for fitting")
    
    time_array = np.arange(start_idx, end_idx) * time_step
    msd_data = msd_values[start_idx:end_idx]
    
    # Remove invalid values
    valid_mask = np.isfinite(time_array) & np.isfinite(msd_data) & (msd_data >= 0)
    time_array = time_array[valid_mask]
    msd_data = msd_data[valid_mask]
    
    # Dimensionality factor
    dim_factor = len(msd_type) if len(msd_type) > 1 else 1
    
    # Linear fit: MSD = 2*d*D*t
    def linear_model(t, D):
        return 2 * dim_factor * D * t
    
    popt, pcov = curve_fit(linear_model, time_array, msd_data, bounds=(0, np.inf))
    D = popt[0]
    D_error = np.sqrt(pcov[0, 0])
    
    # Calculate R-squared
    y_pred = linear_model(time_array, D)
    ss_res = np.sum((msd_data - y_pred) ** 2)
    ss_tot = np.sum((msd_data - np.mean(msd_data)) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    print(f"    D = {D:.3e} Å²/ps, R² = {r_squared:.3f}")
    return D, D_error


def analyze_trajectory(traj_file, args, temp_dir):
    """Analyze single trajectory file."""
    temperature = extract_temperature(os.path.basename(traj_file))
    if temperature is None:
        return None, None, None, None
    
    print(f"\nAnalyzing {temperature}K: {traj_file}")
    
    # Convert trajectory format if needed
    if traj_file.endswith('.traj'):
        xyz_file = convert_traj_to_xyz(traj_file, temp_dir)
    else:
        xyz_file = traj_file
    
    # Load trajectory
    universe = mda.Universe(xyz_file)
    # Set the correct time step to avoid MDAnalysis warning
    universe.trajectory.dt = args.time_step
    print(f"  Loaded {len(universe.trajectory)} frames, {len(universe.atoms)} atoms")
    print(f"  Set time step to {args.time_step} ps")
    
    # Select protons
    protons = select_protons(universe, args.proton_selection)
    print(f"  Selected {len(protons)} protons")
    
    # Calculate frames to use
    total_frames = len(universe.trajectory)
    start_frame = int(total_frames * args.start_fraction)
    effective_frames = total_frames - start_frame
    
    if effective_frames < 10:
        start_frame = max(0, total_frames - 10)
        effective_frames = total_frames - start_frame
    
    print(f"  Using frames {start_frame}-{total_frames-1} ({effective_frames} frames)")
    
    # Calculate MSD
    timeseries = calculate_msd(protons, start_frame, args.msd_type, args.use_fft)
    
    if len(timeseries) < 5:
        print("  Error: Insufficient MSD data")
        return temperature, None, None, None
    
    # Fit diffusion coefficient
    try:
        D, D_error = fit_diffusion_coefficient(timeseries, args.time_step, args.msd_type, args.fit_range)
        D_cm2s = D * 1e-4  # Convert to cm²/s
        D_error_cm2s = D_error * 1e-4
        print(f"  Diffusion: {D_cm2s:.2e} ± {D_error_cm2s:.2e} cm²/s")
        return temperature, D, D_error, timeseries
    except Exception as e:
        print(f"  Fitting failed: {e}")
        return temperature, None, None, None


def plot_msd(temperature, timeseries, time_step, D, fit_range, output_dir):
    """Plot individual MSD curve."""
    if timeseries is None:
        return
    
    time_array = np.arange(len(timeseries)) * time_step
    
    plt.figure(figsize=(10, 6))
    plt.plot(time_array, timeseries, 'o-', markersize=2, alpha=0.7, label='MSD data')
    
    # Highlight fit region
    start_frac, end_frac = map(float, fit_range.split(','))
    n_points = len(timeseries)
    start_idx = max(1, int(n_points * start_frac))
    end_idx = min(n_points, int(n_points * end_frac))
    
    fit_time = time_array[start_idx:end_idx]
    fit_msd = timeseries[start_idx:end_idx]
    plt.plot(fit_time, fit_msd, 'ro-', markersize=3, alpha=0.8, 
             label=f'Fit region ({start_frac*100:.0f}%-{end_frac*100:.0f}%)')
    
    # Plot fit line
    if D is not None:
        fit_line = 6 * D * fit_time  # 3D MSD = 6*D*t
        plt.plot(fit_time, fit_line, '--', color='red', linewidth=2,
                 label=f'Linear fit: D = {D*1e-4:.2e} cm²/s')
    
    plt.xlabel('Time (ps)')
    plt.ylabel('MSD (Å²)')
    plt.title(f'Mean Square Displacement at {temperature}K')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plot_file = os.path.join(output_dir, "msd_plots", f"msd_{temperature}K.png")
    plt.savefig(plot_file, dpi=300)
    plt.close()


def fit_arrhenius(temperatures, diffusion_coeffs, errors=None):
    """Fit Arrhenius equation: D = D0 * exp(-Ea/kT)."""
    kB_eV = Boltzmann / electron_volt
    
    x = 1.0 / (kB_eV * np.array(temperatures))
    y = np.log(np.array(diffusion_coeffs))
    
    weights = None
    if errors is not None:
        weights = np.array(diffusion_coeffs) / np.array(errors)
    
    params, cov = np.polyfit(x, y, 1, w=weights, cov=True)
    slope, intercept = params
    
    Ea = -slope  # eV
    D0 = np.exp(intercept)
    
    Ea_error = np.sqrt(cov[0, 0]) if cov is not None else 0.0
    D0_error = D0 * np.sqrt(cov[1, 1]) if cov is not None else 0.0
    
    return D0, Ea, D0_error, Ea_error


def plot_arrhenius(temperatures, diffusion_coeffs, errors, D0, Ea, D0_error, Ea_error, output_file, fit_range):
    """Create Arrhenius plot."""
    x_data = 1000 / np.array(temperatures)
    y_data = np.log10(diffusion_coeffs)
    
    plt.figure(figsize=(10, 8))
    
    if errors is not None:
        y_errors = np.array(errors) / (np.array(diffusion_coeffs) * np.log(10))
        plt.errorbar(x_data, y_data, yerr=y_errors, fmt='o', markersize=8, 
                     capsize=5, label='Data')
    else:
        plt.plot(x_data, y_data, 'o', markersize=8, label='Data')
    
    # Plot fit line
    x_fit = np.linspace(min(x_data) * 0.9, max(x_data) * 1.1, 100)
    kB_eV = Boltzmann / electron_volt
    y_fit = np.log10(D0 * np.exp(-Ea / (kB_eV * 1000 / x_fit)))
    plt.plot(x_fit, y_fit, '-', color='red', linewidth=2,
             label=f'Fit: Ea = {Ea:.2f} ± {Ea_error:.2f} eV')
    
    # Add text box with results
    textstr = f'D₀ = {D0*1e-4:.2e} ± {D0_error*1e-4:.2e} cm²/s\n'
    textstr += f'Ea = {Ea:.3f} ± {Ea_error:.3f} eV\n'
    textstr += f'Ea = {Ea*96.485:.1f} ± {Ea_error*96.485:.1f} kJ/mol\n'
    textstr += f'Fit range: {fit_range}'
    
    plt.text(0.05, 0.95, textstr, transform=plt.gca().transAxes, 
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
             verticalalignment='top')
    
    plt.xlabel('1000/T (K⁻¹)')
    plt.ylabel('log₁₀(D) [cm²/s]')
    plt.title('Arrhenius Plot - Proton Diffusion')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(output_file, dpi=300)
    plt.close()


def save_results(results, output_dir):
    """Save diffusion coefficients to CSV file."""
    data_file = os.path.join(output_dir, "data", "diffusion_coefficients.csv")
    with open(data_file, 'w') as f:
        f.write("Temperature(K),D(Å²/ps),Error(Å²/ps),D(cm²/s),Error(cm²/s)\n")
        for temp, D, D_error, _ in results:
            D_cm2s = D * 1e-4
            D_error_cm2s = D_error * 1e-4
            f.write(f"{temp},{D},{D_error},{D_cm2s},{D_error_cm2s}\n")
    return data_file


def main():
    """Main analysis function."""
    args = parse_arguments()
    create_output_dirs(args.output_dir)
    
    print("CHGNet Proton Diffusion Analysis")
    print("================================")
    print(f"Fit range: {args.fit_range}")
    print(f"Start fraction: {args.start_fraction}")
    print(f"Time step: {args.time_step} ps")
    
    # Find trajectory files
    traj_dir = Path(args.traj_dir)
    traj_files = sorted(list(traj_dir.glob(args.pattern)))
    
    if not traj_files:
        print(f"No files found matching pattern: {args.pattern}")
        return
    
    print(f"Found {len(traj_files)} trajectory files")
    
    # Create temporary directory
    temp_dir = os.path.join(args.output_dir, "temp")
    
    # Analyze each trajectory
    results = []
    for traj_file in traj_files:
        result = analyze_trajectory(str(traj_file), args, temp_dir)
        
        if result[1] is not None:  # If diffusion coefficient calculated successfully
            results.append(result)
            # Plot individual MSD
            plot_msd(result[0], result[3], args.time_step, result[1], args.fit_range, args.output_dir)
    
    if not results:
        print("No successful analyses")
        return
    
    # Sort by temperature
    results.sort(key=lambda x: x[0])
    
    # Save results
    data_file = save_results(results, args.output_dir)
    print(f"\nResults saved to: {data_file}")
    
    # Arrhenius analysis
    if len(results) >= 3:
        temperatures = [r[0] for r in results]
        diffusion_coeffs = [r[1] * 1e-4 for r in results]  # Convert to cm²/s
        errors = [r[2] * 1e-4 for r in results]
        
        D0, Ea, D0_error, Ea_error = fit_arrhenius(temperatures, diffusion_coeffs, errors)
        
        print(f"\nArrhenius Analysis:")
        print(f"D₀ = {D0:.2e} ± {D0_error:.2e} cm²/s")
        print(f"Ea = {Ea:.3f} ± {Ea_error:.3f} eV ({Ea*96.485:.1f} ± {Ea_error*96.485:.1f} kJ/mol)")
        
        # Plot Arrhenius
        arrhenius_file = os.path.join(args.output_dir, "data", "arrhenius_plot.png")
        plot_arrhenius(temperatures, diffusion_coeffs, errors, 
                      D0, Ea, D0_error, Ea_error, arrhenius_file, args.fit_range)
        print(f"Arrhenius plot saved: {arrhenius_file}")
    
    # Cleanup
    try:
        import shutil
        shutil.rmtree(temp_dir)
    except:
        pass
    
    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()
