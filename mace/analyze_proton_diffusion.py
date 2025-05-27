import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.constants import Boltzmann, electron_volt
from pathlib import Path
import tempfile

import MDAnalysis as mda
from MDAnalysis.analysis import msd

# ASE for trajectory conversion
try:
    from ase.io import read, write
    HAS_ASE = True
except ImportError:
    HAS_ASE = False
    print("Warning: ASE not available")


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='MACE MD proton diffusion analysis')
    
    parser.add_argument('--traj_dir', type=str, required=True,
                        help='Directory containing trajectory files')
    parser.add_argument('--pattern', type=str, default='md_*K.traj',
                        help='Pattern to match trajectory files')
    parser.add_argument('--proton_selection', type=str, default='name H',
                        help='MDAnalysis selection for protons')
    parser.add_argument('--proton_indices', type=str, default='',
                        help='Legacy: Comma-separated proton indices (converted to selection)')
    parser.add_argument('--start_fraction', type=float, default=0.1,
                        help='Fraction of trajectory to skip at start (default: 0.1 = 10%)')
    parser.add_argument('--output_dir', type=str, default='./diffusion_analysis',
                        help='Output directory')
    parser.add_argument('--time_step', type=float, default=0.5,
                        help='Time step between frames in ps')
    parser.add_argument('--msd_type', type=str, default='xyz',
                        choices=['xyz', 'xy', 'yz', 'xz', 'x', 'y', 'z'],
                        help='MSD dimensionality')
    parser.add_argument('--use_fft', action='store_true',
                        help='Use FFT algorithm (requires tidynamics)')
    
    # Legacy compatibility
    parser.add_argument('--start_time', type=int, default=0,
                        help='Legacy: Starting frame (converted to fraction)')
    
    return parser.parse_args()


def create_directories(output_dir):
    """Create output directories"""
    dirs = [output_dir, f"{output_dir}/msd_plots", f"{output_dir}/data", f"{output_dir}/temp"]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def extract_temperature(filename):
    """Extract temperature from filename (md_300K.traj -> 300)"""
    try:
        return int(filename.split('md_')[1].split('K')[0])
    except:
        return None


def convert_trajectory_format(traj_file, temp_dir):
    """Convert trajectory to format compatible with MDAnalysis"""
    if not HAS_ASE:
        raise ImportError("ASE required for trajectory conversion")
    
    base_name = Path(traj_file).stem
    
    # Try different output formats for better MDAnalysis compatibility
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


def analyze_single_trajectory(traj_file, proton_selection, start_fraction, time_step, 
                            msd_type, use_fft, temp_dir):
    """Analyze single trajectory using MDAnalysis"""
    
    temperature = extract_temperature(os.path.basename(traj_file))
    if temperature is None:
        print(f"Warning: Cannot extract temperature from {traj_file}")
        return None, None, None, None
    
    print(f"\nAnalyzing {temperature}K trajectory: {traj_file}")
    
    try:
        # Convert trajectory format if needed
        if traj_file.endswith('.traj'):
            converted_file = convert_trajectory_format(traj_file, temp_dir)
            if converted_file is None:
                return temperature, None, None, None
        else:
            converted_file = traj_file
        
        # Load with MDAnalysis
        u = mda.Universe(converted_file)
        print(f"  Loaded {len(u.trajectory)} frames with {len(u.atoms)} atoms")
        
        # Select protons with multiple fallback strategies
        try:
            protons = u.select_atoms(proton_selection)
        except:
            # Fallback 1: try different hydrogen naming conventions
            try:
                protons = u.select_atoms('name H* or type H*')
            except:
                # Fallback 2: select by mass (hydrogen < 2.0 amu)
                try:
                    protons = u.select_atoms('mass < 2.0')
                except:
                    # Fallback 3: try element-based selection
                    try:
                        protons = u.select_atoms('element H')
                    except:
                        protons = []
        
        if len(protons) == 0:
            print(f"  Error: No protons found with any selection strategy")
            print(f"  Available atom names: {set(u.atoms.names)}")
            return temperature, None, None, None
        
        print(f"  Selected {len(protons)} protons")
        
        # Calculate start_frame based on fraction
        total_frames = len(u.trajectory)
        start_frame = int(total_frames * start_fraction)
        
        # Ensure we have enough frames for analysis
        effective_frames = total_frames - start_frame
        if effective_frames < 10:
            print(f"  Warning: Only {effective_frames} frames available after skipping {start_fraction*100:.1f}%")
            # Reduce start fraction to ensure at least 10 frames
            start_frame = max(0, total_frames - 10)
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
        
        print(f"  MSD analysis completed: {n_frames} frames, timeseries length: {len(timeseries) if timeseries is not None else 'None'}")
        
        # Debug: print first few MSD values
        if timeseries is not None and len(timeseries) > 0:
            print(f"  First few MSD values: {timeseries[:min(5, len(timeseries))]}")
        
        if n_frames < 5 or timeseries is None or len(timeseries) < 5:
            print(f"  Error: Insufficient data for analysis")
            return temperature, None, None, None
        
        # Fit diffusion coefficient
        D, D_error = fit_diffusion(timeseries, time_step, msd_type)
        
        if D is None:
            print("  Error: Diffusion fit failed")
            return temperature, None, None, None
        
        # Convert units
        D_cm2s = D * 1e-4  # Å²/ps to cm²/s
        D_error_cm2s = D_error * 1e-4
        
        print(f"  Diffusion coefficient: {D_cm2s:.2e} ± {D_error_cm2s:.2e} cm²/s")
        
        return temperature, D, D_error, timeseries
        
    except Exception as e:
        print(f"  Analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return temperature, None, None, None


def fit_diffusion(msd_values, time_step, msd_type):
    """Fit MSD to extract diffusion coefficient using proportional ranges"""
    try:
        n_points = len(msd_values)
        print(f"    Fitting diffusion: {n_points} data points")
        
        if n_points < 5:
            print(f"    Error: Too few points for fitting ({n_points})")
            return None, None
        
        # Use proportional fitting range - consistent with CHGNet approach
        start_fraction = 0.1   # Skip first 10% (avoid ballistic regime)
        end_fraction = 0.9     # Use up to 90% (avoid noisy end)
        
        start_idx = max(1, int(n_points * start_fraction))
        end_idx = min(n_points, int(n_points * end_fraction))
        
        # Ensure we have at least 5 points for fitting
        if end_idx - start_idx < 5:
            start_idx = 1
            end_idx = n_points
        
        # Time array
        time_array = np.arange(start_idx, end_idx) * time_step
        msd_fit_data = msd_values[start_idx:end_idx]
        
        print(f"    Using fit range: {start_fraction*100:.1f}% to {end_fraction*100:.1f}% (frames {start_idx} to {end_idx-1})")
        print(f"    Time range: {time_array[0]:.2f} to {time_array[-1]:.2f} ps")
        print(f"    MSD range: {msd_fit_data[0]:.6f} to {msd_fit_data[-1]:.6f} Å²")
        
        # Remove any NaN or inf values
        valid_mask = np.isfinite(time_array) & np.isfinite(msd_fit_data) & (msd_fit_data >= 0)
        time_array = time_array[valid_mask]
        msd_fit_data = msd_fit_data[valid_mask]
        
        if len(time_array) < 3:
            print(f"    Error: Too few valid points after filtering ({len(time_array)})")
            return None, None
        
        # Dimensionality factor
        dim_factor = len(msd_type) if len(msd_type) > 1 else 1
        print(f"    Dimensionality factor: {dim_factor}")
        
        # Linear fit: MSD = 2*d*D*t
        def linear_model(t, D):
            return 2 * dim_factor * D * t
        
        # Perform fit with bounds to ensure positive diffusion coefficient
        try:
            popt, pcov = curve_fit(linear_model, time_array, msd_fit_data, 
                                  bounds=(0, np.inf))
            D = popt[0]
            D_error = np.sqrt(pcov[0, 0])
            
            # Calculate R-squared for fit quality
            y_pred = linear_model(time_array, D)
            ss_res = np.sum((msd_fit_data - y_pred) ** 2)
            ss_tot = np.sum((msd_fit_data - np.mean(msd_fit_data)) ** 2)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
            
            print(f"    Fit results: D = {D:.6e} Å²/ps, R² = {r_squared:.6f}")
            
            return D, D_error
            
        except Exception as fit_error:
            print(f"    Curve fit failed: {fit_error}")
            # Fallback to simple linear regression
            try:
                slope, intercept = np.polyfit(time_array, msd_fit_data, 1)
                D = slope / (2 * dim_factor)
                D_error = 0.1 * D  # Rough estimate
                print(f"    Fallback linear fit: D = {D:.6e} Å²/ps")
                return D, D_error
            except:
                return None, None
        
    except Exception as e:
        print(f"    Fit error: {e}")
        return None, None


def plot_individual_msd(temperature, timeseries, time_step, D, D_error, output_dir):
    """Plot individual MSD curve"""
    if timeseries is None or len(timeseries) == 0:
        return
    
    time_array = np.arange(len(timeseries)) * time_step
    
    plt.figure(figsize=(10, 6))
    plt.plot(time_array, timeseries, 'o-', markersize=3, alpha=0.7, label='MSD data')
    
    # Plot fit line if diffusion coefficient available
    if D is not None and D > 0:
        # For 3D MSD: MSD = 6*D*t, for 2D: 4*D*t, for 1D: 2*D*t
        dim_factor = 3  # Assuming 3D for now
        fit_line = 2 * dim_factor * D * time_array
        plt.plot(time_array, fit_line, '--', color='red', linewidth=2,
                label=f'Fit: D = {D*1e-4:.2e} cm²/s')
    
    plt.xlabel('Time (ps)')
    plt.ylabel('MSD (Å²)')
    plt.title(f'Mean Square Displacement at {temperature}K')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plot_file = os.path.join(output_dir, "msd_plots", f"msd_{temperature}K.png")
    plt.savefig(plot_file, dpi=300)
    plt.close()
    
    print(f"  Individual MSD plot saved: {plot_file}")


def plot_msd_results(results, output_dir, time_step):
    """Plot MSD curves for all temperatures"""
    plt.figure(figsize=(12, 8))
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(results)))
    
    for i, (temp, D, D_error, timeseries) in enumerate(results):
        if timeseries is not None:
            time_array = np.arange(len(timeseries)) * time_step
            plt.plot(time_array, timeseries, 'o-', color=colors[i], 
                    markersize=2, alpha=0.7, label=f'{temp}K')
    
    plt.xlabel('Time (ps)')
    plt.ylabel('MSD (Å²)')
    plt.title('Mean Square Displacement vs Temperature')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plot_file = os.path.join(output_dir, "msd_plots", "msd_all_temperatures.png")
    plt.savefig(plot_file, dpi=300)
    plt.close()
    
    print(f"MSD plot saved: {plot_file}")


def fit_arrhenius(temperatures, diffusion_coeffs, errors=None):
    """Fit Arrhenius equation"""
    kB_eV = Boltzmann / electron_volt
    
    x = 1.0 / (kB_eV * np.array(temperatures))
    y = np.log(np.array(diffusion_coeffs))
    
    weights = None
    if errors is not None:
        weights = np.array(diffusion_coeffs) / np.array(errors)
    
    # Linear fit: ln(D) = ln(D0) - Ea/kT
    params, cov = np.polyfit(x, y, 1, w=weights, cov=True)
    
    slope, intercept = params
    Ea = -slope  # eV
    D0 = np.exp(intercept)
    
    try:
        Ea_error = np.sqrt(cov[0, 0])
        D0_error = D0 * np.sqrt(cov[1, 1])
    except:
        Ea_error = 0.0
        D0_error = 0.0
    
    return D0, Ea, D0_error, Ea_error


def plot_arrhenius(temperatures, diffusion_coeffs, errors, D0, Ea, D0_error, Ea_error, output_file):
    """Create Arrhenius plot"""
    x_data = 1000 / np.array(temperatures)
    y_data = np.log10(diffusion_coeffs)
    
    plt.figure(figsize=(10, 8))
    
    # Plot data
    if errors is not None:
        y_errors = np.array(errors) / (np.array(diffusion_coeffs) * np.log(10))
        plt.errorbar(x_data, y_data, yerr=y_errors, fmt='o', markersize=8, 
                    capsize=5, label='Data')
    else:
        plt.plot(x_data, y_data, 'o', markersize=8, label='Data')
    
    # Plot fit
    x_fit = np.linspace(min(x_data) * 0.9, max(x_data) * 1.1, 100)
    kB_eV = Boltzmann / electron_volt
    y_fit = np.log10(D0 * np.exp(-Ea / (kB_eV * 1000 / x_fit)))
    plt.plot(x_fit, y_fit, '-', color='red', linewidth=2,
             label=f'Fit: Ea = {Ea:.2f} ± {Ea_error:.2f} eV')
    
    # Add text box
    textstr = f'D₀ = {D0*1e-4:.2e} ± {D0_error*1e-4:.2e} cm²/s\n'
    textstr += f'Ea = {Ea:.3f} ± {Ea_error:.3f} eV\n'
    textstr += f'Ea = {Ea*96.485:.1f} ± {Ea_error*96.485:.1f} kJ/mol'
    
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


def main():
    """Main analysis function"""
    args = parse_args()
    create_directories(args.output_dir)
    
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
    
    print(f"Found {len(traj_files)} trajectory files")
    
    # Create temporary directory for conversions
    temp_dir = os.path.join(args.output_dir, "temp")
    
    # Analyze each trajectory
    results = []
    for traj_file in traj_files:
        result = analyze_single_trajectory(
            str(traj_file),
            args.proton_selection,
            args.start_fraction,
            args.time_step,
            args.msd_type,
            args.use_fft,
            temp_dir
        )
        
        if len(result) >= 4 and result[1] is not None:
            results.append(result)
            # Plot individual MSD
            plot_individual_msd(result[0], result[3], args.time_step, 
                              result[1], result[2], args.output_dir)
    
    if not results:
        print("No successful analyses")
        return
    
    # Sort by temperature
    results.sort(key=lambda x: x[0])
    
    # Save results
    data_file = os.path.join(args.output_dir, "data", "diffusion_coefficients.csv")
    with open(data_file, 'w') as f:
        f.write("Temperature(K),D(Å²/ps),Error(Å²/ps),D(cm²/s),Error(cm²/s)\n")
        for temp, D, D_error, _ in results:
            D_cm2s = D * 1e-4
            D_error_cm2s = D_error * 1e-4
            f.write(f"{temp},{D},{D_error},{D_cm2s},{D_error_cm2s}\n")
    
    print(f"\nResults saved to: {data_file}")
    
    # Plot MSD curves
    plot_msd_results(results, args.output_dir, args.time_step)
    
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
                      D0, Ea, D0_error, Ea_error, arrhenius_file)
        
        print(f"Arrhenius plot saved: {arrhenius_file}")
        
        # Save Arrhenius parameters
        params_file = os.path.join(args.output_dir, "data", "arrhenius_parameters.txt")
        with open(params_file, 'w') as f:
            f.write("Arrhenius Equation Parameters for Proton Diffusion\n")
            f.write("=================================================\n\n")
            f.write(f"Pre-exponential factor (D₀): {D0:.6e} ± {D0_error:.6e} cm²/s\n")
            f.write(f"Activation energy (Ea): {Ea:.6f} ± {Ea_error:.6f} eV\n")
            f.write(f"                      : {Ea*96.485:.2f} ± {Ea_error*96.485:.2f} kJ/mol\n\n")
            f.write("Temperature points used for fitting:\n")
            for i, temp in enumerate(temperatures):
                f.write(f"  {temp} K: D = {diffusion_coeffs[i]:.6e} ± {errors[i]:.6e} cm²/s\n")
    
    # Cleanup temp files
    try:
        import shutil
        shutil.rmtree(temp_dir)
    except:
        pass
    
    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()