#!/usr/bin/env python3
import os
import glob
import re
import numpy as np
import matplotlib.pyplot as plt
from ase.io import read, write
import MDAnalysis as mda
from MDAnalysis.analysis import msd


def extract_temperature(filename):
    """Extract temperature from filename (md_300K.xyz -> 300)."""
    match = re.search(r'(\d+)K', filename)
    return int(match.group(1)) if match else None


def analyze_trajectory(traj_file, timestep_fs=0.5, output_dir=None):
    """Analyze single trajectory: load → MSD → diffusion coefficient."""
    temperature = extract_temperature(traj_file)
    if not temperature:
        print(f"Cannot extract temperature from {traj_file}")
        return None
    
    print(f"\nProcessing {temperature}K: {os.path.basename(traj_file)}")
    
    # Convert ASE trajectory to XYZ if needed
    if traj_file.endswith('.traj'):
        atoms_list = read(traj_file, index=':')
        xyz_file = f"temp_{temperature}K.xyz"
        write(xyz_file, atoms_list)
        traj_file = xyz_file
    
    # Load trajectory with MDAnalysis
    universe = mda.Universe(traj_file)
    timestep_ps = timestep_fs / 1000.0  # fs → ps
    
    # Set timestep for all frames
    for ts in universe.trajectory:
        ts.dt = timestep_ps
    
    # Select hydrogen atoms
    protons = universe.select_atoms('name H')
    if len(protons) == 0:
        print(f"  Error: No hydrogen atoms found!")
        return None
    
    print(f"  {len(universe.trajectory)} frames, {len(protons)} H atoms")
    
    # Calculate MSD using MDAnalysis (use FFT if available, otherwise fallback)
    msd_analysis = msd.EinsteinMSD(protons, msd_type='xyz', fft=False)
    msd_analysis.run(verbose=False)
    
    # Get time and MSD data
    time = np.arange(len(msd_analysis.results.timeseries)) * timestep_ps
    msd_total = msd_analysis.results.timeseries
    
    # Calculate diffusion coefficient from the last half of data
    n = len(time) // 2
    slope = np.polyfit(time[-n:], msd_total[-n:], 1)[0]  # Å²/ps
    D = slope / 6 * 1e-4  # cm²/s (3D diffusion)
    
    # Calculate R²
    msd_pred = slope * time[-n:]
    r_squared = 1 - np.sum((msd_total[-n:] - msd_pred)**2) / np.sum((msd_total[-n:] - np.mean(msd_total[-n:]))**2)
    
    print(f"  D = {D:.3e} cm²/s (R² = {r_squared:.3f})")
    
    # Simple MSD plot
    plt.figure(figsize=(6, 4))
    plt.plot(time, msd_total, 'b-', linewidth=1.5)
    plt.plot(time[-n:], msd_pred, 'r--', linewidth=2, label=f'Fit: D = {D:.2e}')
    plt.xlabel('Time (ps)')
    plt.ylabel('H atoms MSD (Å²)')
    plt.title(f'{temperature}K: D = {D:.2e} cm²/s (R² = {r_squared:.3f})')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Save to output directory if provided, otherwise current directory
    output_path = f'msd_{temperature}K.png'
    if output_dir and os.path.exists(os.path.dirname(output_dir)):
        output_path = os.path.join(output_dir, f'msd_{temperature}K.png')
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Cleanup temp file
    if os.path.exists(f"temp_{temperature}K.xyz"):
        os.remove(f"temp_{temperature}K.xyz")
    
    return temperature, D, r_squared


def plot_arrhenius(results, output_dir=None):
    """Create simple Arrhenius plot."""
    if len(results) < 2:
        print("Need at least 2 temperatures for Arrhenius plot")
        return
    
    temperatures, diffusion_coeffs, r_squareds = zip(*results)
    temperatures = np.array(temperatures)
    diffusion_coeffs = np.array(diffusion_coeffs)
    
    # Simple Arrhenius fit: ln(D) = ln(D0) - Ea/(kB*T)
    inv_T = 1000 / temperatures  # 1000/T for plot
    ln_D = np.log(diffusion_coeffs)
    
    # Linear fit to get activation energy
    slope, intercept = np.polyfit(inv_T, ln_D, 1)
    Ea = -slope * 8.617e-5  # Convert to eV (kB = 8.617e-5 eV/K)
    D0 = np.exp(intercept)
    
    print(f"\nArrhenius analysis:")
    print(f"  Activation Energy: {Ea:.3f} eV")
    print(f"  Pre-exponential: {D0:.2e} cm²/s")
    
    # Plot
    plt.figure(figsize=(8, 6))
    plt.scatter(inv_T, ln_D, s=60, color='red', zorder=3)
    
    # Fit line
    x_fit = np.linspace(inv_T.min()*0.95, inv_T.max()*1.05, 100)
    y_fit = slope * x_fit + intercept
    plt.plot(x_fit, y_fit, 'b-', linewidth=2, label=f'Ea = {Ea:.3f} eV')
    
    plt.xlabel('1000/T (K⁻¹)')
    plt.ylabel('ln(D) (cm²/s)')
    plt.title('Arrhenius Plot')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save plot
    output_path = 'arrhenius_plot.png'
    if output_dir and os.path.exists(os.path.dirname(output_dir)):
        output_path = os.path.join(output_dir, 'arrhenius_plot.png')
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save parameters
    param_path = 'arrhenius_parameters.txt'
    if output_dir and os.path.exists(os.path.dirname(output_dir)):
        param_path = os.path.join(output_dir, 'arrhenius_parameters.txt')
        
    with open(param_path, 'w') as f:
        f.write(f"Activation energy: {Ea:.4f} eV\n")
        f.write(f"Pre-exponential factor: {D0:.6e} cm²/s\n")
        f.write(f"Temperature range: {temperatures.min()}-{temperatures.max()} K\n")


def parse_args():
    """Parse command line arguments."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Simple MACE proton diffusion analysis',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--traj_dir', type=str, default='.',
                        help='Directory containing trajectory files')
    parser.add_argument('--pattern', type=str, default='md_*K.xyz',
                        help='Pattern to match trajectory files')
    parser.add_argument('--time_step', type=float, default=0.5,
                        help='Time step in fs')
    
    return parser.parse_args()


def main():
    """Main analysis function."""
    args = parse_args()
    
    print("MACE Proton Diffusion Analysis")
    print("=" * 40)
    
    # Create output directory for analysis results
    output_dir = os.path.join(args.traj_dir, 'diffusion_analysis', 'data') if args.traj_dir != '.' else 'diffusion_analysis/data'
    os.makedirs(output_dir, exist_ok=True)
    
    # Find trajectory files
    if args.traj_dir != ".":
        traj_pattern = os.path.join(args.traj_dir, args.pattern)
    else:
        traj_pattern = args.pattern
        
    traj_files = glob.glob(traj_pattern)
    
    if not traj_files:
        # Try .traj files if .xyz not found
        if args.pattern.endswith('.xyz'):
            alt_pattern = args.pattern.replace('.xyz', '.traj')
            traj_pattern = os.path.join(args.traj_dir, alt_pattern) if args.traj_dir != "." else alt_pattern
            traj_files = glob.glob(traj_pattern)
    
    if not traj_files:
        print(f"No trajectory files found! (tried {traj_pattern})")
        return
    
    print(f"Found {len(traj_files)} files: {args.pattern}")
    print(f"Timestep: {args.time_step} fs")
    
    # Process each trajectory
    results = []
    for traj_file in sorted(traj_files):
        try:
            result = analyze_trajectory(traj_file, args.time_step, output_dir)
            if result:
                results.append(result)
        except Exception as e:
            temp = extract_temperature(traj_file) or "unknown"
            print(f"  Error processing {temp}K: {e}")
    
    if not results:
        print("No successful analyses")
        return
    
    # Sort and display results
    results.sort()  # Sort by temperature
    print(f"\nSummary:")
    print("Temp(K)  D(cm²/s)     R²")
    print("-" * 30)
    for temp, D, r2 in results:
        print(f"{temp:4d}     {D:.3e}  {r2:.3f}")
    
    # Save results
    results_path = 'diffusion_results.txt'
    if output_dir and os.path.exists(os.path.dirname(output_dir)):
        results_path = os.path.join(output_dir, 'diffusion_results.txt')
        
    with open(results_path, 'w') as f:
        f.write("# Temp(K) D(cm²/s) R²\n")
        for temp, D, r2 in results:
            f.write(f"{temp} {D:.6e} {r2:.4f}\n")
    
    # Arrhenius plot
    plot_arrhenius(results, output_dir)
    
    print(f"\nDone! Generated {len(results)} MSD plots + arrhenius.png")


if __name__ == "__main__":
    main()
