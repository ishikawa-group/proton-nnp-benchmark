import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.constants import Boltzmann, electron_volt
from pathlib import Path
import re

from ase.io import read


def extract_temperature(filepath):
    """Extracts temperature from file path.

    Searches for temperature patterns in the file path including directory
    names and filenames. Supports multiple formats like 300K, T300, temp300.

    Args:
        filepath: Path to the trajectory file as string or Path object.

    Returns:
        Temperature in Kelvin as integer, or None if not found.

    Examples:
        >>> extract_temperature('/path/300K/vasprun.xml')
        300
        >>> extract_temperature('/path/T500_run/XDATCAR')
        500
        >>> extract_temperature('/path/temp400/output')
        400
    """
    patterns = [r'(\d+)K', r'T(\d+)', r'temp(\d+)']
    for pattern in patterns:
        match = re.search(pattern, str(filepath), re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def calculate_msd(trajectory, start_frac=0.2):
    """Calculates mean square displacement for hydrogen atoms.

    Computes MSD for all hydrogen atoms in the trajectory, properly handling
    periodic boundary conditions using the minimum image convention.

    Args:
        trajectory: List of ASE Atoms objects representing the MD trajectory.
        start_frac: Fraction of trajectory to skip at the beginning for
            equilibration (default: 0.2 for 20%).

    Returns:
        A tuple containing:
            - msd_values: NumPy array of MSD values in Ų.
            - n_hydrogen: Number of hydrogen atoms found.

    Raises:
        ValueError: If no hydrogen atoms are found in the structure.

    Note:
        Uses cumulative displacement tracking to properly handle atoms
        crossing periodic boundaries multiple times.
    """
    # Find hydrogen atom indices
    symbols = trajectory[0].get_chemical_symbols()
    h_indices = [i for i, s in enumerate(symbols) if s == 'H']

    if not h_indices:
        raise ValueError("No H atoms found")

    start_frame = int(len(trajectory) * start_frac)
    traj = trajectory[start_frame:]

    # Initialize reference positions
    ref_pos = traj[0].get_positions()[h_indices]
    msd_values = []

    # Track cumulative displacements to handle PBC correctly
    cumulative_disp = np.zeros((len(h_indices), 3))
    last_pos = ref_pos.copy()

    for atoms in traj:
        curr_pos = atoms.get_positions()[h_indices]

        if len(msd_values) == 0:
            msd_values.append(0.0)
        else:
            # Calculate displacement from previous frame
            disp = curr_pos - last_pos

            # Apply minimum image convention for PBC
            cell = atoms.get_cell()
            for j in range(3):
                if cell.lengths()[j] > 0:
                    disp[:, j] -= np.round(disp[:, j] / cell.lengths()[j]) * cell.lengths()[j]

            # Accumulate total displacement
            cumulative_disp += disp
            msd = np.mean(np.sum(cumulative_disp**2, axis=1))
            msd_values.append(msd)

        last_pos = curr_pos.copy()

    return np.array(msd_values), len(h_indices)


def fit_diffusion(msd_values, time_step, fit_range=(0.4, 0.8)):
    """Fits diffusion coefficient from MSD data.

    Performs linear fitting of MSD vs time using Einstein relation:
    MSD = 6*D*t for 3D diffusion.

    Args:
        msd_values: Array of MSD values in Ų.
        time_step: Time step between frames in femtoseconds.
        fit_range: Tuple of (start_fraction, end_fraction) defining the
            linear region for fitting (default: (0.4, 0.8)).

    Returns:
        A tuple containing:
            - D: Diffusion coefficient in Ų/ps.
            - D_error: Standard error of diffusion coefficient.
            - r2: R-squared value of the fit.
            - fit_times: Time array used for fitting in ps.
            - msd_fit: MSD values used for fitting.
            - fit_pred: Predicted MSD values from the fit.

        Returns (None, None, None, None, None, None) if fitting fails.

    Note:
        Uses the linear portion of MSD curve to avoid non-diffusive regimes
        at short times and finite-size effects at long times.
    """
    n = len(msd_values)
    start_idx = max(1, int(n * fit_range[0]))
    end_idx = int(n * fit_range[1])

    times = np.arange(start_idx, end_idx) * time_step * 1e-3  # fs -> ps
    msd_fit = msd_values[start_idx:end_idx]

    # Linear fitting using Einstein relation: MSD = 6*D*t
    def linear(t, D):
        return 6 * D * t

    try:
        popt, pcov = curve_fit(linear, times, msd_fit)
        D = popt[0]  # Ų/ps
        D_error = np.sqrt(pcov[0, 0])

        # Calculate R-squared
        y_pred = linear(times, D)
        ss_res = np.sum((msd_fit - y_pred)**2)
        ss_tot = np.sum((msd_fit - np.mean(msd_fit))**2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

        return D, D_error, r2, times, msd_fit, y_pred
    except Exception:
        return None, None, None, None, None, None


def fit_arrhenius(temperatures, diffusion_coeffs, errors):
    """Fits Arrhenius equation to temperature-dependent diffusion data.

    Performs linear regression on ln(D) vs 1/(kB*T) to extract activation
    energy and pre-exponential factor from: D = D0 * exp(-Ea/(kB*T)).

    Args:
        temperatures: Array of temperatures in Kelvin.
        diffusion_coeffs: Array of diffusion coefficients in cm²/s.
        errors: Array of errors in diffusion coefficients (not used in current
            implementation but kept for interface compatibility).

    Returns:
        A tuple containing:
            - D0: Pre-exponential factor in cm²/s.
            - Ea: Activation energy in eV.

    Note:
        Uses simple linear regression without error weighting. For weighted
        fitting, modify to include error propagation.
    """
    T = np.array(temperatures)
    D = np.array(diffusion_coeffs)

    kB_eV = Boltzmann / electron_volt
    x = 1.0 / (kB_eV * T)  # 1/(kB*T) in 1/eV
    y = np.log(D)

    # Linear fit: ln(D) = ln(D0) - Ea/(kB*T)
    coeffs = np.polyfit(x, y, 1)
    slope, intercept = coeffs

    Ea = -slope  # eV
    D0 = np.exp(intercept)  # cm²/s

    return D0, Ea


def plot_msd(temp, msd_values, time_step, D, r2, output_dir):
    """Plots MSD curve with diffusion fit.

    Creates a plot showing MSD vs time with the linear fit used for
    diffusion coefficient extraction.

    Args:
        temp: Temperature in Kelvin.
        msd_values: Array of MSD values in Ų.
        time_step: Time step in femtoseconds.
        D: Diffusion coefficient in Ų/ps.
        r2: R-squared value of the fit.
        output_dir: Directory to save the plot.

    Note:
        Saves plot as PNG with 300 DPI resolution.
    """
    times = np.arange(len(msd_values)) * time_step * 1e-3  # fs -> ps

    plt.figure(figsize=(10, 6))
    plt.plot(times, msd_values, 'o-', markersize=2, alpha=0.7, label='MSD')

    if D:
        fit_line = 6 * D * times
        plt.plot(times, fit_line, '--', linewidth=2,
                 label=f'D = {D*1e-4:.2e} cm²/s, R² = {r2:.3f}')

    plt.xlabel('Time (ps)')
    plt.ylabel('MSD (Ų)')
    plt.title(f'Proton MSD at {temp}K')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.savefig(f"{output_dir}/msd_{temp}K.png", dpi=300, bbox_inches='tight')
    plt.close()


def plot_arrhenius(temperatures, diffusion_coeffs, D0, Ea, output_dir):
    """Creates Arrhenius plot for diffusion analysis.

    Generates a two-panel figure showing diffusion coefficient vs temperature
    (left) and the Arrhenius plot with fitted parameters (right).

    Args:
        temperatures: Array of temperatures in Kelvin.
        diffusion_coeffs: Array of diffusion coefficients in cm²/s.
        D0: Pre-exponential factor in cm²/s.
        Ea: Activation energy in eV.
        output_dir: Directory to save the plot.

    Note:
        Left panel uses semi-log scale. Right panel shows log10(D) vs 1000/T
        with fitted Arrhenius parameters displayed in a text box.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Linear plot with log scale
    T_fit = np.linspace(min(temperatures), max(temperatures), 100)
    kB_eV = Boltzmann / electron_volt
    D_fit = D0 * np.exp(-Ea / (kB_eV * T_fit))

    ax1.semilogy(temperatures, diffusion_coeffs, 'o', markersize=8, label='Data')
    ax1.plot(T_fit, D_fit, '-', linewidth=2, label='Fit')
    ax1.set_xlabel('Temperature (K)')
    ax1.set_ylabel('D (cm²/s)')
    ax1.set_title('Diffusion vs Temperature')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Arrhenius plot
    x_data = 1000 / np.array(temperatures)
    y_data = np.log10(diffusion_coeffs)

    x_fit = 1000 / T_fit
    y_fit = np.log10(D_fit)

    ax2.plot(x_data, y_data, 'o', markersize=8, label='Data')
    ax2.plot(x_fit, y_fit, '-', linewidth=2, label='Fit')
    ax2.set_xlabel('1000/T (K⁻¹)')
    ax2.set_ylabel('log₁₀(D) [cm²/s]')
    ax2.set_title('Arrhenius Plot')

    # Add parameter text box
    textstr = f'D₀ = {D0:.2e} cm²/s\nEa = {Ea:.3f} eV\nEa = {Ea*96.485:.1f} kJ/mol'
    ax2.text(0.05, 0.95, textstr, transform=ax2.transAxes,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
             verticalalignment='top')

    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/arrhenius.png", dpi=300, bbox_inches='tight')
    plt.close()


def main():
    """Main function for AIMD proton diffusion analysis.

    Parses command line arguments, processes trajectory files, calculates
    diffusion coefficients, and performs Arrhenius analysis.

    The script searches for VASP trajectory files (vasprun.xml, XDATCAR)
    matching the specified pattern, extracts temperatures from file paths,
    and analyzes proton diffusion for each temperature.

    Command line usage:
        python aimd_proton_diffusion.py --traj_dir ./vasp_runs [options]
    """
    import argparse

    parser = argparse.ArgumentParser(
        description='AIMD proton diffusion analysis',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--traj_dir', type=str, required=True,
                        help='Directory containing trajectory files')
    parser.add_argument('--pattern', type=str, default='*K*',
                        help='File matching pattern for temperature identification')
    parser.add_argument('--time_step', type=float, default=1.0,
                        help='MD time step in femtoseconds')
    parser.add_argument('--start_frac', type=float, default=0.2,
                        help='Fraction of trajectory to skip for equilibration')
    parser.add_argument('--output_dir', type=str, default='./diffusion_analysis',
                        help='Output directory for results and plots')

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Find trajectory files with multiple search patterns
    traj_dir = Path(args.traj_dir)
    patterns = [
        f"*{args.pattern}*/vasprun.xml",
        f"*{args.pattern}*/XDATCAR",
        f"*{args.pattern}*"
    ]

    traj_files = []
    for pattern in patterns:
        traj_files.extend(traj_dir.glob(pattern))

    # Filter to ensure only files are included
    traj_files = [f for f in traj_files if f.is_file()]

    if not traj_files:
        print(f"No trajectory files found with pattern: {args.pattern}")
        return

    print(f"Found {len(traj_files)} trajectory files")

    # Analyze each trajectory
    results = []

    for traj_file in traj_files:
        temp = extract_temperature(traj_file)
        if temp is None:
            print(f"Cannot extract temperature from {traj_file}")
            continue

        print(f"Analyzing {temp}K: {traj_file.name}")

        try:
            # Read trajectory based on file type
            if traj_file.name == 'vasprun.xml':
                trajectory = read(str(traj_file), index=':', format='vasp-xml')
            elif traj_file.name == 'XDATCAR':
                trajectory = read(str(traj_file), index=':', format='vasp-xdatcar')
            else:
                trajectory = read(str(traj_file), index=':')

            print(f"  Loaded {len(trajectory)} frames")

            # Calculate MSD
            msd_values, n_h = calculate_msd(trajectory, args.start_frac)
            print(f"  Found {n_h} H atoms")

            # Fit diffusion coefficient
            fit_result = fit_diffusion(msd_values, args.time_step)
            if fit_result[0] is None:
                print(f"  Fitting failed")
                continue

            D, D_error, r2, fit_times, fit_msd, fit_pred = fit_result
            D_cm2s = D * 1e-4  # Convert Ų/ps to cm²/s
            D_error_cm2s = D_error * 1e-4

            print(f"  D = {D_cm2s:.2e} ± {D_error_cm2s:.2e} cm²/s (R² = {r2:.3f})")

            # Store results
            results.append((temp, D_cm2s, D_error_cm2s, r2))

            # Create MSD plot
            plot_msd(temp, msd_values, args.time_step, D, r2, args.output_dir)

        except Exception as e:
            print(f"  Error: {e}")
            continue

    if len(results) < 2:
        print("Need at least 2 temperature points for Arrhenius analysis")
        return

    # Sort by temperature and perform Arrhenius analysis
    results.sort()
    temperatures = [r[0] for r in results]
    diffusion_coeffs = [r[1] for r in results]
    errors = [r[2] for r in results]

    print(f"\nArrhenius analysis with {len(results)} points:")
    for temp, D, err, r2 in results:
        print(f"  {temp}K: {D:.2e} ± {err:.2e} cm²/s (R² = {r2:.3f})")

    # Fit Arrhenius equation
    D0, Ea = fit_arrhenius(temperatures, diffusion_coeffs, errors)

    print(f"\nArrhenius parameters:")
    print(f"  D₀ = {D0:.2e} cm²/s")
    print(f"  Ea = {Ea:.3f} eV ({Ea*96.485:.1f} kJ/mol)")

    # Create Arrhenius plot
    plot_arrhenius(temperatures, diffusion_coeffs, D0, Ea, args.output_dir)

    # Save results to files
    with open(f"{args.output_dir}/results.csv", 'w') as f:
        f.write("Temperature(K),D(cm2/s),Error(cm2/s),R_squared\n")
        for temp, D, err, r2 in results:
            f.write(f"{temp},{D},{err},{r2}\n")

    with open(f"{args.output_dir}/arrhenius.txt", 'w') as f:
        f.write(f"Arrhenius Parameters\n")
        f.write(f"D0 = {D0:.6e} cm²/s\n")
        f.write(f"Ea = {Ea:.6f} eV\n")
        f.write(f"Ea = {Ea*96.485:.2f} kJ/mol\n")

    print(f"\nResults saved to {args.output_dir}")


if __name__ == "__main__":
    main()

"""AIMD proton diffusion coefficient and Arrhenius analysis.

This module analyzes proton diffusion from AIMD trajectories by calculating
mean square displacement (MSD) and fitting diffusion coefficients. It performs
Arrhenius analysis to extract activation energies and pre-exponential factors.

Example:
    Basic usage:
        $ python aimd_proton_diffusion.py --traj_dir ./vasp_runs

    With custom parameters:
        $ python aimd_proton_diffusion.py \
            --traj_dir ./vasp_runs \
            --pattern "K" \
            --time_step 1.0 \
            --start_frac 0.2 \
            --output_dir ./results
"""
