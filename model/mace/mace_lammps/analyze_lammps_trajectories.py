#!/usr/bin/env python3
"""
Analysis tools for MACE-LAMMPS trajectories
Includes MSD analysis, diffusion coefficient calculation, and visualization
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from ase.io import read
import MDAnalysis as mda
import os
import glob


def read_lammps_trajectory(data_file, traj_file):
    """
    Read LAMMPS trajectory using MDAnalysis
    
    Args:
        data_file: LAMMPS data file
        traj_file: LAMMPS dump file (.lammpstrj)
    
    Returns:
        universe: MDAnalysis Universe object
    """
    # Element mapping for BaZrO3+H
    type_map = {1: 'Ba', 2: 'Zr', 3: 'O', 4: 'H'}
    
    # Load trajectory
    u = mda.Universe(data_file, traj_file, format='LAMMPSDUMP', 
                     dt=0.0005, lengthunit='Angstrom')
    
    # Set element names
    for atom in u.atoms:
        atom.name = type_map.get(atom.type, 'X')
    
    return u


def analyze_msd_from_file(msd_file, plot=True):
    """
    Analyze MSD data from LAMMPS output file
    
    Args:
        msd_file: Path to MSD file from LAMMPS
        plot: Whether to create plot
    
    Returns:
        D: Diffusion coefficient (cm²/s)
        Ea: Activation energy if temperature is extractable
    """
    # Read data
    data = np.loadtxt(msd_file, skiprows=2)
    time_ps = data[:, 0] * 0.0005  # Convert steps to ps
    msd = data[:, 1]  # Total MSD
    
    # Find linear regime (typically after 10 ps)
    linear_mask = time_ps > 10
    
    if np.sum(linear_mask) < 10:
        print(f"Warning: Insufficient data for linear fit in {msd_file}")
        return None
    
    # Linear fit
    coeffs = np.polyfit(time_ps[linear_mask], msd[linear_mask], 1)
    slope = coeffs[0]  # Å²/ps
    
    # Calculate diffusion coefficient
    # MSD = 6*D*t for 3D diffusion
    D_A2_ps = slope / 6.0
    D_cm2_s = D_A2_ps * 1e-8
    
    if plot:
        plt.figure(figsize=(8, 6))
        plt.plot(time_ps, msd, 'b-', label='MSD data')
        
        # Show fit line
        fit_time = time_ps[linear_mask]
        fit_msd = coeffs[0] * fit_time + coeffs[1]
        plt.plot(fit_time, fit_msd, 'r--', 
                label=f'Linear fit: D = {D_cm2_s:.2e} cm²/s')
        
        plt.xlabel('Time (ps)', fontsize=12)
        plt.ylabel('MSD (Å²)', fontsize=12)
        plt.title('Mean Squared Displacement', fontsize=14)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        plot_file = msd_file.replace('.dat', '_plot.png')
        plt.savefig(plot_file, dpi=300)
        plt.close()
        print(f"MSD plot saved to {plot_file}")
    
    return D_cm2_s


def analyze_proton_hopping(u, oh_cutoff=1.2):
    """
    Analyze proton hopping events in trajectory
    
    Args:
        u: MDAnalysis Universe
        oh_cutoff: O-H bond cutoff (Å)
    
    Returns:
        hop_events: List of hopping events
    """
    # Select atoms
    protons = u.select_atoms("name H")
    oxygens = u.select_atoms("name O")
    
    hop_events = []
    proton_hosts = {}
    
    # Track proton-oxygen associations
    for ts in u.trajectory:
        current_hosts = {}
        
        for h in protons:
            # Find closest oxygen
            distances = mda.lib.distances.distance_array(
                h.position.reshape(1, -1), 
                oxygens.positions,
                box=u.dimensions
            )[0]
            
            if np.min(distances) < oh_cutoff:
                host_idx = oxygens[np.argmin(distances)].index
                current_hosts[h.index] = host_idx
        
        # Detect hops
        if ts.frame > 0:
            for h_idx, current_host in current_hosts.items():
                if h_idx in proton_hosts:
                    prev_host = proton_hosts[h_idx]
                    if prev_host != current_host:
                        hop_events.append({
                            'frame': ts.frame,
                            'time': ts.time,
                            'proton': h_idx,
                            'from': prev_host,
                            'to': current_host
                        })
        
        proton_hosts = current_hosts.copy()
    
    return hop_events


def calculate_hop_statistics(hop_events, total_time, n_protons):
    """
    Calculate hopping statistics
    
    Args:
        hop_events: List of hop events
        total_time: Total simulation time (ps)
        n_protons: Number of protons
    
    Returns:
        stats: Dictionary of statistics
    """
    if not hop_events:
        return {
            'hop_rate': 0,
            'n_hops': 0,
            'active_protons': 0
        }
    
    # Count unique protons that hopped
    active_protons = len(set(h['proton'] for h in hop_events))
    
    # Calculate hop rate
    hop_rate = len(hop_events) / (total_time * n_protons)
    
    # Waiting times
    proton_times = {}
    for hop in sorted(hop_events, key=lambda x: x['time']):
        p_id = hop['proton']
        if p_id in proton_times:
            proton_times[p_id].append(hop['time'])
        else:
            proton_times[p_id] = [hop['time']]
    
    waiting_times = []
    for p_id, times in proton_times.items():
        for i in range(1, len(times)):
            waiting_times.append(times[i] - times[i-1])
    
    stats = {
        'hop_rate': hop_rate,
        'n_hops': len(hop_events),
        'active_protons': active_protons,
        'waiting_times': waiting_times,
        'mean_waiting': np.mean(waiting_times) if waiting_times else 0
    }
    
    return stats


def analyze_temperature_series(results_dir):
    """
    Analyze results from temperature scan
    
    Args:
        results_dir: Directory containing LAMMPS results
    
    Returns:
        summary: Dictionary with analysis results
    """
    summary = {
        'temperatures': [],
        'diffusion_coeffs': [],
        'hop_rates': [],
        'msd_data': {}
    }
    
    # Find all temperature directories
    temp_dirs = glob.glob(os.path.join(results_dir, "md_*K"))
    
    for temp_dir in sorted(temp_dirs):
        # Extract temperature
        temp = int(os.path.basename(temp_dir).split('_')[1].replace('K', ''))
        
        # Analyze MSD
        msd_file = os.path.join(temp_dir, f"msd_{temp}K.dat")
        if os.path.exists(msd_file):
            D = analyze_msd_from_file(msd_file, plot=True)
            if D is not None:
                summary['temperatures'].append(temp)
                summary['diffusion_coeffs'].append(D)
                
                # Store MSD data
                data = np.loadtxt(msd_file, skiprows=2)
                summary['msd_data'][temp] = {
                    'time': data[:, 0] * 0.0005,
                    'msd': data[:, 1]
                }
        
        # Analyze trajectory for hopping
        data_file = os.path.join(temp_dir, "structure.data")
        traj_file = os.path.join(temp_dir, f"md_{temp}K.lammpstrj")
        
        if os.path.exists(data_file) and os.path.exists(traj_file):
            try:
                u = read_lammps_trajectory(data_file, traj_file)
                hop_events = analyze_proton_hopping(u)
                
                n_protons = len(u.select_atoms("name H"))
                total_time = len(u.trajectory) * 0.0005
                
                stats = calculate_hop_statistics(hop_events, total_time, n_protons)
                summary['hop_rates'].append(stats['hop_rate'])
                
                print(f"{temp}K: {len(hop_events)} hops, rate = {stats['hop_rate']:.3f} ps⁻¹")
            except:
                print(f"Failed to analyze trajectory at {temp}K")
    
    return summary


def plot_arrhenius(summary, output_file="arrhenius_lammps.png"):
    """
    Create Arrhenius plot from temperature series
    
    Args:
        summary: Results from analyze_temperature_series()
        output_file: Output plot file
    
    Returns:
        Ea: Activation energy (eV)
    """
    temps = np.array(summary['temperatures'])
    D_values = np.array(summary['diffusion_coeffs'])
    
    if len(temps) < 3:
        print("Insufficient data for Arrhenius analysis")
        return None
    
    # Arrhenius plot
    inv_T = 1000 / temps
    ln_D = np.log(D_values)
    
    # Linear fit
    coeffs = np.polyfit(inv_T, ln_D, 1)
    fit_line = np.poly1d(coeffs)
    
    # Calculate activation energy
    Ea_eV = -coeffs[0] * 8.617e-5 * 1000
    
    # Create plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Arrhenius plot
    ax1.plot(inv_T, ln_D, 'o', markersize=10, label='LAMMPS data')
    ax1.plot(inv_T, fit_line(inv_T), 'r--', linewidth=2,
            label=f'Fit: Ea = {Ea_eV:.3f} eV')
    
    ax1.set_xlabel('1000/T (K⁻¹)', fontsize=14)
    ax1.set_ylabel('ln(D) [D in cm²/s]', fontsize=14)
    ax1.set_title('Arrhenius Plot', fontsize=16)
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # MSD comparison
    colors = plt.cm.hot(np.linspace(0.2, 0.8, len(temps)))
    
    for i, (temp, color) in enumerate(zip(temps, colors)):
        if temp in summary['msd_data']:
            data = summary['msd_data'][temp]
            ax2.plot(data['time'], data['msd'], color=color, 
                    label=f'{temp}K', linewidth=2)
    
    ax2.set_xlabel('Time (ps)', fontsize=14)
    ax2.set_ylabel('MSD (Å²)', fontsize=14)
    ax2.set_title('MSD at Different Temperatures', fontsize=16)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 50)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Arrhenius plot saved to {output_file}")
    
    # Save results
    results_file = output_file.replace('.png', '_results.txt')
    with open(results_file, 'w') as f:
        f.write("MACE-LAMMPS Diffusion Analysis Results\n")
        f.write("="*50 + "\n\n")
        f.write(f"Activation Energy: {Ea_eV:.3f} eV\n")
        f.write(f"Pre-exponential factor: {np.exp(coeffs[1]):.2e} cm²/s\n\n")
        f.write("Temperature (K)   D (cm²/s)\n")
        f.write("-"*30 + "\n")
        for T, D in zip(temps, D_values):
            f.write(f"{T:>15}   {D:.2e}\n")
    
    return Ea_eV


def main():
    """Main analysis function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze MACE-LAMMPS trajectories')
    parser.add_argument('results_dir', help='Directory with LAMMPS results')
    parser.add_argument('--msd-only', action='store_true', 
                       help='Only analyze MSD files')
    parser.add_argument('--no-plots', action='store_true',
                       help='Skip plotting')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.results_dir):
        print(f"Error: Results directory not found: {args.results_dir}")
        return
    
    print(f"Analyzing results in: {args.results_dir}")
    
    # Analyze temperature series
    summary = analyze_temperature_series(args.results_dir)
    
    # Create Arrhenius plot
    if len(summary['temperatures']) > 2 and not args.no_plots:
        Ea = plot_arrhenius(summary)
        print(f"\nActivation energy: {Ea:.3f} eV")
    
    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()
