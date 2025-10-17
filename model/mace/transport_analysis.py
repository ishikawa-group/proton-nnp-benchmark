#!/usr/bin/env python3
"""
MACE Transport Analysis
Comprehensive analysis of proton transport properties
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import curve_fit
from scipy.stats import linregress

from ase import Atoms
from ase.io import read
from ase.geometry.analysis import Analysis

# Import diffusion analysis functions
from analyze_proton_diffusion import calculate_msd

def parse_args():
    parser = argparse.ArgumentParser(description='Comprehensive transport analysis for MACE MD')
    parser.add_argument('trajectory', help='Path to trajectory file')
    parser.add_argument('--temperature', type=int, required=True, help='Temperature in K')
    parser.add_argument('--timestep', type=float, default=0.5, help='MD timestep in fs')
    parser.add_argument('--save-interval', type=int, default=10, help='Trajectory save interval')
    parser.add_argument('--output-dir', default='transport_analysis', help='Output directory')
    parser.add_argument('--start-frame', type=int, default=0, help='Starting frame')
    parser.add_argument('--end-frame', type=int, default=None, help='Ending frame')
    parser.add_argument('--analyze-mechanism', action='store_true', help='Analyze transport mechanism')
    parser.add_argument('--analyze-correlation', action='store_true', help='Analyze proton correlations')
    return parser.parse_args()

def calculate_transport_properties(trajectory, temperature, timestep_fs=0.5, save_interval=10,
                                  start_frame=0, end_frame=None):
    """Calculate comprehensive transport properties"""
    
    # Load trajectory
    frames = read(trajectory, index=f'{start_frame}:{end_frame}')
    if not isinstance(frames, list):
        frames = [frames]
    
    print(f"Analyzing {len(frames)} frames")
    
    # Get atom types
    symbols = np.array(frames[0].get_chemical_symbols())
    h_indices = np.where(symbols == 'H')[0]
    o_indices = np.where(symbols == 'O')[0]
    
    # Time array in ps
    dt_ps = timestep_fs * save_interval * 0.001
    times = np.arange(len(frames)) * dt_ps
    
    # Calculate MSD for protons
    print("Calculating proton MSD...")
    msd_h, msd_h_individual = calculate_msd_per_species(frames, h_indices, dt_ps)
    
    # Calculate diffusion coefficient
    D_h, D_h_err = fit_diffusion_coefficient(times, msd_h)
    
    # Calculate conductivity
    sigma = calculate_conductivity(D_h, len(h_indices), frames[0].get_volume(), temperature)
    
    # Calculate Haven ratio if possible
    D_tracer = None
    if len(h_indices) > 1:
        D_tracer = np.mean([fit_diffusion_coefficient(times, msd)[0] 
                           for msd in msd_h_individual.values()])
        haven_ratio = D_h / D_tracer if D_tracer > 0 else None
    else:
        haven_ratio = None
    
    results = {
        'temperature': temperature,
        'n_frames': len(frames),
        'n_protons': len(h_indices),
        'times': times,
        'msd_h': msd_h,
        'msd_h_individual': msd_h_individual,
        'D_h': D_h,
        'D_h_err': D_h_err,
        'D_tracer': D_tracer,
        'haven_ratio': haven_ratio,
        'conductivity': sigma,
        'volume': frames[0].get_volume()
    }
    
    return results

def calculate_msd_per_species(frames, indices, dt_ps):
    """Calculate MSD for a specific species"""
    
    n_frames = len(frames)
    msd = np.zeros(n_frames)
    msd_individual = {}
    
    # Get initial positions
    pos0 = frames[0].positions[indices]
    
    # Calculate MSD for each atom
    for idx, atom_idx in enumerate(indices):
        msd_atom = np.zeros(n_frames)
        pos0_atom = pos0[idx]
        
        for i, frame in enumerate(frames):
            # Handle PBC by unwrapping trajectories
            displacement = frame.positions[atom_idx] - pos0_atom
            msd_atom[i] = np.sum(displacement**2)
        
        msd_individual[atom_idx] = msd_atom
        msd += msd_atom
    
    # Average over atoms
    msd /= len(indices)
    
    return msd, msd_individual

def fit_diffusion_coefficient(times, msd, fit_start=0.2):
    """Fit diffusion coefficient from MSD"""
    
    # Use linear region (skip initial ballistic regime)
    fit_mask = times > times.max() * fit_start
    
    if np.sum(fit_mask) < 10:
        fit_mask = times > 0
    
    # Linear fit: MSD = 6*D*t
    slope, intercept, r_value, p_value, std_err = linregress(times[fit_mask], msd[fit_mask])
    
    D = slope / 6.0  # Diffusion coefficient in Å²/ps
    D_err = std_err / 6.0
    
    # Convert to cm²/s
    D_cm2s = D * 1e-8  # Å²/ps to cm²/s
    D_err_cm2s = D_err * 1e-8
    
    return D_cm2s, D_err_cm2s

def calculate_conductivity(D, n_protons, volume, temperature):
    """Calculate ionic conductivity from diffusion coefficient"""
    
    # Constants
    e = 1.602176634e-19  # Elementary charge (C)
    k_B = 1.380649e-23   # Boltzmann constant (J/K)
    N_A = 6.02214076e23  # Avogadro's number
    
    # Number density of charge carriers (1/cm³)
    n = n_protons / (volume * 1e-24)  # Convert Å³ to cm³
    
    # Nernst-Einstein equation: σ = n*q²*D/(k_B*T)
    sigma = n * e**2 * D / (k_B * temperature)
    
    return sigma

def analyze_transport_mechanism(frames, h_indices, o_indices):
    """Analyze transport mechanism (Grotthuss vs vehicle)"""
    
    print("Analyzing transport mechanism...")
    
    # Track O-H bonds over time
    bond_changes = 0
    bond_cutoff = 1.3  # Å
    
    # Initial bonds
    ana = Analysis(frames[0])
    bonds_prev = {}
    
    for h_idx in h_indices:
        distances = ana.get_distances(h_idx, o_indices, mic=True)[0]
        closest_o = o_indices[np.argmin(distances)]
        if np.min(distances) < bond_cutoff:
            bonds_prev[h_idx] = closest_o
    
    # Track bond changes
    for frame in frames[1:]:
        ana = Analysis(frame)
        bonds_curr = {}
        
        for h_idx in h_indices:
            distances = ana.get_distances(h_idx, o_indices, mic=True)[0]
            closest_o = o_indices[np.argmin(distances)]
            if np.min(distances) < bond_cutoff:
                bonds_curr[h_idx] = closest_o
                
                # Check if bond changed
                if h_idx in bonds_prev and bonds_curr[h_idx] != bonds_prev[h_idx]:
                    bond_changes += 1
        
        bonds_prev = bonds_curr
    
    # Calculate rates
    total_time = len(frames) * 0.5 * 0.001  # ps
    hop_rate = bond_changes / (total_time * len(h_indices))
    
    mechanism_info = {
        'bond_changes': bond_changes,
        'hop_rate': hop_rate,
        'mechanism': 'Grotthuss' if hop_rate > 0.1 else 'Vehicle'
    }
    
    return mechanism_info

def analyze_proton_correlation(frames, h_indices):
    """Analyze correlation between proton motions"""
    
    print("Analyzing proton correlations...")
    
    if len(h_indices) < 2:
        return None
    
    # Calculate velocity correlation functions
    n_frames = len(frames) - 1
    velocities = np.zeros((n_frames, len(h_indices), 3))
    
    # Calculate velocities
    dt = 0.5 * 0.001  # ps
    for i in range(n_frames):
        for j, h_idx in enumerate(h_indices):
            velocities[i, j] = (frames[i+1].positions[h_idx] - 
                               frames[i].positions[h_idx]) / dt
    
    # Calculate correlation matrix
    n_protons = len(h_indices)
    correlation_matrix = np.zeros((n_protons, n_protons))
    
    for i in range(n_protons):
        for j in range(n_protons):
            # Velocity autocorrelation
            v_i = velocities[:, i].flatten()
            v_j = velocities[:, j].flatten()
            correlation_matrix[i, j] = np.corrcoef(v_i, v_j)[0, 1]
    
    return correlation_matrix

def plot_transport_analysis(results, mechanism_info, output_dir):
    """Create transport analysis plots"""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. MSD plot
    ax = axes[0, 0]
    ax.plot(results['times'], results['msd_h'], 'b-', linewidth=2, label='Total MSD')
    
    # Fit line
    D = results['D_h']
    fit_line = 6 * D * 1e8 * results['times']  # Convert back to Å²
    ax.plot(results['times'], fit_line, 'r--', label=f'D = {D:.2e} cm²/s')
    
    ax.set_xlabel('Time (ps)')
    ax.set_ylabel('MSD (Å²)')
    ax.set_title('Proton Mean Square Displacement')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Individual proton MSDs
    ax = axes[0, 1]
    for atom_idx, msd in results['msd_h_individual'].items():
        ax.plot(results['times'], msd, alpha=0.5, label=f'H{atom_idx}')
    
    ax.set_xlabel('Time (ps)')
    ax.set_ylabel('MSD (Å²)')
    ax.set_title('Individual Proton MSDs')
    ax.grid(True, alpha=0.3)
    if len(results['msd_h_individual']) <= 10:
        ax.legend()
    
    # 3. Transport properties summary
    ax = axes[1, 0]
    ax.axis('off')
    
    summary_text = f"Transport Properties at {results['temperature']}K\n"
    summary_text += f"{'='*40}\n"
    summary_text += f"Number of protons: {results['n_protons']}\n"
    summary_text += f"Cell volume: {results['volume']:.1f} Ų\n\n"
    summary_text += f"Diffusion coefficient:\n"
    summary_text += f"  D = ({results['D_h']:.2e} ± {results['D_h_err']:.2e}) cm²/s\n"
    
    if results['D_tracer'] is not None:
        summary_text += f"\nTracer diffusion:\n"
        summary_text += f"  D_tracer = {results['D_tracer']:.2e} cm²/s\n"
        if results['haven_ratio'] is not None:
            summary_text += f"  Haven ratio = {results['haven_ratio']:.3f}\n"
    
    summary_text += f"\nIonic conductivity:\n"
    summary_text += f"  σ = {results['conductivity']:.2e} S/cm"
    
    ax.text(0.1, 0.9, summary_text, transform=ax.transAxes, 
            fontsize=12, verticalalignment='top', fontfamily='monospace')
    
    # 4. Mechanism analysis
    ax = axes[1, 1]
    ax.axis('off')
    
    if mechanism_info:
        mech_text = f"Transport Mechanism Analysis\n"
        mech_text += f"{'='*30}\n"
        mech_text += f"Bond changes: {mechanism_info['bond_changes']}\n"
        mech_text += f"Hop rate: {mechanism_info['hop_rate']:.3f} ps⁻¹\n"
        mech_text += f"Mechanism: {mechanism_info['mechanism']}"
        
        ax.text(0.1, 0.9, mech_text, transform=ax.transAxes,
                fontsize=12, verticalalignment='top', fontfamily='monospace')
    
    plt.suptitle(f'MACE Transport Analysis - {results["temperature"]}K', fontsize=16)
    plt.tight_layout()
    
    # Save plot
    plot_file = os.path.join(output_dir, f'transport_analysis_{results["temperature"]}K.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()

def save_transport_results(results, mechanism_info, correlation_matrix, output_dir):
    """Save transport analysis results"""
    
    # Save summary
    summary_file = os.path.join(output_dir, f'transport_summary_{results["temperature"]}K.txt')
    with open(summary_file, 'w') as f:
        f.write("MACE Transport Analysis Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Temperature: {results['temperature']} K\n")
        f.write(f"Number of frames: {results['n_frames']}\n")
        f.write(f"Simulation time: {results['times'][-1]:.2f} ps\n")
        f.write(f"Number of protons: {results['n_protons']}\n")
        f.write(f"Cell volume: {results['volume']:.2f} ų\n\n")
        
        f.write("Transport Properties:\n")
        f.write(f"  Diffusion coefficient: {results['D_h']:.3e} ± {results['D_h_err']:.3e} cm²/s\n")
        
        if results['D_tracer'] is not None:
            f.write(f"  Tracer diffusion: {results['D_tracer']:.3e} cm²/s\n")
            if results['haven_ratio'] is not None:
                f.write(f"  Haven ratio: {results['haven_ratio']:.3f}\n")
        
        f.write(f"  Ionic conductivity: {results['conductivity']:.3e} S/cm\n\n")
        
        if mechanism_info:
            f.write("Transport Mechanism:\n")
            f.write(f"  Total bond changes: {mechanism_info['bond_changes']}\n")
            f.write(f"  Hop rate: {mechanism_info['hop_rate']:.3f} ps⁻¹ per proton\n")
            f.write(f"  Dominant mechanism: {mechanism_info['mechanism']}\n")
    
    # Save MSD data
    msd_file = os.path.join(output_dir, f'msd_data_{results["temperature"]}K.dat')
    with open(msd_file, 'w') as f:
        f.write("# Time(ps)    MSD(Ų)\n")
        for t, msd in zip(results['times'], results['msd_h']):
            f.write(f"{t:12.6f} {msd:12.6f}\n")
    
    # Save correlation matrix if available
    if correlation_matrix is not None:
        corr_file = os.path.join(output_dir, f'proton_correlation_{results["temperature"]}K.txt')
        np.savetxt(corr_file, correlation_matrix, fmt='%.4f', 
                  header='Proton velocity correlation matrix')

def main():
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"MACE Transport Analysis")
    print(f"Temperature: {args.temperature} K")
    print(f"Trajectory: {args.trajectory}")
    
    # Calculate transport properties
    results = calculate_transport_properties(
        args.trajectory,
        args.temperature,
        args.timestep,
        args.save_interval,
        args.start_frame,
        args.end_frame
    )
    
    # Load frames for mechanism analysis
    frames = read(args.trajectory, index=f'{args.start_frame}:{args.end_frame}')
    if not isinstance(frames, list):
        frames = [frames]
    
    # Get atom indices
    symbols = np.array(frames[0].get_chemical_symbols())
    h_indices = np.where(symbols == 'H')[0]
    o_indices = np.where(symbols == 'O')[0]
    
    # Analyze mechanism if requested
    mechanism_info = None
    if args.analyze_mechanism:
        mechanism_info = analyze_transport_mechanism(frames, h_indices, o_indices)
    
    # Analyze correlations if requested
    correlation_matrix = None
    if args.analyze_correlation:
        correlation_matrix = analyze_proton_correlation(frames, h_indices)
    
    # Create plots
    plot_transport_analysis(results, mechanism_info, args.output_dir)
    
    # Save results
    save_transport_results(results, mechanism_info, correlation_matrix, args.output_dir)
    
    print(f"\nTransport properties:")
    print(f"  D = {results['D_h']:.3e} cm²/s")
    print(f"  σ = {results['conductivity']:.3e} S/cm")
    print(f"\nResults saved to {args.output_dir}/")

if __name__ == '__main__':
    main()
