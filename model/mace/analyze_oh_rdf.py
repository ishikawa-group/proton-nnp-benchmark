#!/usr/bin/env python3
"""
MACE O-H RDF Analysis
Detailed analysis of O-H bonding and proton distribution
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import find_peaks
from scipy.optimize import curve_fit

from ase import Atoms
from ase.io import read
from ase.geometry.analysis import Analysis

def parse_args():
    parser = argparse.ArgumentParser(description='Analyze O-H RDF from MACE MD trajectory')
    parser.add_argument('trajectory', help='Path to trajectory file')
    parser.add_argument('--output-dir', default='oh_rdf_analysis', help='Output directory')
    parser.add_argument('--rmax', type=float, default=3.0, help='Maximum radius for O-H RDF (Å)')
    parser.add_argument('--nbins', type=int, default=300, help='Number of bins')
    parser.add_argument('--start-frame', type=int, default=0, help='Starting frame')
    parser.add_argument('--end-frame', type=int, default=None, help='Ending frame')
    parser.add_argument('--skip', type=int, default=1, help='Skip frames')
    parser.add_argument('--temperature', type=int, help='Temperature in K')
    parser.add_argument('--analyze-bonding', action='store_true', help='Analyze O-H bonding')
    return parser.parse_args()

def gaussian(x, A, mu, sigma):
    """Gaussian function for fitting"""
    return A * np.exp(-(x - mu)**2 / (2 * sigma**2))

def calculate_oh_rdf(trajectory, rmax=3.0, nbins=300, start=0, end=None, skip=1):
    """Calculate O-H radial distribution function with detailed analysis"""
    
    # Load trajectory
    if end is None:
        frames = read(trajectory, index=f'{start}::{skip}')
    else:
        frames = read(trajectory, index=f'{start}:{end}:{skip}')
    
    if not isinstance(frames, list):
        frames = [frames]
    
    print(f"Analyzing {len(frames)} frames")
    
    # Initialize bins
    r_bins = np.linspace(0, rmax, nbins)
    dr = r_bins[1] - r_bins[0]
    r_centers = (r_bins[:-1] + r_bins[1:]) / 2
    
    # Accumulate histogram
    hist = np.zeros(nbins - 1)
    n_frames = 0
    oh_distances_all = []
    
    for frame in frames:
        # Get atom indices
        o_indices = [i for i, symbol in enumerate(frame.get_chemical_symbols()) 
                    if symbol == 'O']
        h_indices = [i for i, symbol in enumerate(frame.get_chemical_symbols()) 
                    if symbol == 'H']
        
        if not o_indices or not h_indices:
            continue
        
        # Calculate distances
        ana = Analysis(frame)
        
        for o_idx in o_indices:
            dists = ana.get_distances(o_idx, h_indices, mic=True)[0]
            oh_distances_all.extend(dists)
            
            # Add to histogram
            hist_frame, _ = np.histogram(dists, bins=r_bins)
            hist += hist_frame
        
        n_frames += 1
    
    # Normalize
    n_oxygen = len(o_indices)
    n_hydrogen = len(h_indices)
    
    # Volume of shell
    shell_volumes = 4/3 * np.pi * (r_bins[1:]**3 - r_bins[:-1]**3)
    
    # Average density
    volume = frame.get_volume()
    density = n_hydrogen / volume
    
    # Normalize to get g(r)
    g_r = hist / (n_frames * n_oxygen * density * shell_volumes)
    
    # Calculate coordination number
    coordination = np.cumsum(g_r * 4 * np.pi * r_centers**2 * dr * density)
    
    return {
        'r': r_centers,
        'g': g_r,
        'coordination': coordination,
        'distances': np.array(oh_distances_all),
        'n_oxygen': n_oxygen,
        'n_hydrogen': n_hydrogen
    }

def analyze_oh_bonding(rdf_data):
    """Analyze O-H bonding characteristics"""
    
    r = rdf_data['r']
    g = rdf_data['g']
    
    # Find peaks in g(r)
    peaks, properties = find_peaks(g, height=0.5, prominence=0.3)
    
    bonding_info = {
        'peaks': [],
        'bond_cutoff': 1.3,  # Å
        'first_shell_cutoff': None,
        'coordination_at_bond': None
    }
    
    # Analyze peaks
    for i, peak_idx in enumerate(peaks[:3]):  # First 3 peaks
        peak_r = r[peak_idx]
        peak_g = g[peak_idx]
        
        # Try to fit Gaussian around peak
        fit_range = 0.3  # Å
        mask = (r > peak_r - fit_range) & (r < peak_r + fit_range)
        
        try:
            popt, _ = curve_fit(gaussian, r[mask], g[mask], 
                               p0=[peak_g, peak_r, 0.1])
            
            bonding_info['peaks'].append({
                'position': peak_r,
                'height': peak_g,
                'gaussian_center': popt[1],
                'gaussian_width': abs(popt[2]),
                'gaussian_amplitude': popt[0]
            })
        except:
            bonding_info['peaks'].append({
                'position': peak_r,
                'height': peak_g,
                'gaussian_center': peak_r,
                'gaussian_width': None,
                'gaussian_amplitude': None
            })
    
    # Find first minimum after first peak (bond cutoff)
    if peaks.size > 0:
        first_peak_idx = peaks[0]
        g_after = g[first_peak_idx:]
        
        # Find minima
        minima = []
        for i in range(1, len(g_after)-1):
            if g_after[i] < g_after[i-1] and g_after[i] < g_after[i+1]:
                minima.append(first_peak_idx + i)
        
        if minima:
            bonding_info['first_shell_cutoff'] = r[minima[0]]
            bonding_info['coordination_at_bond'] = rdf_data['coordination'][minima[0]]
    
    return bonding_info

def plot_oh_analysis(rdf_data, bonding_info, output_dir, temperature=None):
    """Create detailed O-H analysis plots"""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. O-H RDF
    ax = axes[0, 0]
    ax.plot(rdf_data['r'], rdf_data['g'], 'b-', linewidth=2)
    ax.set_xlabel('r (Å)')
    ax.set_ylabel('g(r)')
    ax.set_title('O-H Radial Distribution Function')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, rdf_data['r'].max())
    
    # Mark peaks
    for peak in bonding_info['peaks']:
        ax.axvline(peak['position'], color='r', linestyle='--', alpha=0.5)
        ax.text(peak['position'], peak['height']*1.05, f"{peak['position']:.2f}",
                ha='center', fontsize=8)
    
    # Mark bond cutoff
    if bonding_info['first_shell_cutoff']:
        ax.axvline(bonding_info['first_shell_cutoff'], color='g', linestyle=':', 
                  label=f"Cutoff: {bonding_info['first_shell_cutoff']:.2f} Å")
    ax.legend()
    
    # 2. O-H Coordination Number
    ax = axes[0, 1]
    ax.plot(rdf_data['r'], rdf_data['coordination'], 'g-', linewidth=2)
    ax.set_xlabel('r (Å)')
    ax.set_ylabel('N(r)')
    ax.set_title('O-H Coordination Number')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, rdf_data['r'].max())
    
    # Mark coordination at bond cutoff
    if bonding_info['first_shell_cutoff'] and bonding_info['coordination_at_bond']:
        ax.axvline(bonding_info['first_shell_cutoff'], color='r', linestyle='--', alpha=0.5)
        ax.axhline(bonding_info['coordination_at_bond'], color='r', linestyle='--', alpha=0.5)
        ax.text(0.05, 0.95, f"Coordination at {bonding_info['first_shell_cutoff']:.2f} Å: "
                f"{bonding_info['coordination_at_bond']:.2f}",
                transform=ax.transAxes, fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 3. O-H Distance Distribution
    ax = axes[1, 0]
    ax.hist(rdf_data['distances'], bins=100, alpha=0.7, density=True, color='blue')
    ax.set_xlabel('O-H Distance (Å)')
    ax.set_ylabel('Probability Density')
    ax.set_title('O-H Distance Distribution')
    ax.grid(True, alpha=0.3)
    
    # Mark bond region
    ax.axvspan(0, bonding_info['bond_cutoff'], alpha=0.2, color='red', 
               label='O-H bond region')
    ax.legend()
    
    # 4. Peak Analysis
    ax = axes[1, 1]
    if bonding_info['peaks']:
        peak_positions = [p['position'] for p in bonding_info['peaks']]
        peak_heights = [p['height'] for p in bonding_info['peaks']]
        
        ax.bar(range(len(peak_positions)), peak_heights, tick_label=[f"Peak {i+1}" 
               for i in range(len(peak_positions))])
        ax.set_ylabel('Peak Height')
        ax.set_title('RDF Peak Analysis')
        
        # Add position labels
        for i, (pos, height) in enumerate(zip(peak_positions, peak_heights)):
            ax.text(i, height + 0.1, f"{pos:.2f} Å", ha='center', fontsize=10)
    else:
        ax.text(0.5, 0.5, 'No peaks detected', transform=ax.transAxes,
                ha='center', va='center', fontsize=14)
    
    temp_str = f' at {temperature}K' if temperature else ''
    plt.suptitle(f'MACE O-H Analysis{temp_str}', fontsize=16)
    plt.tight_layout()
    
    # Save plot
    plot_file = os.path.join(output_dir, f'oh_analysis{f"_{temperature}K" if temperature else ""}.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()

def save_oh_analysis(rdf_data, bonding_info, output_dir, temperature=None):
    """Save O-H analysis results"""
    
    # Save RDF data
    filename = f'oh_rdf{f"_{temperature}K" if temperature else ""}.dat'
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w') as f:
        f.write("# O-H RDF Analysis\n")
        if temperature:
            f.write(f"# Temperature: {temperature} K\n")
        f.write("# r(Å)    g(r)    N(r)\n")
        
        for r, g, n in zip(rdf_data['r'], rdf_data['g'], rdf_data['coordination']):
            f.write(f"{r:8.4f} {g:8.4f} {n:8.4f}\n")
    
    # Save analysis summary
    summary_file = os.path.join(output_dir, f'oh_analysis_summary{f"_{temperature}K" if temperature else ""}.txt')
    with open(summary_file, 'w') as f:
        f.write("MACE O-H Analysis Summary\n")
        f.write("=" * 50 + "\n\n")
        
        if temperature:
            f.write(f"Temperature: {temperature} K\n\n")
        
        f.write("System Composition:\n")
        f.write(f"  Number of O atoms: {rdf_data['n_oxygen']}\n")
        f.write(f"  Number of H atoms: {rdf_data['n_hydrogen']}\n")
        f.write(f"  H/O ratio: {rdf_data['n_hydrogen']/rdf_data['n_oxygen']:.3f}\n\n")
        
        f.write("O-H Bonding Analysis:\n")
        f.write(f"  Bond cutoff used: {bonding_info['bond_cutoff']} Å\n")
        
        if bonding_info['first_shell_cutoff']:
            f.write(f"  First shell cutoff: {bonding_info['first_shell_cutoff']:.3f} Å\n")
            f.write(f"  Coordination at cutoff: {bonding_info['coordination_at_bond']:.3f}\n")
        
        f.write("\nRDF Peaks:\n")
        for i, peak in enumerate(bonding_info['peaks']):
            f.write(f"  Peak {i+1}:\n")
            f.write(f"    Position: {peak['position']:.3f} Å\n")
            f.write(f"    Height: {peak['height']:.3f}\n")
            if peak['gaussian_width'] is not None:
                f.write(f"    Gaussian width (σ): {peak['gaussian_width']:.3f} Å\n")
        
        # Distance statistics
        distances = rdf_data['distances']
        bonded = distances[distances <= bonding_info['bond_cutoff']]
        
        f.write("\nO-H Distance Statistics:\n")
        f.write(f"  Mean O-H distance: {np.mean(distances):.3f} Å\n")
        f.write(f"  Min O-H distance: {np.min(distances):.3f} Å\n")
        f.write(f"  Max O-H distance: {np.max(distances):.3f} Å\n")
        f.write(f"  Bonded O-H pairs: {len(bonded)} "
                f"({100*len(bonded)/len(distances):.1f}% of all O-H pairs)\n")
        if len(bonded) > 0:
            f.write(f"  Mean bonded O-H distance: {np.mean(bonded):.3f} Å\n")

def main():
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"MACE O-H RDF Analysis")
    print(f"Trajectory: {args.trajectory}")
    print(f"Output directory: {args.output_dir}")
    
    # Calculate O-H RDF
    rdf_data = calculate_oh_rdf(
        args.trajectory,
        rmax=args.rmax,
        nbins=args.nbins,
        start=args.start_frame,
        end=args.end_frame,
        skip=args.skip
    )
    
    # Analyze bonding
    bonding_info = analyze_oh_bonding(rdf_data)
    
    # Create plots
    plot_oh_analysis(rdf_data, bonding_info, args.output_dir, args.temperature)
    
    # Save data
    save_oh_analysis(rdf_data, bonding_info, args.output_dir, args.temperature)
    
    print(f"\nResults saved to {args.output_dir}/")
    print(f"  Coordination at bond cutoff: {bonding_info['coordination_at_bond']:.3f}")

if __name__ == '__main__':
    main()
