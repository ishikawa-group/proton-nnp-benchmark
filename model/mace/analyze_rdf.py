#!/usr/bin/env python3
"""
MACE RDF Analysis
Calculates radial distribution functions from MD trajectories
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from ase import Atoms
from ase.io import read
from ase.geometry.analysis import Analysis

def parse_args():
    parser = argparse.ArgumentParser(description='Calculate RDF from MACE MD trajectory')
    parser.add_argument('trajectory', help='Path to trajectory file')
    parser.add_argument('--output-dir', default='rdf_analysis', help='Output directory')
    parser.add_argument('--rmax', type=float, default=10.0, help='Maximum radius for RDF (Å)')
    parser.add_argument('--nbins', type=int, default=200, help='Number of bins')
    parser.add_argument('--pairs', nargs='+', default=['O-O', 'O-H', 'H-H'], 
                        help='Atom pairs for RDF calculation')
    parser.add_argument('--start-frame', type=int, default=0, help='Starting frame')
    parser.add_argument('--end-frame', type=int, default=None, help='Ending frame')
    parser.add_argument('--skip', type=int, default=1, help='Skip frames')
    parser.add_argument('--temperature', type=int, help='Temperature in K')
    return parser.parse_args()

def calculate_rdf(trajectory, pairs, rmax=10.0, nbins=200, start=0, end=None, skip=1):
    """Calculate radial distribution functions"""
    
    # Load trajectory
    if end is None:
        frames = read(trajectory, index=f'{start}::{skip}')
    else:
        frames = read(trajectory, index=f'{start}:{end}:{skip}')
    
    if not isinstance(frames, list):
        frames = [frames]
    
    print(f"Analyzing {len(frames)} frames")
    
    # Initialize RDF storage
    rdfs = {}
    
    for pair in pairs:
        atom1, atom2 = pair.split('-')
        rdfs[pair] = {'r': None, 'g': None, 'coordination': None}
    
    # Calculate RDF for each pair
    for pair in pairs:
        atom1, atom2 = pair.split('-')
        print(f"Calculating RDF for {pair}...")
        
        # Initialize bins
        r_bins = np.linspace(0, rmax, nbins)
        dr = r_bins[1] - r_bins[0]
        r_centers = (r_bins[:-1] + r_bins[1:]) / 2
        
        # Accumulate histogram
        hist = np.zeros(nbins - 1)
        n_frames = 0
        
        for frame in frames:
            # Get atom indices
            indices1 = [i for i, symbol in enumerate(frame.get_chemical_symbols()) 
                       if symbol == atom1]
            indices2 = [i for i, symbol in enumerate(frame.get_chemical_symbols()) 
                       if symbol == atom2]
            
            if not indices1 or not indices2:
                continue
            
            # Calculate distances
            ana = Analysis(frame)
            
            for i in indices1:
                if atom1 == atom2:
                    # Same species - avoid self-counting
                    dists = ana.get_distances(i, indices2, mic=True)[0]
                    dists = dists[dists > 0.01]  # Remove self
                else:
                    dists = ana.get_distances(i, indices2, mic=True)[0]
                
                # Add to histogram
                hist_frame, _ = np.histogram(dists, bins=r_bins)
                hist += hist_frame
            
            n_frames += 1
        
        # Normalize
        if atom1 == atom2:
            n_atoms1 = len(indices1)
            n_atoms2 = len(indices2) - 1  # Exclude self
        else:
            n_atoms1 = len(indices1)
            n_atoms2 = len(indices2)
        
        # Volume of shell
        shell_volumes = 4/3 * np.pi * (r_bins[1:]**3 - r_bins[:-1]**3)
        
        # Average density
        volume = frame.get_volume()
        density = n_atoms2 / volume
        
        # Normalize to get g(r)
        g_r = hist / (n_frames * n_atoms1 * density * shell_volumes)
        
        # Calculate coordination number
        coordination = np.cumsum(g_r * 4 * np.pi * r_centers**2 * dr * density)
        
        rdfs[pair] = {
            'r': r_centers,
            'g': g_r,
            'coordination': coordination
        }
    
    return rdfs

def plot_rdfs(rdfs, output_dir, temperature=None):
    """Plot radial distribution functions"""
    
    n_pairs = len(rdfs)
    fig, axes = plt.subplots(2, n_pairs, figsize=(5*n_pairs, 8))
    
    if n_pairs == 1:
        axes = axes.reshape(-1, 1)
    
    for i, (pair, rdf_data) in enumerate(rdfs.items()):
        # Plot g(r)
        ax = axes[0, i]
        ax.plot(rdf_data['r'], rdf_data['g'], 'b-', linewidth=2)
        ax.set_xlabel('r (Å)')
        ax.set_ylabel('g(r)')
        ax.set_title(f'{pair} RDF')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, rdf_data['r'].max())
        ax.set_ylim(0, None)
        
        # Add vertical lines at key distances
        if pair == 'O-H':
            ax.axvline(1.0, color='r', linestyle='--', alpha=0.5, label='O-H bond')
        elif pair == 'O-O':
            ax.axvline(2.8, color='r', linestyle='--', alpha=0.5, label='1st shell')
        
        if ax.get_lines()[0].get_ydata().max() > 0:
            ax.legend()
        
        # Plot coordination number
        ax = axes[1, i]
        ax.plot(rdf_data['r'], rdf_data['coordination'], 'g-', linewidth=2)
        ax.set_xlabel('r (Å)')
        ax.set_ylabel('N(r)')
        ax.set_title(f'{pair} Coordination Number')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, rdf_data['r'].max())
    
    temp_str = f' at {temperature}K' if temperature else ''
    plt.suptitle(f'MACE RDF Analysis{temp_str}', fontsize=16)
    plt.tight_layout()
    
    # Save plot
    plot_file = os.path.join(output_dir, f'rdf_analysis{f"_{temperature}K" if temperature else ""}.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()

def save_rdf_data(rdfs, output_dir, temperature=None):
    """Save RDF data to files"""
    
    for pair, rdf_data in rdfs.items():
        # Save data
        filename = f'rdf_{pair}{f"_{temperature}K" if temperature else ""}.dat'
        filepath = os.path.join(output_dir, filename)
        
        with open(filepath, 'w') as f:
            f.write(f"# RDF for {pair}\n")
            if temperature:
                f.write(f"# Temperature: {temperature} K\n")
            f.write("# r(Å)    g(r)    N(r)\n")
            
            for r, g, n in zip(rdf_data['r'], rdf_data['g'], rdf_data['coordination']):
                f.write(f"{r:8.4f} {g:8.4f} {n:8.4f}\n")
    
    # Save summary
    summary_file = os.path.join(output_dir, f'rdf_summary{f"_{temperature}K" if temperature else ""}.txt')
    with open(summary_file, 'w') as f:
        f.write("MACE RDF Analysis Summary\n")
        f.write("=" * 50 + "\n\n")
        
        if temperature:
            f.write(f"Temperature: {temperature} K\n\n")
        
        for pair, rdf_data in rdfs.items():
            f.write(f"{pair} RDF:\n")
            
            # Find first peak
            g = rdf_data['g']
            r = rdf_data['r']
            peaks = []
            for i in range(1, len(g)-1):
                if g[i] > g[i-1] and g[i] > g[i+1]:
                    peaks.append((r[i], g[i]))
            
            if peaks:
                f.write(f"  First peak: r = {peaks[0][0]:.3f} Å, g(r) = {peaks[0][1]:.3f}\n")
                
                # Find first minimum after first peak
                peak_idx = np.where(r == peaks[0][0])[0][0]
                g_after_peak = g[peak_idx:]
                r_after_peak = r[peak_idx:]
                
                mins = []
                for i in range(1, len(g_after_peak)-1):
                    if g_after_peak[i] < g_after_peak[i-1] and g_after_peak[i] < g_after_peak[i+1]:
                        mins.append((r_after_peak[i], g_after_peak[i]))
                
                if mins:
                    f.write(f"  First minimum: r = {mins[0][0]:.3f} Å\n")
                    # Coordination at first minimum
                    min_idx = np.where(rdf_data['r'] == mins[0][0])[0][0]
                    coord = rdf_data['coordination'][min_idx]
                    f.write(f"  Coordination at first shell: {coord:.2f}\n")
            
            f.write("\n")

def main():
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"MACE RDF Analysis")
    print(f"Trajectory: {args.trajectory}")
    print(f"Pairs: {args.pairs}")
    print(f"Output directory: {args.output_dir}")
    
    # Calculate RDFs
    rdfs = calculate_rdf(
        args.trajectory,
        args.pairs,
        rmax=args.rmax,
        nbins=args.nbins,
        start=args.start_frame,
        end=args.end_frame,
        skip=args.skip
    )
    
    # Plot RDFs
    plot_rdfs(rdfs, args.output_dir, args.temperature)
    
    # Save data
    save_rdf_data(rdfs, args.output_dir, args.temperature)
    
    print(f"\nResults saved to {args.output_dir}/")

if __name__ == '__main__':
    main()
