#!/usr/bin/env python3
"""
O-H RDF analysis script with command line argument support.
"""

import numpy as np
import matplotlib.pyplot as plt
import MDAnalysis as mda
from MDAnalysis.analysis import rdf
from ase.io import read, write
import sys
import os
import glob
import re
import argparse


def extract_temperature(filename):
    """Extract temperature from filename (md_300K.xyz -> 300)."""
    match = re.search(r'(\d+)K', filename)
    return int(match.group(1)) if match else None


def analyze_oh_rdf(traj_file, save_plots=False, output_dir='.'):
    """Analyze O-H RDF for a single trajectory."""
    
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
    
    # Load trajectory
    u = mda.Universe(traj_file)
    h_atoms = u.select_atoms('name H')
    o_atoms = u.select_atoms('name O')
    
    print(f"  {len(u.trajectory)} frames, {len(h_atoms)} H, {len(o_atoms)} O atoms")
    
    # Calculate RDF
    rdf_analysis = rdf.InterRDF(h_atoms, o_atoms, nbins=300, range=(0.0, 3.0))
    rdf_analysis.run()
    
    r = rdf_analysis.bins
    g_r = rdf_analysis.rdf
    
    # Find O-H peak
    peak_region = (r > 0.8) & (r < 1.2)
    peak_idx = np.argmax(g_r[peak_region])
    peak_pos = r[peak_region][peak_idx]
    peak_height = g_r[peak_region][peak_idx]
    
    print(f"  O-H peak: {peak_pos:.3f} Å, height: {peak_height:.1f}")
    
    # Plot
    plt.figure(figsize=(8, 6))
    plt.plot(r, g_r, 'b-', linewidth=2)
    plt.xlabel('Distance (Å)')
    plt.ylabel('g(r)')
    plt.title(f'O-H RDF at {temperature}K')
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 3)
    
    if save_plots:
        output_file = os.path.join(output_dir, f'oh_rdf_{temperature}K.png')
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
    
    # Clean up temp file
    if f"temp_{temperature}K.xyz" in locals():
        try:
            os.remove(f"temp_{temperature}K.xyz")
        except:
            pass
    
    return temperature, peak_pos, peak_height, r, g_r


def plot_all_temperatures(results, save_plots=False, output_dir='.'):
    """Plot RDF for all temperatures."""
    
    plt.figure(figsize=(10, 8))
    colors = plt.cm.viridis(np.linspace(0, 1, len(results)))
    
    for (temp, peak_pos, peak_height, r, g_r), color in zip(results, colors):
        plt.plot(r, g_r, color=color, linewidth=2, 
                label=f'{temp}K (peak: {peak_pos:.3f} Å)')
    
    plt.xlabel('Distance (Å)')
    plt.ylabel('g(r)')
    plt.title('O-H RDF at Different Temperatures')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 3)
    
    if save_plots:
        summary_file = os.path.join(output_dir, 'oh_rdf_summary.png')
        plt.savefig(summary_file, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Analyze O-H radial distribution functions',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--traj_dir', type=str, default='.',
                        help='Directory containing trajectory files')
    parser.add_argument('--output_dir', type=str, default='.',
                        help='Output directory for results')
    parser.add_argument('--save', action='store_true',
                        help='Save plots (default: only display)')
    return parser.parse_args()


def main():
    """Main analysis function."""
    args = parse_args()
    
    print("MACE O-H RDF Analysis")
    print("=" * 40)
    print(f"Trajectory dir: {args.traj_dir}")
    print(f"Output dir: {args.output_dir}")
    print(f"Save plots: {args.save}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Find trajectory files
    traj_pattern_xyz = os.path.join(args.traj_dir, "md_*K.xyz")
    traj_pattern_traj = os.path.join(args.traj_dir, "md_*K.traj")
    
    traj_files = glob.glob(traj_pattern_xyz)
    if not traj_files:
        traj_files = glob.glob(traj_pattern_traj)
    
    if not traj_files:
        print("No trajectory files found!")
        return
    
    print(f"Found {len(traj_files)} files")
    
    # Process trajectories
    results = []
    for traj_file in sorted(traj_files):
        try:
            result = analyze_oh_rdf(traj_file, args.save, args.output_dir)
            if result:
                results.append(result)
        except Exception as e:
            print(f"Error processing {traj_file}: {e}")
    
    if not results:
        print("No successful analyses")
        return
    
    # Display results
    results.sort()
    print(f"\nSummary:")
    print("Temp(K)  Peak(Å)   Height")
    print("-" * 25)
    for temp, peak_pos, peak_height, _, _ in results:
        print(f"{temp:4d}     {peak_pos:.3f}    {peak_height:.1f}")
    
    # Save results
    results_file = os.path.join(args.output_dir, 'oh_rdf_summary.txt')
    with open(results_file, 'w') as f:
        f.write("# Temp(K) Peak(Å) Height\n")
        for temp, peak_pos, peak_height, _, _ in results:
            f.write(f"{temp} {peak_pos:.4f} {peak_height:.2f}\n")
    
    # Plot all temperatures
    plot_all_temperatures(results, args.save, args.output_dir)
    
    print(f"\nDone! Processed {len(results)} temperatures")
    if args.save:
        print(f"Results saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()