#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
import MDAnalysis as mda
from MDAnalysis.analysis import rdf
from ase.io import read, write
import sys
import os
import glob
import re


def extract_temperature(filename):
    """Extract temperature from filename (md_300K.xyz -> 300)."""
    match = re.search(r'(\d+)K', filename)
    return int(match.group(1)) if match else None


def analyze_oh_rdf(traj_file, save_plots=False):
    """Analyze O-H RDF for a single trajectory."""
    temperature = extract_temperature(traj_file)
    print(f"\nAnalyzing {temperature}K: {os.path.basename(traj_file)}")
    
    # Convert .traj to .xyz if needed
    if traj_file.endswith('.traj'):
        atoms_list = read(traj_file, index=':')
        xyz_file = f"temp_{temperature}K.xyz"
        write(xyz_file, atoms_list)
        traj_file = xyz_file
    
    # Load with MDAnalysis
    u = mda.Universe(traj_file)
    
    # Set timestep
    for ts in u.trajectory:
        ts.dt = 0.5
    
    # Select atoms
    h_atoms = u.select_atoms('name H')
    o_atoms = u.select_atoms('name O')
    
    print(f"  {len(u.trajectory)} frames, {len(h_atoms)} H, {len(o_atoms)} O atoms")
    
    # Calculate RDF
    rdf_analysis = rdf.InterRDF(h_atoms, o_atoms, nbins=300, range=(0.0, 3.0))
    rdf_analysis.run()
    
    r = rdf_analysis.bins
    g_r = rdf_analysis.rdf
    
    # Find O-H peak (around 0.98 Å)
    peak_region = (r > 0.8) & (r < 1.2)
    peak_idx = np.argmax(g_r[peak_region])
    peak_pos = r[peak_region][peak_idx]
    peak_height = g_r[peak_region][peak_idx]
    
    print(f"  O-H peak: {peak_pos:.3f} Å, height: {peak_height:.1f}")
    
    # Simple plot
    if save_plots:
        plt.figure(figsize=(6, 4))
        plt.plot(r, g_r, 'b-', linewidth=2, label=f'{temperature}K')
        plt.axvline(peak_pos, color='red', linestyle='--', alpha=0.7, 
                   label=f'Peak: {peak_pos:.3f} Å')
        plt.axvline(0.98, color='gray', linestyle=':', alpha=0.5, 
                   label='Expected: 0.98 Å')
        plt.xlabel('Distance (Å)')
        plt.ylabel('g(r)')
        plt.title(f'O-H RDF at {temperature}K')
        plt.xlim(0.5, 2.0)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.savefig(f'oh_rdf_{temperature}K.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # Cleanup temp file
    if os.path.exists(f"temp_{temperature}K.xyz"):
        os.remove(f"temp_{temperature}K.xyz")
    
    return temperature, peak_pos, peak_height, r, g_r


def plot_all_temperatures(results, save=False):
    """Plot RDF for all temperatures."""
    plt.figure(figsize=(8, 6))
    
    colors = plt.cm.coolwarm(np.linspace(0, 1, len(results)))
    
    for i, (temp, peak_pos, peak_height, r, g_r) in enumerate(results):
        plt.plot(r, g_r, color=colors[i], linewidth=2, label=f'{temp}K')
    
    plt.axvline(0.98, color='gray', linestyle='--', alpha=0.5, label='Expected: 0.98 Å')
    plt.xlabel('Distance (Å)')
    plt.ylabel('g(r)')
    plt.title('O-H RDF - All Temperatures')
    plt.xlim(0.5, 2.0)
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    if save:
        plt.savefig('oh_rdf_all.png', dpi=300, bbox_inches='tight')
    else:
        plt.show()


def main():
    """Main analysis function."""
    print("Simple MACE O-H RDF Analysis")
    print("=" * 40)
    
    # Parse simple arguments
    save_plots = 'save' in sys.argv
    
    # Find trajectory files
    traj_files = glob.glob("md_*K.xyz")
    if not traj_files:
        traj_files = glob.glob("md_*K.traj")
    
    if not traj_files:
        print("No trajectory files found! (looking for md_*K.xyz or md_*K.traj)")
        return
    
    print(f"Found {len(traj_files)} files")
    
    # Process trajectories
    results = []
    for traj_file in sorted(traj_files):
        try:
            result = analyze_oh_rdf(traj_file, save_plots)
            if result:
                results.append(result)
        except Exception as e:
            print(f"Error processing {traj_file}: {e}")
    
    if not results:
        print("No successful analyses")
        return
    
    # Sort by temperature and display summary
    results.sort()
    print(f"\nSummary:")
    print("Temp(K)  Peak(Å)   Height")
    print("-" * 25)
    for temp, peak_pos, peak_height, _, _ in results:
        print(f"{temp:4d}     {peak_pos:.3f}    {peak_height:.1f}")
    
    # Save results to text file
    with open('oh_rdf_results.txt', 'w') as f:
        f.write("# Temp(K) Peak(Å) Height\n")
        for temp, peak_pos, peak_height, _, _ in results:
            f.write(f"{temp} {peak_pos:.4f} {peak_height:.2f}\n")
    
    # Plot all temperatures
    plot_all_temperatures(results, save_plots)
    
    print(f"\nDone! Processed {len(results)} temperatures")
    if save_plots:
        print("Individual plots and summary saved")


if __name__ == "__main__":
    main()
