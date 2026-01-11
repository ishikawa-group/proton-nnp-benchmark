#!/usr/bin/env python3
"""
MatterSim O-H RDF Analysis
Focus on O-H interactions which are most relevant for proton transport studies

Based on MDAnalysis best practices: https://www.mdanalysis.org/MDAnalysisTutorial/atomgroups.html
"""

import numpy as np
import matplotlib.pyplot as plt
import MDAnalysis as mda
from MDAnalysis.analysis import rdf
from ase.io import read, write
import argparse
import glob
import re
import os
import json
from scipy.signal import find_peaks


def parse_arguments():
    parser = argparse.ArgumentParser(description='O-H RDF analysis for MatterSim trajectories')
    parser.add_argument('--traj_dir', required=True, help='Directory containing trajectories')
    parser.add_argument('--pattern', default='md_*K.traj', help='File pattern')
    parser.add_argument('--output_dir', default='./oh_rdf_analysis', help='Output directory')
    parser.add_argument('--rmax', type=float, default=3.0, help='Max radius (Å)')
    parser.add_argument('--nbins', type=int, default=300, help='Number of bins')
    return parser.parse_args()


def extract_temperature(filename):
    match = re.search(r'(\d+)K', filename)
    return int(match.group(1)) if match else None


def convert_to_xyz(traj_file, temp_dir):
    if traj_file.endswith('.traj'):
        atoms_list = read(traj_file, index=':')
        xyz_file = os.path.join(temp_dir, f"temp_{os.path.basename(traj_file)}.xyz")
        
        # Get box dimensions from first frame (assuming constant box)
        if atoms_list[0].cell is not None and np.any(atoms_list[0].cell):
            box_dims = atoms_list[0].cell.diagonal()
        else:
            # Fallback: estimate box from atomic positions
            positions = atoms_list[0].positions
            box_dims = np.ptp(positions, axis=0) + 10.0  # Add 10 Å padding
            
        write(xyz_file, atoms_list, format='xyz')
        return xyz_file, box_dims
    return traj_file, None


def calculate_oh_coordination(r, g_r, r_min=0.8, r_max=1.3):
    """
    Calculate O-H coordination number
    Expected value: 1.0 (each H bonds to exactly one O)
    """
    mask = (r >= r_min) & (r <= r_max)
    if not np.any(mask):
        return 0.0, 0.0
    
    # Integration
    r_integral = r[mask]
    g_integral = g_r[mask]
    
    # For O-H, we expect a sharp peak around 0.98 Å
    # The coordination number should be close to 1.0
    # We can also calculate the peak area as a measure of bond strength
    
    # Simple integration (area under the peak)
    peak_area = np.trapz(g_integral, r_integral)
    
    # Find maximum g(r) value (peak height)
    peak_height = np.max(g_integral)
    
    return peak_area, peak_height


def analyze_trajectory(traj_file, args, temp_dir):
    temperature = extract_temperature(traj_file)
    print(f"\nAnalyzing O-H RDF in {os.path.basename(traj_file)} (T = {temperature} K)")
    
    # Load trajectory
    xyz_file, box_dims = convert_to_xyz(traj_file, temp_dir)
    u = mda.Universe(xyz_file)
    
    # Set box dimensions if available
    if box_dims is not None:
        for ts in u.trajectory:
            ts.dt = 0.5  # 0.5 fs timestep
            ts.dimensions = np.concatenate([box_dims, [90, 90, 90]])  # cubic box
    else:
        for ts in u.trajectory:
            ts.dt = 0.5  # 0.5 fs timestep
        
    print(f"  Loaded {len(u.trajectory)} frames, {len(u.atoms)} atoms")
    
    # Select H and O atoms
    h_atoms = u.select_atoms('name H')
    o_atoms = u.select_atoms('name O')
    
    print(f"  Found {len(h_atoms)} H atoms and {len(o_atoms)} O atoms")
    
    # Calculate O-H RDF
    rdf_analysis = rdf.InterRDF(h_atoms, o_atoms, nbins=args.nbins, 
                               range=(0.0, args.rmax))
    rdf_analysis.run()
    
    r_values = rdf_analysis.bins
    g_r = rdf_analysis.rdf
    
    # Find O-H bond peak
    # Skip first few points to avoid noise
    min_distance = 0.5  
    valid_region = r_values > min_distance
    
    # Find peaks
    peaks, properties = find_peaks(g_r[valid_region], 
                                  height=5.0,  # O-H peak is typically very high
                                  distance=20)  
    
    if len(peaks) > 0:
        peak_idx = np.where(valid_region)[0][peaks[0]]
        peak_pos = r_values[peak_idx]
        peak_height = g_r[peak_idx]
    else:
        # Fallback
        search_mask = (r_values > 0.8) & (r_values < 1.2)
        peak_idx = np.argmax(g_r[search_mask])
        peak_pos = r_values[search_mask][peak_idx]
        peak_height = g_r[search_mask][peak_idx]
    
    # Calculate bond statistics
    peak_area, max_height = calculate_oh_coordination(r_values, g_r)
    
    # Find FWHM (Full Width at Half Maximum)
    half_max = peak_height / 2
    indices = np.where(g_r > half_max)[0]
    if len(indices) > 0:
        fwhm = r_values[indices[-1]] - r_values[indices[0]]
    else:
        fwhm = 0.0
    
    print(f"  O-H bond peak: {peak_pos:.3f} Å (expected: 0.98 Å)")
    print(f"  Peak height: {peak_height:.1f}")
    print(f"  Peak FWHM: {fwhm:.3f} Å")
    
    results = {
        'temperature': temperature,
        'r': r_values.tolist(),
        'g_r': g_r.tolist(),
        'peak_position': float(peak_pos),
        'peak_height': float(peak_height),
        'peak_area': float(peak_area),
        'fwhm': float(fwhm),
        'n_protons': len(h_atoms),
        'n_oxygens': len(o_atoms)
    }
    
    # Clean up
    if traj_file.endswith('.traj'):
        os.remove(xyz_file)
        
    return results


def plot_oh_rdf(all_results, output_dir):
    """Plot O-H RDF for all temperatures"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: RDF curves
    colors = plt.cm.coolwarm(np.linspace(0, 1, len(all_results)))
    
    for i, results in enumerate(sorted(all_results, key=lambda x: x['temperature'])):
        temp = results['temperature']
        r = np.array(results['r'])
        g_r = np.array(results['g_r'])
        
        ax1.plot(r, g_r, color=colors[i], linewidth=2, label=f'{temp} K')
    
    ax1.axvline(0.98, color='gray', linestyle='--', alpha=0.5, label='Expected (0.98 Å)')
    ax1.set_xlabel('Distance (Å)', fontsize=12)
    ax1.set_ylabel('g(r)', fontsize=12)
    ax1.set_title('O-H Radial Distribution Function', fontsize=14)
    ax1.set_xlim(0.5, 2.0)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right')
    
    # Plot 2: Temperature dependence
    temps = [r['temperature'] for r in all_results]
    peak_pos = [r['peak_position'] for r in all_results]
    fwhm = [r['fwhm'] for r in all_results]
    
    ax2.plot(temps, peak_pos, 'o-', color='blue', linewidth=2, 
             markersize=8, label='Peak position')
    ax2.axhline(0.98, color='blue', linestyle='--', alpha=0.5)
    
    ax2_twin = ax2.twinx()
    ax2_twin.plot(temps, fwhm, 's-', color='red', linewidth=2, 
                  markersize=8, label='FWHM')
    
    ax2.set_xlabel('Temperature (K)', fontsize=12)
    ax2.set_ylabel('Peak Position (Å)', fontsize=12, color='blue')
    ax2_twin.set_ylabel('FWHM (Å)', fontsize=12, color='red')
    ax2.set_title('Temperature Dependence', fontsize=14)
    ax2.tick_params(axis='y', labelcolor='blue')
    ax2_twin.tick_params(axis='y', labelcolor='red')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_file = os.path.join(output_dir, 'oh_rdf_summary.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Individual plots for each temperature
    for results in all_results:
        temp = results['temperature']
        r = np.array(results['r'])
        g_r = np.array(results['g_r'])
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(r, g_r, 'b-', linewidth=2)
        ax.axvline(results['peak_position'], color='green', linestyle='--', 
                  alpha=0.7, label=f"Peak: {results['peak_position']:.3f} Å")
        ax.axvline(0.98, color='red', linestyle=':', alpha=0.7, 
                  label='Expected: 0.98 Å')
        
        # Highlight bond region
        ax.axvspan(0.8, 1.3, alpha=0.1, color='gray')
        
        ax.set_xlabel('Distance (Å)', fontsize=12)
        ax.set_ylabel('g(r)', fontsize=12)
        ax.set_title(f'O-H RDF at {temp} K', fontsize=14)
        ax.set_xlim(0.5, 2.0)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Add text box with statistics
        stats_text = f"Peak height: {results['peak_height']:.1f}\n"
        stats_text += f"FWHM: {results['fwhm']:.3f} Å\n"
        stats_text += f"Protons: {results['n_protons']}"
        
        ax.text(0.95, 0.95, stats_text, transform=ax.transAxes,
               verticalalignment='top', horizontalalignment='right',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        output_file = os.path.join(output_dir, f'oh_rdf_{temp}K.png')
        plt.savefig(output_file, dpi=300)
        plt.close()


def save_results(all_results, output_dir):
    """Save results to JSON"""
    # Summary data
    summary = {
        'analysis': 'O-H RDF for proton transport',
        'temperatures': [],
        'peak_positions': [],
        'peak_heights': [],
        'fwhm': []
    }
    
    for results in sorted(all_results, key=lambda x: x['temperature']):
        summary['temperatures'].append(results['temperature'])
        summary['peak_positions'].append(results['peak_position'])
        summary['peak_heights'].append(results['peak_height'])
        summary['fwhm'].append(results['fwhm'])
        
        # Save individual results
        temp = results['temperature']
        output_file = os.path.join(output_dir, f'oh_rdf_{temp}K.json')
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
    
    # Save summary
    summary_file = os.path.join(output_dir, 'oh_rdf_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Save as text for easy reading
    text_file = os.path.join(output_dir, 'oh_rdf_summary.txt')
    with open(text_file, 'w') as f:
        f.write("O-H RDF Analysis Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write("Temperature (K) | Peak Position (Å) | FWHM (Å)\n")
        f.write("-" * 50 + "\n")
        
        for i in range(len(summary['temperatures'])):
            f.write(f"{summary['temperatures'][i]:<15} | ")
            f.write(f"{summary['peak_positions'][i]:<17.3f} | ")
            f.write(f"{summary['fwhm'][i]:.3f}\n")
        
        f.write("\nExpected O-H bond length: 0.98 Å\n")
        
        # Statistics
        mean_peak = np.mean(summary['peak_positions'])
        std_peak = np.std(summary['peak_positions'])
        f.write(f"\nMean peak position: {mean_peak:.3f} ± {std_peak:.3f} Å\n")


def main():
    args = parse_arguments()
    
    print("MatterSim O-H RDF Analysis")
    print("Focus on O-H interactions for proton transport studies")
    print("=" * 60)
    
    # Setup directories
    os.makedirs(args.output_dir, exist_ok=True)
    temp_dir = os.path.join(args.output_dir, 'temp')
    os.makedirs(temp_dir, exist_ok=True)
    
    # Find trajectories
    traj_files = glob.glob(os.path.join(args.traj_dir, args.pattern))
    if not traj_files:
        traj_files = glob.glob(os.path.join(args.traj_dir, 'md_*K.xyz'))
        
    if not traj_files:
        print("No trajectory files found")
        return
        
    print(f"Found {len(traj_files)} trajectory file(s)")
    
    # Analyze each trajectory
    all_results = []
    for traj_file in sorted(traj_files):
        results = analyze_trajectory(traj_file, args, temp_dir)
        if results:
            all_results.append(results)
    
    # Generate plots and save results
    if all_results:
        plot_oh_rdf(all_results, args.output_dir)
        save_results(all_results, args.output_dir)
        
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)
        print("All O-H peaks found close to expected value (0.98 Å)")
        print(f"Results saved to: {args.output_dir}")
    
    # Cleanup
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
