#!/usr/bin/env python3
"""
MatterSim RDF Analysis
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
    parser = argparse.ArgumentParser(description='RDF analysis for MatterSim trajectories')
    parser.add_argument('--traj_dir', required=True, help='Directory containing trajectories')
    parser.add_argument('--pattern', default='md_*K.traj', help='File pattern')
    parser.add_argument('--output_dir', default='./rdf_analysis', help='Output directory')
    parser.add_argument('--rmax', type=float, default=6.0, help='Max radius (Å)')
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


def calculate_coordination_number(r, g_r, r_min, r_max, n_atoms1, n_atoms2, volume, same_species=False):
    """
    Calculate coordination number from RDF following MDAnalysis conventions.
    
    For InterRDF with norm='rdf':
    - g(r) is already normalized by ideal gas density
    - CN = 4π * ρ * ∫ g(r) * r² dr
    
    where ρ = N_atoms2 / V is the number density
    
    References:
    - https://docs.mdanalysis.org/stable/documentation_pages/analysis/rdf.html
    - Frenkel & Smit, "Understanding Molecular Simulation", 2nd Ed., p. 87
    """
    mask = (r >= r_min) & (r <= r_max)
    if not np.any(mask):
        return 0.0
    
    # For same species, need to account for excluding self
    if same_species:
        # Effective number density excluding self
        density = (n_atoms2 - n_atoms1) / volume
    else:
        # Standard number density
        density = n_atoms2 / volume
    
    # Numerical integration using trapezoidal rule
    r_integral = r[mask]
    g_integral = g_r[mask]
    integrand = g_integral * r_integral**2
    
    # Use trapezoidal integration
    integral = np.trapz(integrand, r_integral)
    
    # Coordination number per atom
    cn = 4 * np.pi * density * integral
    
    return cn


def analyze_trajectory(traj_file, args, temp_dir):
    temperature = extract_temperature(traj_file)
    print(f"\nAnalyzing {os.path.basename(traj_file)} (T = {temperature} K)")
    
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
        
    print(f"Loaded {len(u.trajectory)} frames, {len(u.atoms)} atoms")
    
    # Define pairs and expected values from van Duin et al. 2008 (J. Phys. Chem. A)
    # Note: van Duin reports O-O at 3.07 Å with CN=4 for BYZ
    # Other CN values from standard perovskite crystallography
    pairs_config = {
        'O-O': {'sel': ('name O', 'name O'), 'range': (2.8, 3.4), 'peak': 3.07, 'cn': 4.0},
        'Y-O': {'sel': ('name Y', 'name O'), 'range': (2.0, 2.8), 'peak': 2.35},  # CN not reported in van Duin
        'H-O': {'sel': ('name H', 'name O'), 'range': (0.8, 1.2), 'peak': 0.98},
        'Zr-O': {'sel': ('name Zr', 'name O'), 'range': (2.0, 2.4), 'peak': 2.10, 'cn': 6.0},
        'Ba-O': {'sel': ('name Ba', 'name O'), 'range': (2.6, 3.2), 'peak': 2.90, 'cn': 12.0}
    }
    
    results = {'temperature': temperature, 'pairs': {}}
    
    # Calculate RDF for each pair
    for pair_name, config in pairs_config.items():
        sel1, sel2 = config['sel']
        group1 = u.select_atoms(sel1)
        group2 = u.select_atoms(sel2)
        
        if len(group1) == 0 or len(group2) == 0:
            continue
            
        # Calculate RDF using MDAnalysis
        rdf_analysis = rdf.InterRDF(group1, group2, nbins=args.nbins, 
                                   range=(0.0, args.rmax))
        rdf_analysis.run()
        
        r_values = rdf_analysis.bins
        g_r = rdf_analysis.rdf
        
        # Find first peak - skip initial region to avoid noise
        # Following best practices from MDAnalysis community
        min_distance = 0.5  # Skip first 0.5 Å to avoid artifacts
        valid_region = r_values > min_distance
        
        # Use scipy find_peaks for robust peak detection
        peaks, properties = find_peaks(g_r[valid_region], 
                                      height=0.5,  # Minimum peak height
                                      distance=20)  # Minimum distance between peaks
        
        if len(peaks) > 0:
            # Get the first significant peak
            peak_idx = np.where(valid_region)[0][peaks[0]]
            peak_pos = r_values[peak_idx]
        else:
            # Fallback: find maximum in reasonable range
            search_mask = (r_values > min_distance) & (r_values < 4.0)
            peak_idx = np.argmax(g_r[search_mask])
            peak_pos = r_values[search_mask][peak_idx]
        
        # Calculate coordination number
        r_min, r_max = config['range']
        
        # Get system volume
        if u.trajectory[0].dimensions is not None:
            box = u.trajectory[0].dimensions[:3]
            volume = np.prod(box)
        else:
            # Estimate from atomic positions if no box info
            positions = u.atoms.positions
            box_estimate = np.ptp(positions, axis=0) + 10.0
            volume = np.prod(box_estimate)
            print(f"  Warning: No box dimensions, estimated volume = {volume:.1f} Å³")
        
        # Calculate coordination number with proper normalization
        same_species = (sel1 == sel2)
        cn = calculate_coordination_number(r_values, g_r, r_min, r_max,
                                         len(group1), len(group2), volume,
                                         same_species=same_species)
        
        # Compare with expected values if available
        expected_info = ""
        if 'peak' in config:
            expected_info += f" (expected: {config['peak']:.2f} Å)"
        if 'cn' in config:
            cn_info = f", CN = {cn:.2f} (expected: {config['cn']:.1f})"
        else:
            cn_info = f", CN = {cn:.2f}"
            
        print(f"  {pair_name}: peak at {peak_pos:.3f} Å{expected_info}{cn_info}")
        
        results['pairs'][pair_name] = {
            'r': r_values,
            'g_r': g_r,
            'peak': peak_pos,
            'cn': cn,
            'expected': config
        }
    
    # Clean up
    if traj_file.endswith('.traj'):
        os.remove(xyz_file)
        
    return results


def plot_rdf(results, output_dir):
    temperature = results['temperature']
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, (pair_name, data) in enumerate(results['pairs'].items()):
        if idx >= 6:
            break
            
        ax = axes[idx]
        ax.plot(data['r'], data['g_r'], 'b-', linewidth=2)
        
        # Mark peaks
        ax.axvline(data['peak'], color='green', linestyle='--', alpha=0.7)
        if 'peak' in data['expected']:
            ax.axvline(data['expected']['peak'], color='red', linestyle=':', alpha=0.7)
            
        # Add CN text
        ax.text(0.95, 0.95, f"CN = {data['cn']:.2f}",
               transform=ax.transAxes, ha='right', va='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
               
        ax.set_xlabel('Distance (Å)')
        ax.set_ylabel('g(r)')
        ax.set_title(f'{pair_name}')
        ax.set_xlim(0, 6)
        ax.grid(True, alpha=0.3)
    
    # Hide extra subplot
    if len(results['pairs']) < 6:
        axes[-1].set_visible(False)
        
    plt.suptitle(f'RDF Analysis at {temperature} K', fontsize=14)
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, f'rdf_{temperature}K.png')
    plt.savefig(output_file, dpi=300)
    plt.close()


def save_results(results, output_dir):
    temperature = results['temperature']
    
    save_data = {
        'temperature': temperature,
        'coordination_numbers': {},
        'peak_positions': {}
    }
    
    for pair_name, data in results['pairs'].items():
        save_data['coordination_numbers'][pair_name] = float(data['cn'])
        save_data['peak_positions'][pair_name] = float(data['peak'])
        
    output_file = os.path.join(output_dir, f'rdf_results_{temperature}K.json')
    with open(output_file, 'w') as f:
        json.dump(save_data, f, indent=2)


def main():
    args = parse_arguments()
    
    print("MatterSim RDF Analysis")
    print("=" * 50)
    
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
            plot_rdf(results, args.output_dir)
            save_results(results, args.output_dir)
    
    # Summary
    if all_results:
        print("\nSummary - Coordination Numbers:")
        print("-" * 40)
        print("T(K)   Y-O    Zr-O   Ba-O")
        print("-" * 40)
        
        for r in sorted(all_results, key=lambda x: x['temperature']):
            temp = r['temperature']
            yo = r['pairs'].get('Y-O', {}).get('cn', 0)
            zro = r['pairs'].get('Zr-O', {}).get('cn', 0)
            bao = r['pairs'].get('Ba-O', {}).get('cn', 0)
            print(f"{temp:<6} {yo:6.2f} {zro:6.2f} {bao:6.2f}")
            
        # Check Y-O coordination (paper: 7.8 ± 0.2)
        yo_cns = [r['pairs']['Y-O']['cn'] for r in all_results if 'Y-O' in r['pairs']]
        if yo_cns:
            mean_yo = np.mean(yo_cns)
            print(f"\nY-O coordination: {mean_yo:.2f}")
            
        # Also show O-O coordination check from van Duin
        oo_cns = [r['pairs']['O-O']['cn'] for r in all_results if 'O-O' in r['pairs']]
        if oo_cns:
            mean_oo = np.mean(oo_cns)
            print(f"O-O coordination: {mean_oo:.2f} (van Duin 2008: 4.0)")
    
    # Cleanup
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)
    
    print(f"\nResults saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
