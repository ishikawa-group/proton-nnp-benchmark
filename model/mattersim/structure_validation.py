#!/usr/bin/env python3
"""
Structure validation through radial distribution function (RDF) analysis
用于验证NNP模型的结构预测准确性
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from ase.io import read
from ase.geometry.analysis import Analysis


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Structure validation via RDF analysis')
    
    parser.add_argument('--traj_file', required=True, help='Trajectory file path')
    parser.add_argument('--ref_traj', help='Reference trajectory (e.g., DFT) for comparison')
    parser.add_argument('--rmax', type=float, default=6.0, help='Maximum radius for RDF (Å)')
    parser.add_argument('--nbins', type=int, default=200, help='Number of bins for RDF')
    parser.add_argument('--output_dir', default='./rdf_analysis', help='Output directory')
    parser.add_argument('--skip_frames', type=int, default=10, help='Skip frames for analysis')
    
    return parser.parse_args()


def calculate_rdf(trajectory, pairs, rmax=6.0, nbins=200):
    """
    Calculate radial distribution function
    
    Args:
        trajectory: List of ASE atoms objects
        pairs: List of tuples for atom pairs, e.g., [('O', 'O'), ('Y', 'O'), ('H', 'O')]
        rmax: Maximum radius
        nbins: Number of bins
        
    Returns:
        Dictionary with RDF data for each pair
    """
    rdf_data = {}
    
    for pair in pairs:
        atom1, atom2 = pair
        print(f"Calculating RDF for {atom1}-{atom2} pair...")
        
        # Initialize arrays
        r_values = np.linspace(0, rmax, nbins)
        g_r_sum = np.zeros(nbins)
        n_frames = 0
        
        # Calculate RDF for each frame
        for i, atoms in enumerate(trajectory):
            if i % 10 == 0:
                print(f"  Processing frame {i}/{len(trajectory)}")
            
            # Get indices for atom types
            indices1 = [j for j, symbol in enumerate(atoms.get_chemical_symbols()) if symbol == atom1]
            indices2 = [j for j, symbol in enumerate(atoms.get_chemical_symbols()) if symbol == atom2]
            
            if not indices1 or not indices2:
                continue
            
            # Calculate distances
            analysis = Analysis(atoms)
            
            # For each atom of type 1
            for idx1 in indices1:
                distances = []
                for idx2 in indices2:
                    if idx1 != idx2 or atom1 != atom2:
                        dist = atoms.get_distance(idx1, idx2, mic=True)
                        if dist < rmax:
                            distances.append(dist)
                
                # Histogram the distances
                hist, _ = np.histogram(distances, bins=nbins, range=(0, rmax))
                g_r_sum += hist
            
            n_frames += 1
        
        # Normalize RDF
        if n_frames > 0:
            # Volume normalization
            cell_volume = atoms.get_volume()
            n_atom1 = len(indices1)
            n_atom2 = len(indices2)
            
            # Shell volumes
            dr = rmax / nbins
            shell_volumes = 4 * np.pi * r_values**2 * dr
            shell_volumes[0] = 0  # Avoid division by zero
            
            # Number density of atom2
            if atom1 == atom2:
                rho = (n_atom2 - 1) / cell_volume
            else:
                rho = n_atom2 / cell_volume
            
            # Normalize
            g_r = g_r_sum / (n_frames * n_atom1 * rho * shell_volumes)
            g_r[0] = 0  # Set g(0) = 0
            
            rdf_data[f"{atom1}-{atom2}"] = {
                'r': r_values,
                'g_r': g_r,
                'coordination': calculate_coordination_number(r_values, g_r, rho)
            }
    
    return rdf_data


def calculate_coordination_number(r, g_r, rho):
    """
    Calculate coordination number from RDF
    
    Args:
        r: Distance array
        g_r: RDF values
        rho: Number density
        
    Returns:
        Array of coordination numbers
    """
    dr = r[1] - r[0]
    n_coord = np.zeros_like(r)
    
    for i in range(1, len(r)):
        n_coord[i] = n_coord[i-1] + 4 * np.pi * rho * r[i]**2 * g_r[i] * dr
    
    return n_coord


def plot_rdf_comparison(rdf_data, ref_data=None, output_dir='./'):
    """Plot RDF with optional reference comparison."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Define expected peak positions for BaZrO3
    expected_peaks = {
        'O-O': [2.82, 3.99, 4.88],  # Edge-sharing octahedra
        'Y-O': [2.35],              # Y-O first shell
        'H-O': [0.98, 2.40],        # O-H bond and second shell
        'Zr-O': [2.10],             # Zr-O octahedral
        'Ba-O': [2.90]              # Ba-O cuboctahedral
    }
    
    for pair, data in rdf_data.items():
        plt.figure(figsize=(10, 8))
        
        # Plot RDF
        plt.subplot(2, 1, 1)
        plt.plot(data['r'], data['g_r'], 'b-', linewidth=2, label='NNP')
        
        # Plot reference if available
        if ref_data and pair in ref_data:
            plt.plot(ref_data[pair]['r'], ref_data[pair]['g_r'], 'r--', 
                    linewidth=2, label='Reference')
        
        # Mark expected peaks
        if pair in expected_peaks:
            for peak in expected_peaks[pair]:
                plt.axvline(x=peak, color='gray', linestyle=':', alpha=0.5)
                plt.text(peak, plt.ylim()[1]*0.9, f'{peak:.2f}', 
                        ha='center', fontsize=10)
        
        plt.xlabel('Distance (Å)', fontsize=14)
        plt.ylabel(f'g_{{{pair}}}(r)', fontsize=14)
        plt.title(f'Radial Distribution Function: {pair}', fontsize=16)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.xlim(0, 6)
        
        # Plot coordination number
        plt.subplot(2, 1, 2)
        plt.plot(data['r'], data['coordination'], 'b-', linewidth=2)
        
        # Find and annotate first shell coordination
        if pair in expected_peaks and expected_peaks[pair]:
            first_shell_end = expected_peaks[pair][0] * 1.3
            idx = np.argmin(np.abs(data['r'] - first_shell_end))
            coord_num = data['coordination'][idx]
            plt.axhline(y=coord_num, color='red', linestyle='--', alpha=0.5)
            plt.text(5, coord_num, f'CN = {coord_num:.1f}', 
                    fontsize=12, va='bottom')
        
        plt.xlabel('Distance (Å)', fontsize=14)
        plt.ylabel('Coordination Number', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.xlim(0, 6)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/rdf_{pair}.png", dpi=300, bbox_inches='tight')
        plt.close()


def analyze_structure_stability(trajectory, output_dir):
    """Analyze structural stability over time."""
    
    # Track key structural parameters
    lattice_params = []
    volumes = []
    
    for atoms in trajectory:
        cell = atoms.get_cell()
        lattice_params.append(cell.lengths())
        volumes.append(atoms.get_volume())
    
    lattice_params = np.array(lattice_params)
    volumes = np.array(volumes)
    
    # Plot lattice parameter evolution
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 1, 1)
    time = np.arange(len(trajectory)) * 0.01  # Assuming 10 fs between frames
    plt.plot(time, lattice_params[:, 0], 'r-', label='a')
    plt.plot(time, lattice_params[:, 1], 'g-', label='b')
    plt.plot(time, lattice_params[:, 2], 'b-', label='c')
    plt.xlabel('Time (ps)', fontsize=14)
    plt.ylabel('Lattice Parameter (Å)', fontsize=14)
    plt.title('Lattice Parameter Evolution', fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 1, 2)
    plt.plot(time, volumes, 'k-', linewidth=2)
    plt.xlabel('Time (ps)', fontsize=14)
    plt.ylabel('Volume (Å³)', fontsize=14)
    plt.title('Cell Volume Evolution', fontsize=16)
    plt.grid(True, alpha=0.3)
    
    # Add statistics
    vol_mean = np.mean(volumes)
    vol_std = np.std(volumes)
    plt.axhline(y=vol_mean, color='red', linestyle='--', alpha=0.5)
    plt.text(time[-1]*0.7, vol_mean, 
            f'Mean = {vol_mean:.1f} ± {vol_std:.1f} Å³', 
            fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor="white"))
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/structure_stability.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Print summary statistics
    print("\nStructural Stability Summary:")
    print(f"Average lattice parameters: a={np.mean(lattice_params[:,0]):.3f} Å")
    print(f"                           b={np.mean(lattice_params[:,1]):.3f} Å")
    print(f"                           c={np.mean(lattice_params[:,2]):.3f} Å")
    print(f"Volume fluctuation: {vol_std/vol_mean*100:.2f}%")


def main():
    """Main analysis function."""
    args = parse_arguments()
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("Structure Validation Analysis")
    print("=" * 50)
    
    # Read trajectory
    print(f"Reading trajectory: {args.traj_file}")
    trajectory = read(args.traj_file, index=f'::{args.skip_frames}')
    print(f"Loaded {len(trajectory)} frames")
    
    # Define atom pairs for RDF
    pairs = [('O', 'O'), ('Y', 'O'), ('H', 'O'), ('Zr', 'O'), ('Ba', 'O')]
    
    # Calculate RDF
    rdf_data = calculate_rdf(trajectory, pairs, args.rmax, args.nbins)
    
    # Load reference data if provided
    ref_data = None
    if args.ref_traj:
        print(f"\nReading reference trajectory: {args.ref_traj}")
        ref_trajectory = read(args.ref_traj, index=f'::{args.skip_frames}')
        ref_data = calculate_rdf(ref_trajectory, pairs, args.rmax, args.nbins)
    
    # Plot results
    plot_rdf_comparison(rdf_data, ref_data, args.output_dir)
    
    # Analyze structural stability
    analyze_structure_stability(trajectory, args.output_dir)
    
    # Save RDF data
    for pair, data in rdf_data.items():
        np.savetxt(f"{args.output_dir}/rdf_{pair}.txt", 
                  np.column_stack((data['r'], data['g_r'], data['coordination'])),
                  header='r(Å) g(r) N(r)')
    
    print(f"\nAnalysis complete! Results saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
