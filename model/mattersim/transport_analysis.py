#!/usr/bin/env python3
"""
Unified transport analysis for proton conductors.
Combines microscopic transport and percolation network analysis.
Focuses on key physical metrics with proper PBC handling.
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import curve_fit
from ase.io import read
import networkx as nx
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Unified transport analysis')
    
    parser.add_argument('--traj_file', required=True, help='Trajectory file path')
    parser.add_argument('--temperature', type=int, required=True, help='Temperature in K')
    parser.add_argument('--time_step', type=float, default=0.5, help='Time step in fs')
    parser.add_argument('--save_freq', type=int, default=100, help='Trajectory save frequency (steps between frames)')
    parser.add_argument('--oh_cutoff', type=float, default=1.2, help='O-H bond cutoff (Å)')
    parser.add_argument('--oo_cutoff', type=float, default=3.5, help='O-O network cutoff (Å)')
    parser.add_argument('--output_dir', default='./transport_analysis', help='Output directory')
    parser.add_argument('--fit_start', type=float, default=10.0, help='MSD fit start time (ps)')
    parser.add_argument('--fit_end', type=float, default=None, help='MSD fit end time (ps)')
    
    return parser.parse_args()


def apply_mic(dr, cell):
    """Apply minimum image convention for periodic boundaries."""
    # Check if cell is valid (non-zero and non-singular)
    if cell is None or cell.shape != (3, 3) or np.abs(np.linalg.det(cell)) < 1e-10:
        # No valid cell, return displacement without PBC
        return dr
    
    try:
        # Convert to fractional coordinates
        inv_cell = np.linalg.inv(cell.T)
        frac_dr = np.dot(dr, inv_cell)
        # Wrap to [-0.5, 0.5]
        frac_dr = frac_dr - np.round(frac_dr)
        # Convert back to Cartesian
        return np.dot(frac_dr, cell.T)
    except np.linalg.LinAlgError:
        # If inversion fails, return displacement without PBC
        return dr


def calculate_msd_with_pbc(trajectory, h_indices, time_step, save_freq):
    """
    Calculate MSD with proper PBC handling.
    
    Args:
        trajectory: ASE trajectory
        h_indices: Hydrogen atom indices
        time_step: MD time step in fs
        save_freq: Trajectory save frequency
    
    Returns:
        time_ps: Time array in ps
        msd: MSD array in Å²
    """
    n_frames = len(trajectory)
    max_lag = min(n_frames // 4, 1000)  # Use 1/4 of trajectory for good statistics
    lags = np.arange(1, max_lag, 10)  # Sample every 10 frames
    
    msd_values = []
    time_values = []
    
    print("Calculating MSD with PBC...")
    for lag in lags:
        displacements = []
        
        for t0 in range(n_frames - lag):
            for h_idx in h_indices:
                r0 = trajectory[t0].positions[h_idx]
                r1 = trajectory[t0 + lag].positions[h_idx]
                
                # Apply minimum image convention
                dr = apply_mic(r1 - r0, trajectory[t0].cell)
                displacements.append(np.sum(dr**2))
        
        msd_values.append(np.mean(displacements))
        time_values.append(lag * time_step * save_freq / 1000)  # Convert to ps
    
    return np.array(time_values), np.array(msd_values)


def fit_diffusion_coefficient(time_ps, msd, fit_start=10.0, fit_end=None):
    """
    Extract diffusion coefficient from MSD linear regime.
    
    Returns:
        D: Diffusion coefficient in cm²/s
        D_error: Standard error
        R2: Coefficient of determination
    """
    if fit_end is None:
        fit_end = min(time_ps[-1], time_ps[-1] * 0.5)
    
    # Select fitting range
    mask = (time_ps >= fit_start) & (time_ps <= fit_end)
    t_fit = time_ps[mask]
    msd_fit = msd[mask]
    
    if len(t_fit) < 5:
        print("Warning: Too few points for reliable fitting")
        return None, None, None
    
    # Linear fit: MSD = 6*D*t
    slope, intercept, r_value, p_value, std_err = stats.linregress(t_fit, msd_fit)
    
    # Convert to diffusion coefficient
    D = slope / 6.0 * 1e-8  # Å²/ps to cm²/s
    D_error = std_err / 6.0 * 1e-8
    
    return D, D_error, r_value**2


def identify_hops_and_network(trajectory, h_indices, o_indices, oh_cutoff, time_step, save_freq):
    """
    Identify proton hops and build oxygen network connectivity.
    
    Args:
        trajectory: ASE trajectory
        h_indices: Hydrogen atom indices
        o_indices: Oxygen atom indices
        oh_cutoff: O-H bond cutoff
        time_step: MD time step in fs
        save_freq: Trajectory save frequency
        
    Returns:
        hop_events: List of hop events
        visited_sites: Set of visited oxygen indices
    """
    hop_events = []
    visited_sites = set()
    proton_hosts = []
    
    print("Identifying proton hops...")
    
    # First pass: identify proton-oxygen associations
    for frame_idx, atoms in enumerate(trajectory):
        frame_hosts = {}
        
        for h_idx in h_indices:
            # Find closest oxygen within cutoff
            h_pos = atoms.positions[h_idx]
            min_dist = oh_cutoff
            host_o = None
            
            for o_idx in o_indices:
                o_pos = atoms.positions[o_idx]
                # Use ASE's distance method for PBC
                dist = atoms.get_distance(h_idx, o_idx, mic=True)
                
                if dist < min_dist:
                    min_dist = dist
                    host_o = o_idx
            
            if host_o is not None:
                frame_hosts[h_idx] = host_o
                visited_sites.add(host_o)
        
        proton_hosts.append(frame_hosts)
        
        # Detect hops by comparing with previous frame
        if frame_idx > 0:
            for h_idx in h_indices:
                prev_host = proton_hosts[frame_idx-1].get(h_idx)
                curr_host = frame_hosts.get(h_idx)
                
                if prev_host is not None and curr_host is not None and prev_host != curr_host:
                    # Calculate hop distance
                    hop_dist = atoms.get_distance(prev_host, curr_host, mic=True)
                    
                    # Calculate O-H-O angle at hop
                    # Use current frame positions for simplicity
                    o1_pos = atoms.positions[prev_host]
                    h_pos = atoms.positions[h_idx]
                    o2_pos = atoms.positions[curr_host]
                    
                    # Vectors O1->H and O2->H
                    v1 = apply_mic(h_pos - o1_pos, atoms.cell)
                    v2 = apply_mic(h_pos - o2_pos, atoms.cell)
                    
                    # Calculate angle
                    cos_angle = -np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                    angle = np.arccos(np.clip(cos_angle, -1, 1)) * 180 / np.pi
                    
                    hop_events.append({
                        'frame': frame_idx,
                        'time': frame_idx * time_step * save_freq / 1000,  # ps
                        'proton': h_idx,
                        'from': prev_host,
                        'to': curr_host,
                        'distance': hop_dist,
                        'angle': angle
                    })
    
    print(f"Found {len(hop_events)} hop events")
    print(f"Visited {len(visited_sites)}/{len(o_indices)} oxygen sites")
    
    return hop_events, visited_sites


def analyze_oxygen_network(atoms, o_indices, visited_sites, oo_cutoff=3.5):
    """
    Build and analyze oxygen network connectivity.
    
    Returns:
        network_stats: Dictionary with network statistics
    """
    # Build network graph
    G = nx.Graph()
    
    # Add all oxygen nodes
    for o_idx in o_indices:
        G.add_node(o_idx)
    
    # Add edges based on O-O distance
    for i, o1 in enumerate(o_indices):
        for o2 in o_indices[i+1:]:
            dist = atoms.get_distance(o1, o2, mic=True)
            if dist < oo_cutoff:
                G.add_edge(o1, o2, weight=dist)
    
    # Analyze visited subnetwork
    if visited_sites:
        visited_subgraph = G.subgraph(visited_sites)
        components = list(nx.connected_components(visited_subgraph))
        largest_component = max(components, key=len) if components else set()
        
        network_stats = {
            'total_sites': len(o_indices),
            'visited_sites': len(visited_sites),
            'visited_fraction': len(visited_sites) / len(o_indices),
            'n_components': len(components),
            'largest_component_size': len(largest_component),
            'is_percolating': len(largest_component) > 0.5 * len(visited_sites),
            'graph': G
        }
    else:
        network_stats = {
            'total_sites': len(o_indices),
            'visited_sites': 0,
            'visited_fraction': 0,
            'n_components': 0,
            'largest_component_size': 0,
            'is_percolating': False,
            'graph': G
        }
    
    return network_stats


def calculate_hop_statistics(hop_events, total_time, n_protons):
    """Calculate comprehensive hop statistics."""
    if not hop_events:
        return {
            'n_hops': 0,
            'hop_rate': 0,
            'distances': [],
            'angles': [],
            'waiting_times': []
        }
    
    # Basic statistics
    distances = [hop['distance'] for hop in hop_events]
    angles = [hop['angle'] for hop in hop_events]
    
    # Hop rate
    hop_rate = len(hop_events) / (total_time * n_protons)
    
    # Waiting times between hops for each proton
    proton_hop_times = defaultdict(list)
    for hop in sorted(hop_events, key=lambda x: x['time']):
        proton_hop_times[hop['proton']].append(hop['time'])
    
    waiting_times = []
    for hop_times in proton_hop_times.values():
        if len(hop_times) > 1:
            for i in range(1, len(hop_times)):
                waiting_times.append(hop_times[i] - hop_times[i-1])
    
    # Count active protons
    active_protons = len(proton_hop_times)
    
    return {
        'n_hops': len(hop_events),
        'hop_rate': hop_rate,
        'active_protons': active_protons,
        'active_fraction': active_protons / n_protons,
        'distances': distances,
        'mean_distance': np.mean(distances) if distances else 0,
        'std_distance': np.std(distances) if distances else 0,
        'angles': angles,
        'mean_angle': np.mean(angles) if angles else 0,
        'std_angle': np.std(angles) if angles else 0,
        'waiting_times': waiting_times,
        'mean_waiting': np.mean(waiting_times) if waiting_times else 0
    }


def plot_transport_analysis(time_ps, msd, D_results, hop_stats, network_stats, 
                          temperature, output_dir):
    """Create comprehensive transport analysis plots."""
    
    fig = plt.figure(figsize=(16, 10))
    
    # 1. MSD with linear fit
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(time_ps, msd, 'b-', linewidth=2, label='MSD data')
    
    # Show linear fit region
    if D_results[0] is not None:
        D, D_err, R2 = D_results
        fit_start = 10.0
        fit_end = min(time_ps[-1], time_ps[-1] * 0.5)
        mask = (time_ps >= fit_start) & (time_ps <= fit_end)
        fit_line = 6 * D * 1e8 * time_ps[mask]  # Convert back to Å²/ps
        ax1.plot(time_ps[mask], fit_line, 'r--', linewidth=2,
                label=f'Linear fit: D = {D:.2e} cm²/s\nR² = {R2:.4f}')
    
    ax1.set_xlabel('Time (ps)', fontsize=12)
    ax1.set_ylabel('MSD (Å²)', fontsize=12)
    ax1.set_title('Mean Squared Displacement', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Hop distance distribution
    ax2 = plt.subplot(2, 3, 2)
    if hop_stats['distances']:
        ax2.hist(hop_stats['distances'], bins=20, alpha=0.7, 
                color='green', edgecolor='black')
        ax2.axvline(hop_stats['mean_distance'], color='red', linestyle='--',
                   label=f'Mean = {hop_stats["mean_distance"]:.2f} Å')
        ax2.set_xlabel('Hop Distance (Å)', fontsize=12)
        ax2.set_ylabel('Count', fontsize=12)
        ax2.set_title('Hop Distance Distribution', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    
    # 3. O-H-O angle distribution
    ax3 = plt.subplot(2, 3, 3)
    if hop_stats['angles']:
        ax3.hist(hop_stats['angles'], bins=30, alpha=0.7,
                color='purple', edgecolor='black')
        ax3.axvline(hop_stats['mean_angle'], color='red', linestyle='--',
                   label=f'Mean = {hop_stats["mean_angle"]:.1f}°')
        ax3.axvline(180, color='orange', linestyle=':', linewidth=2,
                   label='Linear (180°)')
        ax3.set_xlabel('O-H-O Angle (degrees)', fontsize=12)
        ax3.set_ylabel('Count', fontsize=12)
        ax3.set_title('O-H-O Angle Distribution', fontsize=14)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    
    # 4. Waiting time distribution
    ax4 = plt.subplot(2, 3, 4)
    if len(hop_stats['waiting_times']) > 5:
        times = np.array(hop_stats['waiting_times'])
        ax4.hist(times, bins=20, alpha=0.7, color='orange', 
                edgecolor='black', density=True)
        
        # Exponential fit
        if len(times) > 10:
            tau = np.mean(times)
            t_range = np.linspace(0, max(times), 100)
            exp_fit = (1/tau) * np.exp(-t_range/tau)
            ax4.plot(t_range, exp_fit, 'r-', linewidth=2,
                    label=f'τ = {tau:.2f} ps')
            ax4.legend()
        
        ax4.set_xlabel('Waiting Time (ps)', fontsize=12)
        ax4.set_ylabel('Probability Density', fontsize=12)
        ax4.set_title('Hop Waiting Times', fontsize=14)
        ax4.grid(True, alpha=0.3)
    
    # 5. Network connectivity visualization
    ax5 = plt.subplot(2, 3, 5)
    visited_fraction = network_stats['visited_fraction']
    
    # Simple bar chart for network statistics
    labels = ['Total O', 'Visited O', 'Largest\nCluster']
    values = [network_stats['total_sites'],
              network_stats['visited_sites'],
              network_stats['largest_component_size']]
    colors = ['lightgray', 'lightblue', 'darkblue']
    
    bars = ax5.bar(labels, values, color=colors, edgecolor='black')
    ax5.set_ylabel('Number of Sites', fontsize=12)
    ax5.set_title('Network Connectivity', fontsize=14)
    
    # Add percentage labels
    ax5.text(1, network_stats['visited_sites'] + 1,
            f'{visited_fraction:.1%}', ha='center', fontsize=10)
    
    # Add percolation indicator
    perc_text = 'Percolating' if network_stats['is_percolating'] else 'Not Percolating'
    ax5.text(0.5, 0.95, perc_text, transform=ax5.transAxes,
            ha='center', va='top', fontsize=12, fontweight='bold',
            bbox=dict(boxstyle="round,pad=0.3", 
                     facecolor='lightgreen' if network_stats['is_percolating'] else 'lightcoral'))
    
    # 6. Summary statistics
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    
    summary = f"Transport Summary at {temperature}K\n\n"
    
    # Diffusion
    if D_results[0] is not None:
        summary += f"Diffusion:\n"
        summary += f"  D = {D_results[0]:.3e} ± {D_results[1]:.3e} cm²/s\n"
        summary += f"  log₁₀(D) = {np.log10(D_results[0]):.2f}\n\n"
    
    # Hopping
    summary += f"Proton Hopping:\n"
    summary += f"  Total hops: {hop_stats['n_hops']}\n"
    summary += f"  Hop rate: {hop_stats['hop_rate']:.3f} hops/ps/proton\n"
    summary += f"  Active protons: {hop_stats['active_fraction']:.1%}\n\n"
    
    # Network
    summary += f"Network:\n"
    summary += f"  Visited sites: {network_stats['visited_fraction']:.1%}\n"
    summary += f"  Components: {network_stats['n_components']}\n"
    summary += f"  Percolating: {'Yes' if network_stats['is_percolating'] else 'No'}"
    
    ax6.text(0.1, 0.9, summary, transform=ax6.transAxes,
            fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow"))
    
    plt.suptitle(f'Transport Analysis at {temperature}K', fontsize=16)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/transport_analysis_{temperature}K.png", 
                dpi=300, bbox_inches='tight')
    plt.close()


def save_results(output_dir, temperature, time_ps, msd, D_results, 
                hop_events, hop_stats, network_stats):
    """Save all analysis results."""
    
    # Save MSD data
    msd_file = f"{output_dir}/msd_data_{temperature}K.txt"
    np.savetxt(msd_file, np.column_stack((time_ps, msd)),
              header='Time(ps) MSD(Å²)', fmt='%.6f')
    
    # Save hop events
    if hop_events:
        hop_file = f"{output_dir}/hop_events_{temperature}K.txt"
        with open(hop_file, 'w') as f:
            f.write("# Frame Time(ps) Proton From_O To_O Distance(Å) Angle(deg)\n")
            for hop in hop_events:
                f.write(f"{hop['frame']:6d} {hop['time']:8.3f} {hop['proton']:6d} "
                       f"{hop['from']:6d} {hop['to']:6d} "
                       f"{hop['distance']:8.3f} {hop['angle']:8.1f}\n")
    
    # Save comprehensive summary
    summary_file = f"{output_dir}/transport_summary_{temperature}K.txt"
    with open(summary_file, 'w') as f:
        f.write("="*60 + "\n")
        f.write(f"Unified Transport Analysis Summary at {temperature}K\n")
        f.write("="*60 + "\n\n")
        
        # Diffusion results
        f.write("DIFFUSION ANALYSIS:\n")
        f.write("-"*30 + "\n")
        if D_results[0] is not None:
            D, D_err, R2 = D_results
            f.write(f"Diffusion coefficient: {D:.3e} ± {D_err:.3e} cm²/s\n")
            f.write(f"log₁₀(D): {np.log10(D):.3f}\n")
            f.write(f"Linear fit R²: {R2:.4f}\n")
            f.write(f"Fit range: {10.0:.1f} - {min(time_ps[-1], time_ps[-1]*0.5):.1f} ps\n")
        else:
            f.write("Diffusion coefficient could not be calculated\n")
        
        # Hop statistics
        f.write("\n\nPROTON HOP STATISTICS:\n")
        f.write("-"*30 + "\n")
        f.write(f"Total hop events: {hop_stats['n_hops']}\n")
        f.write(f"Hop rate: {hop_stats['hop_rate']:.4f} hops/ps/proton\n")
        f.write(f"Active protons: {hop_stats['active_protons']}/{hop_stats['n_hops']//hop_stats['hop_rate'] if hop_stats['hop_rate'] > 0 else 0:.0f} "
               f"({hop_stats['active_fraction']:.1%})\n")
        f.write(f"Mean hop distance: {hop_stats['mean_distance']:.3f} ± {hop_stats['std_distance']:.3f} Å\n")
        f.write(f"Mean O-H-O angle: {hop_stats['mean_angle']:.1f} ± {hop_stats['std_angle']:.1f}°\n")
        if hop_stats['waiting_times']:
            f.write(f"Mean waiting time: {hop_stats['mean_waiting']:.3f} ps\n")
            f.write(f"Number of waiting time measurements: {len(hop_stats['waiting_times'])}\n")
        
        # Network analysis
        f.write("\n\nNETWORK PERCOLATION:\n")
        f.write("-"*30 + "\n")
        f.write(f"Total oxygen sites: {network_stats['total_sites']}\n")
        f.write(f"Visited sites: {network_stats['visited_sites']} ({network_stats['visited_fraction']:.1%})\n")
        f.write(f"Connected components: {network_stats['n_components']}\n")
        f.write(f"Largest component: {network_stats['largest_component_size']} sites\n")
        f.write(f"Network percolating: {'Yes' if network_stats['is_percolating'] else 'No'}\n")
        
        # For Arrhenius analysis
        f.write("\n\nFOR ARRHENIUS ANALYSIS:\n")
        f.write("-"*30 + "\n")
        f.write(f"Temperature: {temperature} K\n")
        f.write(f"1000/T: {1000/temperature:.3f} K⁻¹\n")
        if D_results[0] is not None:
            f.write(f"ln(D): {np.log(D_results[0]):.3f}\n")
            f.write(f"log₁₀(D): {np.log10(D_results[0]):.3f}\n")


def main():
    """Main analysis function."""
    args = parse_arguments()
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("UNIFIED TRANSPORT ANALYSIS")
    print("="*60)
    print(f"Temperature: {args.temperature} K")
    print(f"Trajectory: {args.traj_file}")
    print(f"Output directory: {args.output_dir}")
    
    # Load trajectory
    print("\nLoading trajectory...")
    trajectory = read(args.traj_file, index=':')
    total_time = len(trajectory) * args.time_step * args.save_freq / 1000  # ps
    print(f"Loaded {len(trajectory)} frames ({total_time:.1f} ps)")
    
    # Get atom indices
    symbols = trajectory[0].get_chemical_symbols()
    h_indices = [i for i, s in enumerate(symbols) if s == 'H']
    o_indices = [i for i, s in enumerate(symbols) if s == 'O']
    print(f"System contains {len(h_indices)} H and {len(o_indices)} O atoms")
    
    # 1. Calculate MSD with proper PBC
    print("\n1. Calculating mean squared displacement...")
    time_ps, msd = calculate_msd_with_pbc(trajectory, h_indices, args.time_step, args.save_freq)
    
    # 2. Extract diffusion coefficient
    print("2. Fitting diffusion coefficient...")
    D_results = fit_diffusion_coefficient(time_ps, msd, args.fit_start, args.fit_end)
    if D_results[0] is not None:
        print(f"   D = {D_results[0]:.3e} ± {D_results[1]:.3e} cm²/s (R² = {D_results[2]:.4f})")
    
    # 3. Identify hops and build network
    print("\n3. Identifying proton hops...")
    hop_events, visited_sites = identify_hops_and_network(
        trajectory, h_indices, o_indices, args.oh_cutoff, args.time_step, args.save_freq
    )
    
    # 4. Analyze hop statistics
    print("4. Calculating hop statistics...")
    hop_stats = calculate_hop_statistics(hop_events, total_time, len(h_indices))
    print(f"   Hop rate: {hop_stats['hop_rate']:.4f} hops/ps/proton")
    
    # 5. Analyze oxygen network
    print("\n5. Analyzing oxygen network...")
    network_stats = analyze_oxygen_network(
        trajectory[0], o_indices, visited_sites, args.oo_cutoff
    )
    print(f"   Network percolating: {network_stats['is_percolating']}")
    
    # 6. Generate plots
    print("\n6. Generating plots...")
    plot_transport_analysis(
        time_ps, msd, D_results, hop_stats, network_stats,
        args.temperature, args.output_dir
    )
    
    # 7. Save results
    print("7. Saving results...")
    save_results(
        args.output_dir, args.temperature, time_ps, msd, D_results,
        hop_events, hop_stats, network_stats
    )
    
    print(f"\nAnalysis complete! Results saved to: {args.output_dir}/")
    print("="*60)


if __name__ == "__main__":
    main()
