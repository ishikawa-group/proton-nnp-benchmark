#!/usr/bin/env python3
"""
Percolation network analysis for proton transport
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import networkx as nx
from scipy.spatial import distance_matrix
from ase.io import read
from collections import defaultdict
import matplotlib.cm as cm


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Percolation network analysis for proton transport')
    
    parser.add_argument('--traj_file', required=True, help='Trajectory file path')
    parser.add_argument('--temperature', type=int, required=True, help='Temperature in K')
    parser.add_argument('--oh_cutoff', type=float, default=1.2, help='O-H bond cutoff (Å)')
    parser.add_argument('--network_cutoff', type=float, default=3.5, help='O-O network cutoff (Å)')
    parser.add_argument('--output_dir', default='./percolation_analysis', help='Output directory')
    parser.add_argument('--skip_frames', type=int, default=10, help='Skip frames for efficiency')
    
    return parser.parse_args()


def identify_visited_sites(trajectory, oh_cutoff=1.2, skip_frames=10):
    """Identify all oxygen sites visited by protons during trajectory."""
    symbols = trajectory[0].get_chemical_symbols()
    h_indices = [i for i, s in enumerate(symbols) if s == 'H']
    o_indices = [i for i, s in enumerate(symbols) if s == 'O']
    
    visited_sites = set()
    site_visits = defaultdict(int)
    proton_paths = defaultdict(list)
    
    for frame_idx in range(0, len(trajectory), skip_frames):
        atoms = trajectory[frame_idx]
        for h_idx in h_indices:
            min_dist = float('inf')
            closest_o = None
            for o_idx in o_indices:
                dist = atoms.get_distance(h_idx, o_idx, mic=True)
                if dist < min_dist and dist < oh_cutoff:
                    min_dist = dist
                    closest_o = o_idx
            
            if closest_o is not None:
                visited_sites.add(closest_o)
                site_visits[closest_o] += 1
                if not proton_paths[h_idx] or proton_paths[h_idx][-1] != closest_o:
                    proton_paths[h_idx].append(closest_o)
    
    return visited_sites, site_visits, proton_paths


def build_oxygen_network(atoms, o_indices, network_cutoff=3.5):
    """Build network graph of oxygen atoms."""
    G = nx.Graph()
    G.graph['cell'] = atoms.get_cell()[:]
    G.graph['network_cutoff'] = network_cutoff
    
    for o_idx in o_indices:
        G.add_node(o_idx, position=atoms.positions[o_idx])
    
    for i, o1 in enumerate(o_indices):
        for o2 in o_indices[i+1:]:
            dist = atoms.get_distance(o1, o2, mic=True)
            if dist < network_cutoff:
                G.add_edge(o1, o2, weight=dist)
    
    return G


def check_percolation_pbc(positions, cell, cutoff=3.5):
    """Check if positions form a percolating network considering PBC."""
    if len(positions) < 2:
        return False, []
    
    inv_cell = np.linalg.inv(cell)
    frac_positions = np.dot(positions, inv_cell)
    spanning_axes = []
    
    for axis in range(3):
        frac_range = np.max(frac_positions[:, axis]) - np.min(frac_positions[:, axis])
        
        # Simple check: if span > 70% of cell, likely percolating
        if frac_range > 0.7:
            spanning_axes.append(axis)
    
    return len(spanning_axes) > 0, spanning_axes


def analyze_percolation(G, visited_sites, atoms=None):
    """Analyze percolation properties of visited network."""
    visited_subgraph = G.subgraph(visited_sites)
    components = list(nx.connected_components(visited_subgraph))
    largest_component = max(components, key=len) if components else set()
    
    percolation_data = {
        'n_components': len(components),
        'largest_component_size': len(largest_component),
        'largest_component_fraction': len(largest_component) / len(G.nodes()),
        'visited_fraction': len(visited_sites) / len(G.nodes()),
        'components': components,
        'largest_component': largest_component,
        'is_percolating': False,
        'spanning_dimensions': 0,
        'spanning_axes': []
    }
    
    if largest_component:
        positions = np.array([G.nodes[node]['position'] for node in largest_component])
        cell = atoms.get_cell() if atoms else G.graph.get('cell')
        
        if cell is not None:
            is_percolating, spanning_axes = check_percolation_pbc(
                positions, cell, cutoff=G.graph.get('network_cutoff', 3.5)
            )
            percolation_data['is_percolating'] = is_percolating
            percolation_data['spanning_dimensions'] = len(spanning_axes)
            percolation_data['spanning_axes'] = spanning_axes
    
    return percolation_data


def calculate_bottlenecks(G, visited_sites):
    """
    Identify bottleneck sites in the transport network
    
    Args:
        G: Oxygen network graph
        visited_sites: Set of visited sites
        
    Returns:
        bottlenecks: Dictionary of bottleneck metrics
    """
    visited_subgraph = G.subgraph(visited_sites)
    
    bottlenecks = {}
    
    # Calculate betweenness centrality (sites that many paths go through)
    if len(visited_subgraph) > 2:
        betweenness = nx.betweenness_centrality(visited_subgraph)
        bottlenecks['betweenness'] = betweenness
        
        # Identify critical nodes (removal disconnects network)
        articulation_points = list(nx.articulation_points(visited_subgraph))
        bottlenecks['critical_sites'] = articulation_points
        
        # Calculate node connectivity
        bottlenecks['connectivity'] = nx.node_connectivity(visited_subgraph)
    
    return bottlenecks


def visualize_3d_network(atoms, G, visited_sites, site_visits, percolation_data, output_dir, temperature):
    """Create simplified 3D visualization of the percolation network."""
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot visited sites only
    if visited_sites:
        visited_positions = np.array([G.nodes[node]['position'] for node in visited_sites])
        visit_counts = np.array([site_visits[site] for site in visited_sites])
        
        scatter = ax.scatter(visited_positions[:, 0], visited_positions[:, 1], visited_positions[:, 2],
                           c=visit_counts, cmap='hot', s=100, alpha=0.8)
        plt.colorbar(scatter, label='Visit Count')
        
        # Highlight largest component
        if percolation_data['largest_component']:
            largest_positions = np.array([G.nodes[node]['position'] 
                                        for node in percolation_data['largest_component']])
            ax.scatter(largest_positions[:, 0], largest_positions[:, 1], largest_positions[:, 2],
                      c='green', s=200, alpha=0.6, marker='^')
    
    ax.set_xlabel('X (Å)')
    ax.set_ylabel('Y (Å)')
    ax.set_zlabel('Z (Å)')
    ax.set_title(f'Percolation Network at {temperature}K')
    
    plt.savefig(f"{output_dir}/percolation_network_3d_{temperature}K.png", dpi=300, bbox_inches='tight')
    plt.close()


def plot_percolation_analysis(percolation_data, bottlenecks, temperature, output_dir):
    """Create simplified analysis plots for percolation properties."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Component size distribution
    component_sizes = [len(comp) for comp in percolation_data['components']]
    if component_sizes:
        ax1.hist(component_sizes, bins=20, alpha=0.7, color='blue')
        ax1.axvline(percolation_data['largest_component_size'], color='red', linestyle='--')
        ax1.set_xlabel('Component Size')
        ax1.set_ylabel('Count')
        ax1.set_title('Component Distribution')
    
    # Summary text
    ax2.axis('off')
    summary_text = f"Temperature: {temperature} K\n"
    summary_text += f"Visited sites: {percolation_data['visited_fraction']*100:.1f}%\n"
    summary_text += f"Components: {percolation_data['n_components']}\n"
    summary_text += f"Largest: {percolation_data['largest_component_size']} sites\n"
    summary_text += f"Percolating: {'Yes' if percolation_data['is_percolating'] else 'No'}"
    
    ax2.text(0.1, 0.9, summary_text, transform=ax2.transAxes, fontsize=12,
            verticalalignment='top', bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray"))
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/percolation_analysis_{temperature}K.png", dpi=300, bbox_inches='tight')
    plt.close()


def analyze_proton_paths(proton_paths, G, output_dir, temperature, atoms=None):
    """Simplified analysis of proton paths through the network."""
    path_lengths = []
    
    for proton, path in proton_paths.items():
        if len(path) > 2:
            # Simple path length calculation
            total_distance = 0
            for i in range(len(path)-1):
                if G.has_edge(path[i], path[i+1]):
                    total_distance += G[path[i]][path[i+1]]['weight']
            if total_distance > 0:
                path_lengths.append(total_distance)
    
    # Simple plot
    if path_lengths:
        plt.figure(figsize=(8, 5))
        plt.hist(path_lengths, bins=20, alpha=0.7, color='purple')
        plt.xlabel('Path Length (Å)')
        plt.ylabel('Count')
        plt.title(f'Proton Path Lengths at {temperature}K')
        plt.grid(True, alpha=0.3)
        plt.savefig(f"{output_dir}/proton_paths_{temperature}K.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    return path_lengths, []


def main():
    """Main analysis function."""
    args = parse_arguments()
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Read trajectory and setup
    trajectory = read(args.traj_file, index='::')
    atoms = trajectory[0]
    symbols = atoms.get_chemical_symbols()
    o_indices = [i for i, s in enumerate(symbols) if s == 'O']
    
    # Build network and analyze
    G = build_oxygen_network(atoms, o_indices, args.network_cutoff)
    visited_sites, site_visits, proton_paths = identify_visited_sites(
        trajectory, args.oh_cutoff, args.skip_frames
    )
    
    percolation_data = analyze_percolation(G, visited_sites, atoms)
    bottlenecks = calculate_bottlenecks(G, visited_sites)
    
    # Create plots
    visualize_3d_network(atoms, G, visited_sites, site_visits, 
                        percolation_data, args.output_dir, args.temperature)
    plot_percolation_analysis(percolation_data, bottlenecks, 
                             args.temperature, args.output_dir)
    
    path_lengths, _ = analyze_proton_paths(
        proton_paths, G, args.output_dir, args.temperature, atoms=atoms
    )
    
    # Save summary
    with open(f"{args.output_dir}/percolation_summary_{args.temperature}K.txt", 'w') as f:
        f.write(f"Temperature: {args.temperature} K\n")
        f.write(f"Visited sites: {len(visited_sites)}/{len(o_indices)} ({percolation_data['visited_fraction']*100:.1f}%)\n")
        f.write(f"Components: {percolation_data['n_components']}\n")
        f.write(f"Largest component: {percolation_data['largest_component_size']} sites\n")
        f.write(f"Percolating: {percolation_data['is_percolating']}\n")
        if path_lengths:
            f.write(f"\nPaths analyzed: {len(path_lengths)}\n")
            f.write(f"Mean path length: {np.mean(path_lengths):.2f} Å\n")


if __name__ == "__main__":
    main()
