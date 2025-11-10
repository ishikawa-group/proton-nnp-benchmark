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
    """
    Identify all oxygen sites visited by protons during trajectory
    
    Args:
        trajectory: ASE trajectory
        oh_cutoff: O-H bond cutoff
        skip_frames: Frame skipping for efficiency
        
    Returns:
        visited_sites: Set of oxygen indices visited by protons
        site_visits: Dictionary mapping sites to visit counts
        proton_paths: Dictionary mapping protons to their visited sites
    """
    # Get atom indices
    symbols = trajectory[0].get_chemical_symbols()
    h_indices = [i for i, s in enumerate(symbols) if s == 'H']
    o_indices = [i for i, s in enumerate(symbols) if s == 'O']
    
    visited_sites = set()
    site_visits = defaultdict(int)
    proton_paths = defaultdict(list)
    
    print(f"Analyzing {len(h_indices)} protons across {len(o_indices)} oxygen sites")
    
    # Process trajectory
    for frame_idx in range(0, len(trajectory), skip_frames):
        if frame_idx % 100 == 0:
            print(f"  Processing frame {frame_idx}/{len(trajectory)}")
        
        atoms = trajectory[frame_idx]
        
        for h_idx in h_indices:
            # Find closest oxygen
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
                
                # Track path for each proton
                if not proton_paths[h_idx] or proton_paths[h_idx][-1] != closest_o:
                    proton_paths[h_idx].append(closest_o)
    
    print(f"Total visited sites: {len(visited_sites)} out of {len(o_indices)}")
    return visited_sites, site_visits, proton_paths


def build_oxygen_network(atoms, o_indices, network_cutoff=3.5):
    """
    Build network graph of oxygen atoms
    
    Args:
        atoms: ASE atoms object
        o_indices: List of oxygen indices
        network_cutoff: O-O distance cutoff for connectivity
        
    Returns:
        G: NetworkX graph of oxygen network
    """
    G = nx.Graph()
    
    # Store cell information and cutoff in the graph
    G.graph['cell'] = atoms.get_cell()[:]
    G.graph['network_cutoff'] = network_cutoff
    
    # Add nodes
    for o_idx in o_indices:
        pos = atoms.positions[o_idx]
        G.add_node(o_idx, position=pos)
    
    # Add edges based on distance
    for i, o1 in enumerate(o_indices):
        for o2 in o_indices[i+1:]:
            dist = atoms.get_distance(o1, o2, mic=True)
            if dist < network_cutoff:
                G.add_edge(o1, o2, weight=dist)
    
    return G


def check_percolation_pbc(positions, cell, cutoff=3.5):
    """
    Check if a set of positions forms a percolating network considering PBC
    
    Args:
        positions: Array of positions for sites in component
        cell: Cell vectors
        cutoff: Distance cutoff for connectivity
        
    Returns:
        is_percolating: Boolean indicating if network percolates
        spanning_axes: List of axes (0,1,2) where percolation occurs
    """
    if len(positions) < 2:
        return False, []
    
    # Convert to fractional coordinates
    inv_cell = np.linalg.inv(cell)
    frac_positions = np.dot(positions, inv_cell)
    
    # Check spanning in each direction
    spanning_axes = []
    
    for axis in range(3):
        # Find the range in this axis
        frac_range = np.max(frac_positions[:, axis]) - np.min(frac_positions[:, axis])
        
        # Check if sites are connected across periodic boundary
        # by looking for pairs of sites that are close when considering PBC
        min_frac = np.min(frac_positions[:, axis])
        max_frac = np.max(frac_positions[:, axis])
        
        # Sites near opposite boundaries
        near_min = frac_positions[frac_positions[:, axis] < min_frac + 0.2]
        near_max = frac_positions[frac_positions[:, axis] > max_frac - 0.2]
        
        if len(near_min) > 0 and len(near_max) > 0:
            # Check if any pair is connected across PBC
            for pos1 in near_min:
                for pos2 in near_max:
                    # Calculate PBC distance
                    frac_diff = pos2 - pos1
                    frac_diff[axis] -= 1.0  # Account for PBC in this axis
                    # Wrap other axes
                    frac_diff = frac_diff - np.round(frac_diff)
                    cart_diff = np.dot(frac_diff, cell)
                    dist = np.linalg.norm(cart_diff)
                    
                    if dist < cutoff:
                        spanning_axes.append(axis)
                        break
                if axis in spanning_axes:
                    break
        
        # Alternative check: if the span is > 80% of cell, likely percolating
        elif frac_range > 0.8:
            spanning_axes.append(axis)
    
    is_percolating = len(spanning_axes) > 0
    return is_percolating, spanning_axes


def analyze_percolation(G, visited_sites, atoms=None):
    """
    Analyze percolation properties of visited network
    
    Args:
        G: Full oxygen network graph
        visited_sites: Set of visited oxygen indices
        atoms: ASE atoms object for correct cell parameters
        
    Returns:
        percolation_data: Dictionary with percolation analysis
    """
    # Create subgraph of visited sites
    visited_subgraph = G.subgraph(visited_sites)
    
    # Find connected components
    components = list(nx.connected_components(visited_subgraph))
    largest_component = max(components, key=len) if components else set()
    
    # Initialize percolation data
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
    
    # Check percolation with proper PBC handling
    if largest_component and atoms is not None:
        positions = np.array([G.nodes[node]['position'] for node in largest_component])
        cell = atoms.get_cell()
        cell_lengths = np.array([np.linalg.norm(cell[i]) for i in range(3)])
        
        # Use improved percolation check
        is_percolating, spanning_axes = check_percolation_pbc(
            positions, cell, cutoff=G.graph.get('network_cutoff', 3.5)
        )
        
        percolation_data['is_percolating'] = is_percolating
        percolation_data['spanning_dimensions'] = len(spanning_axes)
        percolation_data['spanning_axes'] = spanning_axes
        percolation_data['cell_lengths'] = cell_lengths
        
        # Also calculate simple span for reference
        span = np.max(positions, axis=0) - np.min(positions, axis=0)
        percolation_data['span'] = span
        
    elif largest_component and 'cell' in G.graph:
        # Fallback to graph-stored cell if atoms not provided
        positions = np.array([G.nodes[node]['position'] for node in largest_component])
        cell = G.graph['cell']
        cell_lengths = np.array([np.linalg.norm(cell[i]) for i in range(3)])
        
        is_percolating, spanning_axes = check_percolation_pbc(
            positions, cell, cutoff=G.graph.get('network_cutoff', 3.5)
        )
        
        percolation_data['is_percolating'] = is_percolating
        percolation_data['spanning_dimensions'] = len(spanning_axes)
        percolation_data['spanning_axes'] = spanning_axes
        percolation_data['cell_lengths'] = cell_lengths
        
        span = np.max(positions, axis=0) - np.min(positions, axis=0)
        percolation_data['span'] = span
    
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
    """Create 3D visualization of the percolation network."""
    
    fig = plt.figure(figsize=(16, 12))
    
    # 3D network plot
    ax1 = fig.add_subplot(221, projection='3d')
    
    # Get positions
    all_positions = np.array([G.nodes[node]['position'] for node in G.nodes()])
    visited_positions = np.array([G.nodes[node]['position'] for node in visited_sites])
    
    # Plot all oxygen sites
    ax1.scatter(all_positions[:, 0], all_positions[:, 1], all_positions[:, 2],
               c='lightgray', s=50, alpha=0.3, label='Unvisited O')
    
    # Color visited sites by visit frequency
    if visited_sites:
        visit_counts = np.array([site_visits[site] for site in visited_sites])
        colors = cm.hot(visit_counts / max(visit_counts))
        
        scatter = ax1.scatter(visited_positions[:, 0], visited_positions[:, 1], visited_positions[:, 2],
                            c=visit_counts, cmap='hot', s=200, alpha=0.8, 
                            edgecolors='black', linewidth=1, label='Visited O')
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax1, pad=0.1)
        cbar.set_label('Visit Count', fontsize=12)
    
    # Draw edges for visited network
    visited_subgraph = G.subgraph(visited_sites)
    for edge in visited_subgraph.edges():
        pos1 = G.nodes[edge[0]]['position']
        pos2 = G.nodes[edge[1]]['position']
        ax1.plot([pos1[0], pos2[0]], [pos1[1], pos2[1]], [pos1[2], pos2[2]],
                'b-', alpha=0.3, linewidth=1)
    
    # Highlight largest component
    if percolation_data['largest_component']:
        largest_positions = np.array([G.nodes[node]['position'] 
                                    for node in percolation_data['largest_component']])
        ax1.scatter(largest_positions[:, 0], largest_positions[:, 1], largest_positions[:, 2],
                   c='green', s=300, alpha=0.5, marker='^', label='Largest component')
    
    ax1.set_xlabel('X (Å)', fontsize=12)
    ax1.set_ylabel('Y (Å)', fontsize=12)
    ax1.set_zlabel('Z (Å)', fontsize=12)
    ax1.set_title(f'3D Percolation Network at {temperature}K', fontsize=14)
    ax1.legend()
    
    # 2D projections
    projections = [('XY', 0, 1), ('XZ', 0, 2), ('YZ', 1, 2)]
    
    for idx, (label, i, j) in enumerate(projections):
        ax = fig.add_subplot(2, 2, idx+2)
        
        # Plot all sites
        ax.scatter(all_positions[:, i], all_positions[:, j], 
                  c='lightgray', s=30, alpha=0.3)
        
        # Plot visited sites
        if visited_sites:
            ax.scatter(visited_positions[:, i], visited_positions[:, j],
                      c=visit_counts, cmap='hot', s=100, alpha=0.8,
                      edgecolors='black', linewidth=0.5)
        
        # Draw edges
        for edge in visited_subgraph.edges():
            pos1 = G.nodes[edge[0]]['position']
            pos2 = G.nodes[edge[1]]['position']
            ax.plot([pos1[i], pos2[i]], [pos1[j], pos2[j]],
                   'b-', alpha=0.2, linewidth=0.5)
        
        ax.set_xlabel(f'{label[0]} (Å)', fontsize=12)
        ax.set_ylabel(f'{label[1]} (Å)', fontsize=12)
        ax.set_title(f'{label} Projection', fontsize=14)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/percolation_network_3d_{temperature}K.png", 
                dpi=300, bbox_inches='tight')
    plt.close()


def plot_percolation_analysis(percolation_data, bottlenecks, temperature, output_dir):
    """Create analysis plots for percolation properties."""
    
    fig = plt.figure(figsize=(14, 10))
    
    # Component size distribution
    ax1 = plt.subplot(2, 2, 1)
    component_sizes = [len(comp) for comp in percolation_data['components']]
    if component_sizes:
        ax1.hist(component_sizes, bins=20, alpha=0.7, color='blue', edgecolor='black')
        ax1.axvline(percolation_data['largest_component_size'], 
                   color='red', linestyle='--', linewidth=2,
                   label=f'Largest: {percolation_data["largest_component_size"]}')
        ax1.set_xlabel('Component Size', fontsize=12)
        ax1.set_ylabel('Count', fontsize=12)
        ax1.set_title('Connected Component Distribution', fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
    
    # Betweenness centrality distribution
    ax2 = plt.subplot(2, 2, 2)
    if 'betweenness' in bottlenecks and bottlenecks['betweenness']:
        betweenness_values = list(bottlenecks['betweenness'].values())
        ax2.hist(betweenness_values, bins=20, alpha=0.7, color='green', edgecolor='black')
        ax2.set_xlabel('Betweenness Centrality', fontsize=12)
        ax2.set_ylabel('Count', fontsize=12)
        ax2.set_title('Bottleneck Site Distribution', fontsize=14)
        ax2.grid(True, alpha=0.3)
    
    # Summary statistics
    ax3 = plt.subplot(2, 2, 3)
    ax3.axis('off')
    
    summary_text = f"Percolation Analysis Summary\n"
    summary_text += f"Temperature: {temperature} K\n\n"
    summary_text += f"Network Statistics:\n"
    summary_text += f"  Visited sites: {percolation_data['visited_fraction']*100:.1f}%\n"
    summary_text += f"  Connected components: {percolation_data['n_components']}\n"
    summary_text += f"  Largest component: {percolation_data['largest_component_size']} sites\n"
    summary_text += f"  Percolating: {'Yes' if percolation_data['is_percolating'] else 'No'}\n"
    
    if 'spanning_dimensions' in percolation_data:
        summary_text += f"  Spanning dimensions: {percolation_data['spanning_dimensions']}/3\n"
    
    if 'critical_sites' in bottlenecks:
        summary_text += f"\nBottleneck Analysis:\n"
        summary_text += f"  Critical sites: {len(bottlenecks['critical_sites'])}\n"
        if 'connectivity' in bottlenecks:
            summary_text += f"  Network connectivity: {bottlenecks['connectivity']}\n"
    
    ax3.text(0.1, 0.9, summary_text, transform=ax3.transAxes,
            fontsize=12, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray"))
    
    # Temperature dependence placeholder
    ax4 = plt.subplot(2, 2, 4)
    ax4.text(0.5, 0.5, 'Temperature dependence\nanalysis requires\nmultiple temperatures',
            ha='center', va='center', fontsize=12, color='gray')
    ax4.set_xlabel('Temperature (K)', fontsize=12)
    ax4.set_ylabel('Percolation Probability', fontsize=12)
    ax4.set_title('Percolation Transition', fontsize=14)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/percolation_analysis_{temperature}K.png", 
                dpi=300, bbox_inches='tight')
    plt.close()


def analyze_proton_paths(proton_paths, G, output_dir, temperature, atoms=None):
    """
    Analyze individual proton paths through the network.
    
    Based on standard definitions from:
    - Kreuer (2003) Annual Review of Materials Research
    - Yamazaki et al. (2013) Nature Materials
    """
    
    path_lengths = []
    path_tortuosities = []
    effective_paths = []
    
    for proton, path in proton_paths.items():
        if len(path) > 1:
            # Remove consecutive duplicates (proton staying at same site)
            cleaned_path = [path[0]]
            for site in path[1:]:
                if site != cleaned_path[-1]:
                    cleaned_path.append(site)
            
            # Only consider paths with actual movement
            if len(cleaned_path) > 2:
                # Calculate effective path segments (remove short loops)
                # This is based on the concept of "productive" hops
                segments = []
                current_segment = [cleaned_path[0]]
                
                for i in range(1, len(cleaned_path)):
                    current_segment.append(cleaned_path[i])
                    
                    # Check if we've returned to a recent site (within 3 hops)
                    if len(current_segment) > 3 and cleaned_path[i] in current_segment[-4:-1]:
                        # This is a short loop, keep only the productive part
                        idx = current_segment[:-1].index(cleaned_path[i])
                        current_segment = current_segment[:idx+1]
                
                # Calculate path length for effective path
                if len(current_segment) > 1:
                    segment_distance = 0
                    for i in range(len(current_segment)-1):
                        if G.has_edge(current_segment[i], current_segment[i+1]):
                            segment_distance += G[current_segment[i]][current_segment[i+1]]['weight']
                    
                    # Calculate direct distance with proper PBC handling
                    start_pos = G.nodes[current_segment[0]]['position']
                    end_pos = G.nodes[current_segment[-1]]['position']
                    
                    # Apply minimum image convention if atoms object is provided
                    if atoms is not None:
                        # Use ASE's distance calculation with PBC
                        direct_distance = atoms.get_distance(
                            current_segment[0], current_segment[-1], mic=True
                        )
                    else:
                        # Fallback to simple distance
                        direct_distance = np.linalg.norm(end_pos - start_pos)
                    
                    # Only include if there's meaningful displacement
                    if direct_distance > 2.0:  # At least one O-O jump distance
                        path_lengths.append(segment_distance)
                        tortuosity = segment_distance / direct_distance
                        
                        # Cap unrealistic tortuosity values
                        # Based on literature, tortuosity rarely exceeds 3-4
                        if tortuosity < 10:  # Sanity check
                            path_tortuosities.append(tortuosity)
                            effective_paths.append({
                                'proton': proton,
                                'path': current_segment,
                                'length': segment_distance,
                                'displacement': direct_distance,
                                'tortuosity': tortuosity
                            })
    
    # Plot path analysis
    if path_lengths:
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.hist(path_lengths, bins=20, alpha=0.7, color='purple', edgecolor='black')
        plt.xlabel('Path Length (Å)', fontsize=12)
        plt.ylabel('Count', fontsize=12)
        plt.title(f'Proton Path Lengths at {temperature}K', fontsize=14)
        plt.grid(True, alpha=0.3)
        
        if path_tortuosities:
            plt.subplot(1, 2, 2)
            plt.hist(path_tortuosities, bins=20, alpha=0.7, color='orange', edgecolor='black')
            plt.xlabel('Tortuosity', fontsize=12)
            plt.ylabel('Count', fontsize=12)
            plt.title('Path Tortuosity Distribution', fontsize=14)
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/proton_paths_{temperature}K.png", 
                    dpi=300, bbox_inches='tight')
        plt.close()
    
    return path_lengths, path_tortuosities


def main():
    """Main analysis function."""
    args = parse_arguments()
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("Percolation Network Analysis")
    print("=" * 50)
    print(f"Temperature: {args.temperature} K")
    print(f"Trajectory: {args.traj_file}")
    
    # Read trajectory
    print("\nReading trajectory...")
    trajectory = read(args.traj_file, index='::')
    print(f"Loaded {len(trajectory)} frames")
    
    # Get reference structure
    atoms = trajectory[0]
    symbols = atoms.get_chemical_symbols()
    o_indices = [i for i, s in enumerate(symbols) if s == 'O']
    
    # Build oxygen network
    print("\nBuilding oxygen network...")
    G = build_oxygen_network(atoms, o_indices, args.network_cutoff)
    G.graph['cell'] = atoms.get_cell()
    print(f"Network has {len(G.nodes())} nodes and {len(G.edges())} edges")
    
    # Identify visited sites
    print("\nIdentifying visited sites...")
    visited_sites, site_visits, proton_paths = identify_visited_sites(
        trajectory, args.oh_cutoff, args.skip_frames
    )
    
    # Analyze percolation (pass atoms for correct cell parameters)
    print("\nAnalyzing percolation properties...")
    percolation_data = analyze_percolation(G, visited_sites, atoms)
    
    # Identify bottlenecks
    print("\nIdentifying bottlenecks...")
    bottlenecks = calculate_bottlenecks(G, visited_sites)
    
    # Visualizations
    print("\nCreating visualizations...")
    visualize_3d_network(atoms, G, visited_sites, site_visits, 
                        percolation_data, args.output_dir, args.temperature)
    
    plot_percolation_analysis(percolation_data, bottlenecks, 
                             args.temperature, args.output_dir)
    
    # Analyze proton paths (pass atoms for proper PBC handling)
    path_lengths, path_tortuosities = analyze_proton_paths(
        proton_paths, G, args.output_dir, args.temperature, atoms=atoms
    )
    
    # Save detailed results
    with open(f"{args.output_dir}/percolation_summary_{args.temperature}K.txt", 'w') as f:
        f.write("Percolation Network Analysis Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Temperature: {args.temperature} K\n")
        f.write(f"Total oxygen sites: {len(o_indices)}\n")
        f.write(f"Visited sites: {len(visited_sites)} ({percolation_data['visited_fraction']*100:.1f}%)\n")
        f.write(f"\nNetwork Properties:\n")
        f.write(f"  Connected components: {percolation_data['n_components']}\n")
        f.write(f"  Largest component: {percolation_data['largest_component_size']} sites\n")
        f.write(f"  Is percolating: {percolation_data['is_percolating']}\n")
        
        if 'spanning_dimensions' in percolation_data:
            f.write(f"  Spanning dimensions: {percolation_data['spanning_dimensions']}/3\n")
            if percolation_data.get('spanning_axes'):
                axes_names = ['X', 'Y', 'Z']
                spanning_names = [axes_names[i] for i in percolation_data['spanning_axes']]
                f.write(f"  Spanning axes: {', '.join(spanning_names)}\n")
        
        if 'critical_sites' in bottlenecks:
            f.write(f"\nBottleneck Sites:\n")
            f.write(f"  Critical sites (articulation points): {len(bottlenecks['critical_sites'])}\n")
            f.write(f"  Site indices: {bottlenecks['critical_sites']}\n")
        
        if path_lengths:
            f.write(f"\nPath Statistics:\n")
            f.write(f"  Number of effective paths: {len(path_lengths)}\n")
            f.write(f"  Mean path length: {np.mean(path_lengths):.2f} Å\n")
            f.write(f"  Path length range: {np.min(path_lengths):.2f} - {np.max(path_lengths):.2f} Å\n")
            if path_tortuosities:
                f.write(f"  Mean tortuosity: {np.mean(path_tortuosities):.2f}\n")
                f.write(f"  Tortuosity range: {np.min(path_tortuosities):.2f} - {np.max(path_tortuosities):.2f}\n")
                f.write(f"  Median tortuosity: {np.median(path_tortuosities):.2f}\n")
    
    # Save network data for further analysis
    if visited_sites:
        np.savetxt(f"{args.output_dir}/visited_sites_{args.temperature}K.txt", 
                  list(visited_sites), fmt='%d')
    
    print(f"\nAnalysis complete! Results saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
