#!/usr/bin/env python3
"""
MACE Percolation Network Analysis
Analyzes oxygen network connectivity and proton percolation pathways
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import networkx as nx
from scipy.spatial import KDTree
from collections import defaultdict

from ase import Atoms
from ase.io import read
from ase.geometry.analysis import Analysis

def parse_args():
    parser = argparse.ArgumentParser(description='Percolation network analysis for MACE MD')
    parser.add_argument('trajectory', help='Path to trajectory file')
    parser.add_argument('--output-dir', default='percolation_analysis', help='Output directory')
    parser.add_argument('--oo-cutoff', type=float, default=3.5, help='O-O cutoff distance (Å)')
    parser.add_argument('--oh-cutoff', type=float, default=1.3, help='O-H cutoff distance (Å)')
    parser.add_argument('--frame', type=int, default=0, help='Frame to analyze')
    parser.add_argument('--analyze-all', action='store_true', help='Analyze all frames')
    parser.add_argument('--temperature', type=int, help='Temperature in K')
    parser.add_argument('--visualize', action='store_true', help='Create network visualizations')
    return parser.parse_args()

class PercolationAnalysis:
    """Analyze percolation properties of proton conducting networks"""
    
    def __init__(self, atoms, oo_cutoff=3.5, oh_cutoff=1.3):
        """
        Initialize percolation analysis
        
        Parameters:
        -----------
        atoms : ASE Atoms object
            Structure to analyze
        oo_cutoff : float
            O-O cutoff distance in Å
        oh_cutoff : float
            O-H cutoff distance in Å
        """
        self.atoms = atoms
        self.oo_cutoff = oo_cutoff
        self.oh_cutoff = oh_cutoff
        
        # Get atom indices
        self.symbols = np.array(atoms.get_chemical_symbols())
        self.o_indices = np.where(self.symbols == 'O')[0]
        self.h_indices = np.where(self.symbols == 'H')[0]
        
        # Initialize networks
        self.oxygen_network = None
        self.proton_network = None
        
    def build_oxygen_network(self):
        """Build oxygen connectivity network"""
        
        G = nx.Graph()
        
        # Add oxygen nodes with positions
        positions = self.atoms.positions
        for o_idx in self.o_indices:
            G.add_node(o_idx, pos=positions[o_idx], element='O')
        
        # Add edges based on O-O distance
        ana = Analysis(self.atoms)
        
        for i, o1_idx in enumerate(self.o_indices):
            for o2_idx in self.o_indices[i+1:]:
                # Calculate distance with PBC
                dist = ana.get_distances(o1_idx, [o2_idx], mic=True)[0][0]
                
                if dist < self.oo_cutoff:
                    G.add_edge(o1_idx, o2_idx, weight=dist)
        
        self.oxygen_network = G
        return G
    
    def build_proton_network(self):
        """Build proton transport network including H positions"""
        
        if self.oxygen_network is None:
            self.build_oxygen_network()
        
        # Create a copy of oxygen network
        G = self.oxygen_network.copy()
        
        # Add hydrogen nodes and connections
        positions = self.atoms.positions
        ana = Analysis(self.atoms)
        
        for h_idx in self.h_indices:
            # Add H node
            G.add_node(h_idx, pos=positions[h_idx], element='H')
            
            # Connect to nearby oxygens
            for o_idx in self.o_indices:
                dist = ana.get_distances(h_idx, [o_idx], mic=True)[0][0]
                
                if dist < self.oh_cutoff:
                    G.add_edge(h_idx, o_idx, weight=dist, bond_type='O-H')
        
        self.proton_network = G
        return G
    
    def analyze_connectivity(self):
        """Analyze network connectivity and percolation"""
        
        if self.oxygen_network is None:
            self.build_oxygen_network()
        
        # Basic connectivity metrics
        connectivity = {
            'n_nodes': self.oxygen_network.number_of_nodes(),
            'n_edges': self.oxygen_network.number_of_edges(),
            'density': nx.density(self.oxygen_network),
            'average_degree': np.mean([d for n, d in self.oxygen_network.degree()]),
            'clustering_coefficient': nx.average_clustering(self.oxygen_network)
        }
        
        # Connected components
        components = list(nx.connected_components(self.oxygen_network))
        connectivity['n_components'] = len(components)
        connectivity['largest_component_size'] = len(max(components, key=len)) if components else 0
        connectivity['is_percolating'] = connectivity['largest_component_size'] == connectivity['n_nodes']
        
        # Component sizes distribution
        component_sizes = [len(c) for c in components]
        connectivity['component_sizes'] = component_sizes
        
        # Path analysis
        if connectivity['is_percolating']:
            # Calculate diameter and average shortest path
            largest = max(components, key=len)
            subgraph = self.oxygen_network.subgraph(largest)
            connectivity['diameter'] = nx.diameter(subgraph)
            connectivity['avg_shortest_path'] = nx.average_shortest_path_length(subgraph)
        else:
            connectivity['diameter'] = np.inf
            connectivity['avg_shortest_path'] = np.inf
        
        return connectivity
    
    def analyze_proton_sites(self):
        """Analyze proton distribution in the network"""
        
        if self.proton_network is None:
            self.build_proton_network()
        
        proton_stats = {
            'n_protons': len(self.h_indices),
            'n_oxygens': len(self.o_indices),
            'proton_oxygen_ratio': len(self.h_indices) / len(self.o_indices)
        }
        
        # Count O-H bonds per oxygen
        oh_bonds_per_o = defaultdict(int)
        for h_idx in self.h_indices:
            for neighbor in self.proton_network.neighbors(h_idx):
                if neighbor in self.o_indices:
                    oh_bonds_per_o[neighbor] += 1
        
        # Statistics
        coordination_numbers = list(oh_bonds_per_o.values())
        uncoordinated_o = len(self.o_indices) - len(oh_bonds_per_o)
        
        proton_stats['oh_bonds'] = sum(coordination_numbers)
        proton_stats['coordinated_oxygens'] = len(oh_bonds_per_o)
        proton_stats['uncoordinated_oxygens'] = uncoordinated_o
        proton_stats['avg_oh_coordination'] = np.mean(coordination_numbers) if coordination_numbers else 0
        proton_stats['max_oh_coordination'] = max(coordination_numbers) if coordination_numbers else 0
        
        # Distribution of O-H coordination
        coord_dist = defaultdict(int)
        for coord in coordination_numbers:
            coord_dist[coord] += 1
        for i in range(uncoordinated_o):
            coord_dist[0] += 1
        
        proton_stats['coordination_distribution'] = dict(coord_dist)
        
        return proton_stats
    
    def find_percolation_pathways(self, source=None, target=None):
        """Find percolation pathways through the network"""
        
        if self.oxygen_network is None:
            self.build_oxygen_network()
        
        # Get largest component (percolating cluster)
        components = list(nx.connected_components(self.oxygen_network))
        if not components:
            return None
        
        largest_component = max(components, key=len)
        percolating_network = self.oxygen_network.subgraph(largest_component)
        
        pathways = {
            'component_size': len(largest_component),
            'fraction_of_total': len(largest_component) / len(self.o_indices)
        }
        
        # Find paths across the system
        if source is None or target is None:
            # Find nodes at opposite ends of the cell
            positions = np.array([self.atoms.positions[i] for i in largest_component])
            
            # Find extremes along each axis
            for axis, axis_name in enumerate(['x', 'y', 'z']):
                min_idx = largest_component[np.argmin(positions[:, axis])]
                max_idx = largest_component[np.argmax(positions[:, axis])]
                
                try:
                    path = nx.shortest_path(percolating_network, min_idx, max_idx)
                    path_length = nx.shortest_path_length(percolating_network, min_idx, max_idx)
                    
                    pathways[f'path_{axis_name}'] = {
                        'nodes': path,
                        'length': path_length,
                        'exists': True
                    }
                except nx.NetworkXNoPath:
                    pathways[f'path_{axis_name}'] = {
                        'nodes': [],
                        'length': np.inf,
                        'exists': False
                    }
        
        return pathways

def visualize_network(analysis, output_dir, frame=0, temperature=None):
    """Create network visualizations"""
    
    fig = plt.figure(figsize=(15, 10))
    
    # 3D visualization of oxygen network
    ax1 = fig.add_subplot(221, projection='3d')
    
    G = analysis.oxygen_network
    positions = analysis.atoms.positions
    
    # Draw oxygen network
    for edge in G.edges():
        o1_pos = positions[edge[0]]
        o2_pos = positions[edge[1]]
        ax1.plot([o1_pos[0], o2_pos[0]], 
                [o1_pos[1], o2_pos[1]], 
                [o1_pos[2], o2_pos[2]], 'b-', alpha=0.6)
    
    # Draw oxygen atoms
    o_positions = positions[analysis.o_indices]
    ax1.scatter(o_positions[:, 0], o_positions[:, 1], o_positions[:, 2], 
               c='red', s=100, alpha=0.8, label='Oxygen')
    
    ax1.set_xlabel('X (Å)')
    ax1.set_ylabel('Y (Å)')
    ax1.set_zlabel('Z (Å)')
    ax1.set_title('Oxygen Network')
    ax1.legend()
    
    # 2D projection
    ax2 = fig.add_subplot(222)
    
    # Project onto xy plane
    pos_2d = {node: (positions[node][0], positions[node][1]) for node in G.nodes()}
    
    # Color by component
    components = list(nx.connected_components(G))
    colors = plt.cm.Set3(np.linspace(0, 1, len(components)))
    
    for i, component in enumerate(components):
        subgraph = G.subgraph(component)
        nx.draw_networkx_nodes(subgraph, pos_2d, node_color=[colors[i]], 
                             node_size=300, ax=ax2)
        nx.draw_networkx_edges(subgraph, pos_2d, alpha=0.5, ax=ax2)
    
    ax2.set_title('Network Components (XY projection)')
    ax2.axis('equal')
    
    # Connectivity statistics
    ax3 = fig.add_subplot(223)
    ax3.axis('off')
    
    connectivity = analysis.analyze_connectivity()
    stats_text = "Network Connectivity\n"
    stats_text += "=" * 25 + "\n"
    stats_text += f"Nodes: {connectivity['n_nodes']}\n"
    stats_text += f"Edges: {connectivity['n_edges']}\n"
    stats_text += f"Density: {connectivity['density']:.3f}\n"
    stats_text += f"Avg degree: {connectivity['average_degree']:.2f}\n"
    stats_text += f"Clustering: {connectivity['clustering_coefficient']:.3f}\n"
    stats_text += f"Components: {connectivity['n_components']}\n"
    stats_text += f"Largest component: {connectivity['largest_component_size']}\n"
    stats_text += f"Percolating: {connectivity['is_percolating']}"
    
    ax3.text(0.1, 0.9, stats_text, transform=ax3.transAxes, 
            fontsize=12, verticalalignment='top', fontfamily='monospace')
    
    # Proton distribution
    ax4 = fig.add_subplot(224)
    
    proton_stats = analysis.analyze_proton_sites()
    coord_dist = proton_stats['coordination_distribution']
    
    coords = sorted(coord_dist.keys())
    counts = [coord_dist[c] for c in coords]
    
    ax4.bar(coords, counts, color='steelblue', edgecolor='black')
    ax4.set_xlabel('O-H Coordination Number')
    ax4.set_ylabel('Number of Oxygens')
    ax4.set_title('O-H Coordination Distribution')
    ax4.set_xticks(coords)
    
    temp_str = f' at {temperature}K' if temperature else ''
    fig.suptitle(f'MACE Percolation Network Analysis - Frame {frame}{temp_str}', fontsize=16)
    plt.tight_layout()
    
    # Save plot
    plot_file = os.path.join(output_dir, f'percolation_network_frame{frame}{f"_{temperature}K" if temperature else ""}.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()

def save_percolation_results(analysis, connectivity, proton_stats, pathways, 
                           output_dir, frame=0, temperature=None):
    """Save percolation analysis results"""
    
    filename = f'percolation_analysis_frame{frame}{f"_{temperature}K" if temperature else ""}.txt'
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w') as f:
        f.write("MACE Percolation Network Analysis\n")
        f.write("=" * 50 + "\n\n")
        
        if temperature:
            f.write(f"Temperature: {temperature} K\n")
        f.write(f"Frame: {frame}\n\n")
        
        f.write("Network Connectivity:\n")
        f.write(f"  Number of O atoms: {connectivity['n_nodes']}\n")
        f.write(f"  Number of O-O bonds: {connectivity['n_edges']}\n")
        f.write(f"  Network density: {connectivity['density']:.4f}\n")
        f.write(f"  Average degree: {connectivity['average_degree']:.2f}\n")
        f.write(f"  Clustering coefficient: {connectivity['clustering_coefficient']:.4f}\n")
        f.write(f"  Number of components: {connectivity['n_components']}\n")
        f.write(f"  Largest component size: {connectivity['largest_component_size']}\n")
        f.write(f"  Is percolating: {connectivity['is_percolating']}\n")
        
        if connectivity['is_percolating']:
            f.write(f"  Network diameter: {connectivity['diameter']}\n")
            f.write(f"  Avg shortest path: {connectivity['avg_shortest_path']:.2f}\n")
        
        f.write(f"\nComponent size distribution:\n")
        for i, size in enumerate(sorted(connectivity['component_sizes'], reverse=True)):
            f.write(f"  Component {i+1}: {size} atoms\n")
        
        f.write(f"\nProton Distribution:\n")
        f.write(f"  Number of H atoms: {proton_stats['n_protons']}\n")
        f.write(f"  H/O ratio: {proton_stats['proton_oxygen_ratio']:.3f}\n")
        f.write(f"  Total O-H bonds: {proton_stats['oh_bonds']}\n")
        f.write(f"  Coordinated O atoms: {proton_stats['coordinated_oxygens']}\n")
        f.write(f"  Uncoordinated O atoms: {proton_stats['uncoordinated_oxygens']}\n")
        f.write(f"  Avg O-H coordination: {proton_stats['avg_oh_coordination']:.2f}\n")
        
        f.write(f"\nO-H Coordination distribution:\n")
        for coord in sorted(proton_stats['coordination_distribution'].keys()):
            count = proton_stats['coordination_distribution'][coord]
            f.write(f"  {coord} H atoms: {count} oxygens\n")
        
        if pathways:
            f.write(f"\nPercolation Pathways:\n")
            f.write(f"  Percolating cluster size: {pathways['component_size']}\n")
            f.write(f"  Fraction of total O atoms: {pathways['fraction_of_total']:.3f}\n")
            
            for axis in ['x', 'y', 'z']:
                path_key = f'path_{axis}'
                if path_key in pathways:
                    path = pathways[path_key]
                    f.write(f"\n  Path along {axis}-axis:\n")
                    f.write(f"    Exists: {path['exists']}\n")
                    if path['exists']:
                        f.write(f"    Length: {path['length']} hops\n")
                        f.write(f"    Nodes: {' -> '.join(map(str, path['nodes'][:5]))}")
                        if len(path['nodes']) > 5:
                            f.write(f" ... -> {path['nodes'][-1]}")
                        f.write("\n")

def analyze_trajectory_percolation(trajectory_file, oo_cutoff, oh_cutoff, output_dir, temperature=None):
    """Analyze percolation evolution over trajectory"""
    
    # Load trajectory
    trajectory = read(trajectory_file, index=':')
    if not isinstance(trajectory, list):
        trajectory = [trajectory]
    
    n_frames = len(trajectory)
    print(f"Analyzing percolation for {n_frames} frames...")
    
    # Track percolation metrics over time
    percolation_evolution = {
        'is_percolating': [],
        'largest_component_fraction': [],
        'n_components': [],
        'avg_degree': [],
        'clustering': []
    }
    
    for i, atoms in enumerate(trajectory):
        if i % 100 == 0:
            print(f"  Frame {i}/{n_frames}")
        
        analysis = PercolationAnalysis(atoms, oo_cutoff, oh_cutoff)
        connectivity = analysis.analyze_connectivity()
        
        percolation_evolution['is_percolating'].append(connectivity['is_percolating'])
        percolation_evolution['largest_component_fraction'].append(
            connectivity['largest_component_size'] / connectivity['n_nodes']
        )
        percolation_evolution['n_components'].append(connectivity['n_components'])
        percolation_evolution['avg_degree'].append(connectivity['average_degree'])
        percolation_evolution['clustering'].append(connectivity['clustering_coefficient'])
    
    # Plot evolution
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    frames = np.arange(n_frames)
    
    # Percolation state
    ax = axes[0, 0]
    ax.plot(frames, percolation_evolution['is_percolating'], 'b-', linewidth=2)
    ax.set_xlabel('Frame')
    ax.set_ylabel('Is Percolating')
    ax.set_title('Percolation State')
    ax.set_ylim(-0.1, 1.1)
    
    # Largest component fraction
    ax = axes[0, 1]
    ax.plot(frames, percolation_evolution['largest_component_fraction'], 'g-', linewidth=2)
    ax.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='50% threshold')
    ax.set_xlabel('Frame')
    ax.set_ylabel('Largest Component Fraction')
    ax.set_title('Largest Component Size')
    ax.legend()
    
    # Number of components
    ax = axes[1, 0]
    ax.plot(frames, percolation_evolution['n_components'], 'r-', linewidth=2)
    ax.set_xlabel('Frame')
    ax.set_ylabel('Number of Components')
    ax.set_title('Network Fragmentation')
    
    # Average degree
    ax = axes[1, 1]
    ax.plot(frames, percolation_evolution['avg_degree'], 'm-', linewidth=2)
    ax.set_xlabel('Frame')
    ax.set_ylabel('Average Degree')
    ax.set_title('Network Connectivity')
    
    temp_str = f' at {temperature}K' if temperature else ''
    plt.suptitle(f'MACE Percolation Evolution{temp_str}', fontsize=16)
    plt.tight_layout()
    
    # Save plot
    plot_file = os.path.join(output_dir, f'percolation_evolution{f"_{temperature}K" if temperature else ""}.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    return percolation_evolution

def main():
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"MACE Percolation Network Analysis")
    print(f"Trajectory: {args.trajectory}")
    print(f"O-O cutoff: {args.oo_cutoff} Å")
    print(f"O-H cutoff: {args.oh_cutoff} Å")
    
    if args.analyze_all:
        # Analyze evolution over trajectory
        evolution = analyze_trajectory_percolation(
            args.trajectory, args.oo_cutoff, args.oh_cutoff, 
            args.output_dir, args.temperature
        )
        
        # Summary statistics
        percolating_frames = sum(evolution['is_percolating'])
        print(f"\nPercolation Statistics:")
        print(f"  Percolating frames: {percolating_frames}/{len(evolution['is_percolating'])} "
              f"({100*percolating_frames/len(evolution['is_percolating']):.1f}%)")
        print(f"  Avg largest component: {np.mean(evolution['largest_component_fraction']):.3f}")
        print(f"  Avg components: {np.mean(evolution['n_components']):.1f}")
    else:
        # Analyze single frame
        atoms = read(args.trajectory, index=args.frame)
        
        # Perform analysis
        analysis = PercolationAnalysis(atoms, args.oo_cutoff, args.oh_cutoff)
        
        print("\nBuilding networks...")
        analysis.build_oxygen_network()
        analysis.build_proton_network()
        
        print("Analyzing connectivity...")
        connectivity = analysis.analyze_connectivity()
        
        print("Analyzing proton sites...")
        proton_stats = analysis.analyze_proton_sites()
        
        print("Finding percolation pathways...")
        pathways = analysis.find_percolation_pathways()
        
        # Print summary
        print(f"\nNetwork Statistics:")
        print(f"  O-O network: {connectivity['n_edges']} bonds between {connectivity['n_nodes']} atoms")
        print(f"  Components: {connectivity['n_components']}")
        print(f"  Percolating: {connectivity['is_percolating']}")
        print(f"  O-H bonds: {proton_stats['oh_bonds']}")
        
        # Create visualizations
        if args.visualize:
            print("\nCreating visualizations...")
            visualize_network(analysis, args.output_dir, args.frame, args.temperature)
        
        # Save results
        save_percolation_results(analysis, connectivity, proton_stats, pathways,
                               args.output_dir, args.frame, args.temperature)
    
    print(f"\nResults saved to {args.output_dir}/")

if __name__ == '__main__':
    main()
