#!/usr/bin/env python3
"""
MACE Microscopic Transport Analysis
Analyzes proton hopping events in MD trajectories
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict
from scipy.spatial.distance import cdist
from scipy.constants import Boltzmann, electron_volt
from scipy.signal import savgol_filter
from scipy.spatial import KDTree
import networkx as nx
from sklearn.cluster import DBSCAN

from ase import Atoms
from ase.io import read
from ase.geometry.analysis import Analysis

# Import MDAnalysis for trajectory processing
try:
    import MDAnalysis as mda
    from MDAnalysis.analysis.base import AnalysisBase
except ImportError:
    print("MDAnalysis not found. Install with: pip install MDAnalysis")
    sys.exit(1)

# Import tqdm for progress bars
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    print("tqdm not found. Progress bars disabled.")

# Configuration
OH_CUTOFF = 1.3  # Å, cutoff for O-H bond
MIN_HOP_DISTANCE = 1.5  # Å, minimum distance for hop detection
MAX_HOP_DISTANCE = 4.0  # Å, maximum reasonable hop distance
MIN_HOP_FRAMES = 10  # Minimum frames between hops
OO_CUTOFF = 3.5  # Å, cutoff for O-O distance in hop analysis
SMOOTH_WINDOW = 5  # Frames for trajectory smoothing
SMOOTH_POLY_ORDER = 3  # Polynomial order for Savitzky-Golay filter
MIN_RESIDENCE_TIME = 5  # Minimum frames to consider stable bonding
CLUSTER_EPS = 0.5  # DBSCAN clustering epsilon for hop detection


def parse_args():
    parser = argparse.ArgumentParser(description='MACE microscopic transport analysis')
    parser.add_argument('trajectory', help='Path to trajectory file')
    parser.add_argument('--temperature', type=int, required=True, help='Temperature in K')
    parser.add_argument('--timestep', type=float, default=0.5, help='MD timestep in fs')
    parser.add_argument('--save-interval', type=int, default=10, help='Trajectory save interval')
    parser.add_argument('--output-dir', default='microscopic_analysis', help='Output directory')
    parser.add_argument('--proton-indices', nargs='+', type=int, help='Indices of protons to track')
    parser.add_argument('--start-frame', type=int, default=0, help='Starting frame')
    parser.add_argument('--end-frame', type=int, default=None, help='Ending frame')
    parser.add_argument('--save-hop-trajectory', action='store_true', help='Save hop trajectory')
    parser.add_argument('--smooth-trajectory', action='store_true', help='Apply trajectory smoothing')
    parser.add_argument('--analyze-network', action='store_true', help='Analyze percolation network')
    parser.add_argument('--detect-concerted', action='store_true', help='Detect concerted hopping')
    parser.add_argument('--verbose', action='store_true', help='Verbose output')
    return parser.parse_args()


class ProtonTransportAnalysis:
    """Analyze proton transport mechanisms in MD trajectories"""
    
    def __init__(self, trajectory_file, temperature, timestep_fs=0.5, save_interval=10):
        """
        Initialize analysis
        
        Parameters:
        -----------
        trajectory_file : str
            Path to trajectory file
        temperature : int
            Temperature in K
        timestep_fs : float
            MD timestep in femtoseconds
        save_interval : int
            Frames saved per timestep
        """
        self.trajectory_file = trajectory_file
        self.temperature = temperature
        self.timestep_ps = timestep_fs * save_interval * 0.001  # Convert to ps
        
        # Load trajectory
        self.trajectory = read(trajectory_file, index=':')
        self.n_frames = len(self.trajectory)
        self.atoms = self.trajectory[0]
        
        # Get atom types
        self.symbols = np.array(self.atoms.get_chemical_symbols())
        self.h_indices = np.where(self.symbols == 'H')[0]
        self.o_indices = np.where(self.symbols == 'O')[0]
        
        print(f"Loaded trajectory with {self.n_frames} frames")
        print(f"Found {len(self.h_indices)} H atoms and {len(self.o_indices)} O atoms")
        print(f"Frame interval: {self.timestep_ps} ps")
        
        # Additional attributes for network analysis
        self.oxygen_network = None
        self.proton_trajectories = {}
        
    def smooth_trajectory(self, positions, window=SMOOTH_WINDOW, polyorder=SMOOTH_POLY_ORDER):
        """Apply Savitzky-Golay filter to smooth trajectory"""
        if len(positions) < window:
            return positions
            
        smoothed = np.zeros_like(positions)
        for i in range(3):  # x, y, z
            smoothed[:, i] = savgol_filter(positions[:, i], window, polyorder, mode='nearest')
        return smoothed
        
    def find_proton_hops(self, proton_indices=None, start_frame=0, end_frame=None, 
                        smooth=False, verbose=False):
        """
        Detect proton hopping events
        
        Returns:
        --------
        hop_events : list
            List of hop events with format:
            (frame, time_ps, proton_idx, from_O_idx, to_O_idx, distance)
        """
        if proton_indices is None:
            proton_indices = self.h_indices
        
        if end_frame is None:
            end_frame = self.n_frames
            
        hop_events = []
        proton_oxygen_bonds = {}  # Track which O each proton is bonded to
        
        # Initialize bonds in first frame
        frame = self.trajectory[start_frame]
        for h_idx in proton_indices:
            o_idx = self._find_closest_oxygen(frame, h_idx)
            if o_idx is not None:
                proton_oxygen_bonds[h_idx] = o_idx
        
        # Collect proton trajectories for smoothing if requested
        if smooth:
            print("Collecting trajectories for smoothing...")
            trajectories = {h_idx: [] for h_idx in proton_indices}
            for frame_idx in range(start_frame, end_frame):
                frame = self.trajectory[frame_idx]
                for h_idx in proton_indices:
                    trajectories[h_idx].append(frame.positions[h_idx])
            
            # Smooth trajectories
            for h_idx in proton_indices:
                traj = np.array(trajectories[h_idx])
                smoothed = self.smooth_trajectory(traj)
                self.proton_trajectories[h_idx] = smoothed
        
        # Scan trajectory for hops
        last_hop_frame = {h_idx: -MIN_HOP_FRAMES for h_idx in proton_indices}
        
        # Use progress bar if available
        iterator = range(start_frame + 1, end_frame)
        if HAS_TQDM:
            iterator = tqdm(iterator, desc="Finding hops")
        
        for frame_idx in iterator:
            frame = self.trajectory[frame_idx]
            time_ps = frame_idx * self.timestep_ps
            
            for h_idx in proton_indices:
                # Get proton position (smoothed or original)
                if smooth and h_idx in self.proton_trajectories:
                    h_pos = self.proton_trajectories[h_idx][frame_idx - start_frame]
                else:
                    h_pos = frame.positions[h_idx]
                
                # Find current closest oxygen
                current_o_idx = self._find_closest_oxygen_position(frame, h_pos)
                
                if current_o_idx is None:
                    continue
                    
                # Check if proton has hopped
                if h_idx in proton_oxygen_bonds:
                    previous_o_idx = proton_oxygen_bonds[h_idx]
                    
                    # Check if oxygen changed and minimum frames elapsed
                    if (current_o_idx != previous_o_idx and 
                        frame_idx - last_hop_frame[h_idx] >= MIN_HOP_FRAMES):
                        
                        # Calculate hop distance
                        pos_h = frame.positions[h_idx]
                        pos_o_prev = frame.positions[previous_o_idx]
                        pos_o_curr = frame.positions[current_o_idx]
                        
                        # Apply PBC
                        cell = frame.get_cell()
                        hop_distance = self._minimum_distance(pos_o_prev, pos_o_curr, cell)
                        
                        # Filter reasonable hops
                        if MIN_HOP_DISTANCE < hop_distance < MAX_HOP_DISTANCE:
                            # Get O-O distance
                            oo_distance = hop_distance
                            
                            # Calculate O-H-O angle
                            angle = self._calculate_angle(pos_o_prev, pos_h, pos_o_curr, cell)
                            
                            hop_events.append({
                                'frame': frame_idx,
                                'time_ps': time_ps,
                                'proton': h_idx,
                                'from_O': previous_o_idx,
                                'to_O': current_o_idx,
                                'distance': hop_distance,
                                'oo_distance': oo_distance,
                                'angle': angle
                            })
                            
                            last_hop_frame[h_idx] = frame_idx
                            
                            if verbose:
                                print(f"Hop detected: Frame {frame_idx}, H{h_idx}: "
                                      f"O{previous_o_idx} -> O{current_o_idx}, "
                                      f"distance={hop_distance:.2f} Å, angle={angle:.1f}°")
                
                # Update current bond
                proton_oxygen_bonds[h_idx] = current_o_idx
        
        return hop_events
    
    def detect_concerted_hops(self, hop_events, time_window=5.0):
        """Detect concerted (correlated) hopping events"""
        if not hop_events:
            return []
            
        # Convert to DataFrame for easier manipulation
        df = pd.DataFrame(hop_events)
        
        concerted_groups = []
        used_indices = set()
        
        for i, hop1 in df.iterrows():
            if i in used_indices:
                continue
                
            group = [i]
            
            # Find hops within time window
            time_mask = (np.abs(df['time_ps'] - hop1['time_ps']) < time_window) & (df.index != i)
            nearby_hops = df[time_mask]
            
            for j, hop2 in nearby_hops.iterrows():
                if j not in used_indices:
                    # Check if hops are spatially connected
                    if (hop1['to_O'] == hop2['from_O'] or 
                        hop1['from_O'] == hop2['to_O'] or
                        hop1['to_O'] == hop2['to_O']):
                        group.append(j)
                        used_indices.add(j)
            
            if len(group) > 1:
                used_indices.add(i)
                concerted_groups.append(group)
                
        return concerted_groups
    
    def _find_closest_oxygen(self, frame, h_idx):
        """Find the closest oxygen to a hydrogen atom"""
        h_pos = frame.positions[h_idx]
        return self._find_closest_oxygen_position(frame, h_pos)
    
    def _find_closest_oxygen_position(self, frame, h_pos):
        """Find the closest oxygen to a position"""
        o_positions = frame.positions[self.o_indices]
        
        # Calculate distances with PBC
        cell = frame.get_cell()
        distances = []
        for o_pos in o_positions:
            dist = self._minimum_distance(h_pos, o_pos, cell)
            distances.append(dist)
        
        distances = np.array(distances)
        
        # Find closest O within cutoff
        min_idx = np.argmin(distances)
        if distances[min_idx] < OH_CUTOFF:
            return self.o_indices[min_idx]
        return None
    
    def _minimum_distance(self, pos1, pos2, cell):
        """Calculate minimum distance considering PBC"""
        delta = pos2 - pos1
        # Apply minimum image convention
        for i in range(3):
            if cell[i, i] > 0:
                delta[i] = delta[i] - cell[i, i] * np.round(delta[i] / cell[i, i])
        return np.linalg.norm(delta)
    
    def _calculate_angle(self, pos1, pos2, pos3, cell):
        """Calculate angle between three atoms with PBC"""
        # Vector from pos2 to pos1
        v1 = pos1 - pos2
        # Vector from pos2 to pos3
        v2 = pos3 - pos2
        
        # Apply minimum image convention
        for i in range(3):
            if cell[i, i] > 0:
                v1[i] = v1[i] - cell[i, i] * np.round(v1[i] / cell[i, i])
                v2[i] = v2[i] - cell[i, i] * np.round(v2[i] / cell[i, i])
        
        # Calculate angle
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        cos_angle = np.clip(cos_angle, -1, 1)
        angle = np.degrees(np.arccos(cos_angle))
        
        return angle
    
    def build_oxygen_network(self, frame_idx=0, cutoff=OO_CUTOFF):
        """Build oxygen connectivity network"""
        frame = self.trajectory[frame_idx]
        o_positions = frame.positions[self.o_indices]
        
        # Create graph
        G = nx.Graph()
        
        # Add oxygen nodes
        for i, o_idx in enumerate(self.o_indices):
            G.add_node(o_idx, pos=o_positions[i])
        
        # Add edges based on distance
        cell = frame.get_cell()
        for i, o1_idx in enumerate(self.o_indices):
            for j, o2_idx in enumerate(self.o_indices[i+1:], i+1):
                dist = self._minimum_distance(o_positions[i], o_positions[j], cell)
                if dist < cutoff:
                    G.add_edge(o1_idx, o2_idx, weight=dist)
        
        self.oxygen_network = G
        return G
    
    def analyze_percolation(self):
        """Analyze percolation properties of oxygen network"""
        if self.oxygen_network is None:
            self.build_oxygen_network()
        
        G = self.oxygen_network
        
        # Find connected components
        components = list(nx.connected_components(G))
        
        # Calculate percolation metrics
        percolation_info = {
            'n_components': len(components),
            'largest_component_size': len(max(components, key=len)) if components else 0,
            'is_percolating': len(max(components, key=len)) == len(G.nodes()) if components else False,
            'average_degree': sum(dict(G.degree()).values()) / len(G.nodes()) if G.nodes() else 0,
            'clustering_coefficient': nx.average_clustering(G)
        }
        
        return percolation_info
    
    def analyze_hop_pathways(self, hop_events):
        """Analyze proton transport pathways"""
        if not hop_events:
            return None
            
        # Build hop network
        hop_graph = nx.DiGraph()
        
        # Add edges for each hop
        for hop in hop_events:
            from_o = hop['from_O']
            to_o = hop['to_O']
            
            if hop_graph.has_edge(from_o, to_o):
                hop_graph[from_o][to_o]['weight'] += 1
            else:
                hop_graph.add_edge(from_o, to_o, weight=1)
        
        # Analyze pathways
        pathway_stats = {
            'n_sites_visited': len(hop_graph.nodes()),
            'n_unique_transitions': len(hop_graph.edges()),
            'most_common_transition': None,
            'transition_frequencies': {}
        }
        
        # Find most common transition
        if hop_graph.edges():
            edge_weights = [(e, hop_graph[e[0]][e[1]]['weight']) for e in hop_graph.edges()]
            edge_weights.sort(key=lambda x: x[1], reverse=True)
            pathway_stats['most_common_transition'] = edge_weights[0]
            pathway_stats['transition_frequencies'] = dict(edge_weights)
        
        return hop_graph, pathway_stats
    
    def analyze_hop_statistics(self, hop_events, concerted_groups=None):
        """Analyze hop statistics"""
        if not hop_events:
            return None
            
        # Convert to DataFrame for easier analysis
        df = pd.DataFrame(hop_events)
        
        # Calculate rates
        total_time_ps = (self.n_frames - 1) * self.timestep_ps
        n_protons = len(np.unique(df['proton']))
        
        stats = {
            'n_hops': len(hop_events),
            'n_protons': n_protons,
            'total_time_ps': total_time_ps,
            'hop_rate': len(hop_events) / (total_time_ps * n_protons) if n_protons > 0 else 0,
            'mean_distance': df['distance'].mean(),
            'std_distance': df['distance'].std(),
            'mean_angle': df['angle'].mean(),
            'std_angle': df['angle'].std(),
            'temperature': self.temperature
        }
        
        # Calculate waiting times
        waiting_times = []
        for proton in df['proton'].unique():
            proton_hops = df[df['proton'] == proton].sort_values('time_ps')
            if len(proton_hops) > 1:
                times = proton_hops['time_ps'].values
                waiting_times.extend(np.diff(times))
        
        if waiting_times:
            stats['mean_waiting_time'] = np.mean(waiting_times)
            stats['std_waiting_time'] = np.std(waiting_times)
        else:
            stats['mean_waiting_time'] = total_time_ps
            stats['std_waiting_time'] = 0
        
        # Add concerted hop statistics if provided
        if concerted_groups is not None:
            stats['n_concerted_events'] = len(concerted_groups)
            stats['fraction_concerted'] = sum(len(g) for g in concerted_groups) / len(hop_events) if hop_events else 0
            
        return stats
    
    def plot_analysis(self, hop_events, output_dir, hop_graph=None, percolation_info=None):
        """Create analysis plots"""
        if not hop_events:
            print("No hop events to plot")
            return
            
        df = pd.DataFrame(hop_events)
        
        # Create figure with subplots
        fig, axes = plt.subplots(3, 2, figsize=(15, 12))
        
        # 1. Hop distance distribution
        ax = axes[0, 0]
        ax.hist(df['distance'], bins=30, alpha=0.7, color='blue', edgecolor='black')
        ax.set_xlabel('Hop Distance (Å)')
        ax.set_ylabel('Count')
        ax.set_title('Proton Hop Distance Distribution')
        ax.axvline(df['distance'].mean(), color='red', linestyle='--', 
                  label=f'Mean: {df["distance"].mean():.2f} Å')
        ax.legend()
        
        # 2. O-H-O angle distribution
        ax = axes[0, 1]
        ax.hist(df['angle'], bins=30, alpha=0.7, color='green', edgecolor='black')
        ax.set_xlabel('O-H-O Angle (degrees)')
        ax.set_ylabel('Count')
        ax.set_title('O-H-O Angle Distribution')
        ax.axvline(df['angle'].mean(), color='red', linestyle='--',
                  label=f'Mean: {df["angle"].mean():.1f}°')
        ax.legend()
        
        # 3. Hop timeline
        ax = axes[1, 0]
        for proton in df['proton'].unique():
            proton_hops = df[df['proton'] == proton]
            ax.scatter(proton_hops['time_ps'], [proton] * len(proton_hops), 
                      label=f'H{proton}', s=50)
        ax.set_xlabel('Time (ps)')
        ax.set_ylabel('Proton Index')
        ax.set_title('Proton Hop Timeline')
        ax.grid(True, alpha=0.3)
        
        # 4. Hop frequency over time
        ax = axes[1, 1]
        time_bins = np.linspace(0, df['time_ps'].max(), 20)
        hop_counts, _ = np.histogram(df['time_ps'], bins=time_bins)
        bin_centers = (time_bins[:-1] + time_bins[1:]) / 2
        bin_width = time_bins[1] - time_bins[0]
        hop_rate = hop_counts / (bin_width * len(df['proton'].unique()))
        
        ax.bar(bin_centers, hop_rate, width=bin_width*0.8, alpha=0.7, 
               color='orange', edgecolor='black')
        ax.set_xlabel('Time (ps)')
        ax.set_ylabel('Hop Rate (hops/ps/proton)')
        ax.set_title('Hop Rate vs Time')
        
        # 5. Waiting time distribution
        ax = axes[2, 0]
        waiting_times = []
        for proton in df['proton'].unique():
            proton_hops = df[df['proton'] == proton].sort_values('time_ps')
            if len(proton_hops) > 1:
                times = proton_hops['time_ps'].values
                waiting_times.extend(np.diff(times))
        
        if waiting_times:
            ax.hist(waiting_times, bins=30, alpha=0.7, color='purple', edgecolor='black')
            ax.set_xlabel('Waiting Time (ps)')
            ax.set_ylabel('Count')
            ax.set_title('Waiting Time Distribution')
            ax.set_yscale('log')
        
        # 6. Network visualization or percolation info
        ax = axes[2, 1]
        if hop_graph is not None and len(hop_graph.nodes()) > 0:
            # Simple network visualization
            pos = nx.spring_layout(hop_graph)
            nx.draw(hop_graph, pos, ax=ax, with_labels=True, node_color='lightblue',
                   node_size=500, font_size=8, arrows=True)
            ax.set_title('Hop Network')
        elif percolation_info is not None:
            # Display percolation statistics
            ax.text(0.1, 0.9, f"Number of components: {percolation_info['n_components']}", 
                   transform=ax.transAxes, fontsize=12)
            ax.text(0.1, 0.8, f"Largest component: {percolation_info['largest_component_size']} atoms",
                   transform=ax.transAxes, fontsize=12)
            ax.text(0.1, 0.7, f"Percolating: {percolation_info['is_percolating']}",
                   transform=ax.transAxes, fontsize=12)
            ax.text(0.1, 0.6, f"Average degree: {percolation_info['average_degree']:.2f}",
                   transform=ax.transAxes, fontsize=12)
            ax.text(0.1, 0.5, f"Clustering coefficient: {percolation_info['clustering_coefficient']:.3f}",
                   transform=ax.transAxes, fontsize=12)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            ax.set_title('Percolation Properties')
        else:
            ax.axis('off')
        
        plt.suptitle(f'MACE Proton Transport Analysis - {self.temperature}K', fontsize=16)
        plt.tight_layout()
        
        # Save plot
        plot_file = os.path.join(output_dir, f'hop_analysis_{self.temperature}K.png')
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
    def save_hop_trajectory(self, hop_events, output_dir):
        """Save trajectory with hop events marked"""
        if not hop_events:
            return
            
        # Create output file
        output_file = os.path.join(output_dir, f'hop_trajectory_{self.temperature}K.xyz')
        
        with open(output_file, 'w') as f:
            hop_dict = defaultdict(list)
            for event in hop_events:
                hop_dict[event['frame']].append(event)
            
            for frame_idx, frame in enumerate(self.trajectory):
                # Write frame header
                n_atoms = len(frame)
                
                # Add hop info to comment
                comment = f"Frame {frame_idx}, t={frame_idx*self.timestep_ps:.2f} ps"
                if frame_idx in hop_dict:
                    for hop in hop_dict[frame_idx]:
                        comment += f" | HOP: H{hop['proton']} O{hop['from_O']}->O{hop['to_O']}"
                
                f.write(f"{n_atoms}\n{comment}\n")
                
                # Write atoms
                for i, (symbol, pos) in enumerate(zip(frame.get_chemical_symbols(), 
                                                     frame.positions)):
                    # Mark hopping protons
                    if frame_idx in hop_dict:
                        for hop in hop_dict[frame_idx]:
                            if i == hop['proton']:
                                symbol = f"{symbol}*"  # Mark hopping proton
                    
                    f.write(f"{symbol} {pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}\n")


def save_analysis_results(stats, hop_events, output_dir, temperature, 
                         pathway_stats=None, percolation_info=None, concerted_groups=None):
    """Save analysis results to files"""
    
    # Save statistics
    stats_file = os.path.join(output_dir, f'hop_statistics_{temperature}K.txt')
    with open(stats_file, 'w') as f:
        f.write(f"MACE Microscopic Transport Analysis Summary\n")
        f.write(f"Temperature: {temperature} K\n")
        f.write(f"Total simulation time: {stats['total_time_ps']:.2f} ps\n")
        f.write(f"Number of protons: {stats['n_protons']}\n")
        f.write(f"\nHop Statistics:\n")
        f.write(f"  Total hops: {stats['n_hops']}\n")
        f.write(f"  Hop rate: {stats['hop_rate']:.4f} hops/ps/proton\n")
        f.write(f"  Mean hop distance: {stats['mean_distance']:.3f} ± {stats['std_distance']:.3f} Å\n")
        f.write(f"  Mean O-H-O angle: {stats['mean_angle']:.1f} ± {stats['std_angle']:.1f}°\n")
        if 'mean_waiting_time' in stats:
            f.write(f"  Mean waiting time: {stats['mean_waiting_time']:.3f} ps\n")
        
        # Add concerted hop info
        if 'n_concerted_events' in stats:
            f.write(f"\nConcerted Hopping:\n")
            f.write(f"  Number of concerted events: {stats['n_concerted_events']}\n")
            f.write(f"  Fraction of concerted hops: {stats['fraction_concerted']:.2%}\n")
        
        # Add pathway statistics
        if pathway_stats:
            f.write(f"\nPathway Analysis:\n")
            f.write(f"  Number of sites visited: {pathway_stats['n_sites_visited']}\n")
            f.write(f"  Number of unique transitions: {pathway_stats['n_unique_transitions']}\n")
            if pathway_stats['most_common_transition']:
                trans, count = pathway_stats['most_common_transition']
                f.write(f"  Most common transition: O{trans[0]} -> O{trans[1]} ({count} times)\n")
        
        # Add percolation info
        if percolation_info:
            f.write(f"\nPercolation Analysis:\n")
            f.write(f"  Number of components: {percolation_info['n_components']}\n")
            f.write(f"  Largest component size: {percolation_info['largest_component_size']}\n")
            f.write(f"  Is percolating: {percolation_info['is_percolating']}\n")
            f.write(f"  Average degree: {percolation_info['average_degree']:.2f}\n")
            f.write(f"  Clustering coefficient: {percolation_info['clustering_coefficient']:.3f}\n")
    
    # Save detailed hop events
    events_file = os.path.join(output_dir, f'hop_events_{temperature}K.csv')
    df = pd.DataFrame(hop_events)
    df.to_csv(events_file, index=False)
    
    # Save concerted groups if available
    if concerted_groups:
        concerted_file = os.path.join(output_dir, f'concerted_hops_{temperature}K.txt')
        with open(concerted_file, 'w') as f:
            f.write("Concerted Hopping Events\n")
            f.write("=" * 50 + "\n\n")
            for i, group in enumerate(concerted_groups):
                f.write(f"Group {i+1}:\n")
                for idx in group:
                    hop = hop_events[idx]
                    f.write(f"  - Frame {hop['frame']}: H{hop['proton']} "
                           f"O{hop['from_O']}->O{hop['to_O']} ({hop['distance']:.2f} Å)\n")
                f.write("\n")
    
    print(f"\nResults saved to {output_dir}/")
    print(f"  - Statistics: hop_statistics_{temperature}K.txt")
    print(f"  - Hop events: hop_events_{temperature}K.csv")
    print(f"  - Plots: hop_analysis_{temperature}K.png")
    if concerted_groups:
        print(f"  - Concerted hops: concerted_hops_{temperature}K.txt")


def main():
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"MACE Microscopic Transport Analysis")
    print(f"Temperature: {args.temperature} K")
    print(f"Trajectory: {args.trajectory}")
    
    # Initialize analysis
    analysis = ProtonTransportAnalysis(
        args.trajectory,
        args.temperature,
        args.timestep,
        args.save_interval
    )
    
    # Find proton hops
    print("\nSearching for proton hops...")
    hop_events = analysis.find_proton_hops(
        proton_indices=args.proton_indices,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        smooth=args.smooth_trajectory,
        verbose=args.verbose
    )
    
    print(f"Found {len(hop_events)} hop events")
    
    # Detect concerted hops if requested
    concerted_groups = None
    if args.detect_concerted and hop_events:
        print("\nDetecting concerted hopping events...")
        concerted_groups = analysis.detect_concerted_hops(hop_events)
        print(f"Found {len(concerted_groups)} concerted hopping events")
    
    # Analyze percolation network if requested
    percolation_info = None
    if args.analyze_network:
        print("\nAnalyzing oxygen network...")
        percolation_info = analysis.analyze_percolation()
        print(f"Network has {percolation_info['n_components']} components")
        print(f"Percolating: {percolation_info['is_percolating']}")
    
    # Analyze hop pathways
    hop_graph = None
    pathway_stats = None
    if hop_events:
        print("\nAnalyzing hop pathways...")
        hop_graph, pathway_stats = analysis.analyze_hop_pathways(hop_events)
        print(f"Found {pathway_stats['n_sites_visited']} unique sites visited")
    
    # Analyze statistics
    stats = analysis.analyze_hop_statistics(hop_events, concerted_groups)
    
    if stats:
        print(f"\nHop Statistics:")
        print(f"  Hop rate: {stats['hop_rate']:.4f} hops/ps/proton")
        print(f"  Mean distance: {stats['mean_distance']:.3f} ± {stats['std_distance']:.3f} Å")
        print(f"  Mean angle: {stats['mean_angle']:.1f} ± {stats['std_angle']:.1f}°")
        if 'n_concerted_events' in stats:
            print(f"  Concerted events: {stats['n_concerted_events']}")
    
    # Create plots
    analysis.plot_analysis(hop_events, args.output_dir, hop_graph, percolation_info)
    
    # Save hop trajectory if requested
    if args.save_hop_trajectory:
        print("\nSaving hop trajectory...")
        analysis.save_hop_trajectory(hop_events, args.output_dir)
    
    # Save results
    save_analysis_results(stats, hop_events, args.output_dir, args.temperature,
                         pathway_stats, percolation_info, concerted_groups)
    
    print("\nAnalysis complete!")


if __name__ == '__main__':
    main()
