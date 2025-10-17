#!/usr/bin/env python3
"""
MACE Microscopic Transport Analysis with PBC
Analyzes proton hopping events with proper periodic boundary condition handling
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
import networkx as nx

from ase import Atoms
from ase.io import read
from ase.geometry.analysis import Analysis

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


def parse_args():
    parser = argparse.ArgumentParser(description='MACE microscopic transport analysis with PBC')
    parser.add_argument('trajectory', help='Path to trajectory file')
    parser.add_argument('--temperature', type=int, required=True, help='Temperature in K')
    parser.add_argument('--timestep', type=float, default=0.5, help='MD timestep in fs')
    parser.add_argument('--save-interval', type=int, default=10, help='Trajectory save interval')
    parser.add_argument('--output-dir', default='microscopic_analysis_pbc', help='Output directory')
    parser.add_argument('--proton-indices', nargs='+', type=int, help='Indices of protons to track')
    parser.add_argument('--start-frame', type=int, default=0, help='Starting frame')
    parser.add_argument('--end-frame', type=int, default=None, help='Ending frame')
    parser.add_argument('--save-hop-trajectory', action='store_true', help='Save hop trajectory')
    parser.add_argument('--smooth-trajectory', action='store_true', help='Apply trajectory smoothing')
    parser.add_argument('--analyze-network', action='store_true', help='Analyze percolation network')
    parser.add_argument('--detect-concerted', action='store_true', help='Detect concerted hopping')
    parser.add_argument('--verbose', action='store_true', help='Verbose output')
    return parser.parse_args()


class ProtonTransportAnalysisPBC:
    """Analyze proton transport mechanisms with proper PBC handling"""
    
    def __init__(self, trajectory_file, temperature, timestep_fs=0.5, save_interval=10):
        """
        Initialize analysis with PBC
        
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
        
        # Get cell information
        self.cell = self.atoms.get_cell()
        self.pbc = self.atoms.get_pbc()
        
        print(f"Loaded trajectory with {self.n_frames} frames")
        print(f"Found {len(self.h_indices)} H atoms and {len(self.o_indices)} O atoms")
        print(f"Cell: {self.cell.diagonal()}")
        print(f"PBC: {self.pbc}")
        print(f"Frame interval: {self.timestep_ps} ps")
        
        # Track unwrapped positions for proper displacement calculation
        self.unwrapped_positions = {}
        self.oxygen_network = None
        self.proton_trajectories = {}
        
    def unwrap_trajectory(self, atom_indices=None):
        """Unwrap trajectory to handle PBC correctly"""
        
        if atom_indices is None:
            atom_indices = range(len(self.atoms))
        
        print("Unwrapping trajectory for PBC...")
        
        # Initialize unwrapped positions
        for idx in atom_indices:
            self.unwrapped_positions[idx] = np.zeros((self.n_frames, 3))
            self.unwrapped_positions[idx][0] = self.trajectory[0].positions[idx]
        
        # Unwrap by tracking displacements
        for idx in atom_indices:
            for i in range(1, self.n_frames):
                prev_pos = self.trajectory[i-1].positions[idx]
                curr_pos = self.trajectory[i].positions[idx]
                
                # Calculate displacement
                disp = curr_pos - prev_pos
                
                # Apply minimum image convention
                cell = self.trajectory[i].get_cell()
                for j in range(3):
                    if self.pbc[j] and cell[j, j] > 0:
                        disp[j] -= cell[j, j] * np.round(disp[j] / cell[j, j])
                
                # Update unwrapped position
                self.unwrapped_positions[idx][i] = self.unwrapped_positions[idx][i-1] + disp
        
        print("Trajectory unwrapping complete")
        
    def calculate_mic_distance(self, pos1, pos2, cell):
        """Calculate minimum image distance"""
        delta = pos2 - pos1
        
        # Apply minimum image convention
        for i in range(3):
            if self.pbc[i] and cell[i, i] > 0:
                delta[i] = delta[i] - cell[i, i] * np.round(delta[i] / cell[i, i])
        
        return np.linalg.norm(delta)
    
    def find_proton_hops_pbc(self, proton_indices=None, start_frame=0, end_frame=None, 
                            smooth=False, verbose=False):
        """
        Detect proton hopping events with PBC
        
        Returns:
        --------
        hop_events : list
            List of hop events
        """
        if proton_indices is None:
            proton_indices = self.h_indices
        
        if end_frame is None:
            end_frame = self.n_frames
        
        # Unwrap trajectories for selected atoms
        all_indices = list(proton_indices) + list(self.o_indices)
        self.unwrap_trajectory(all_indices)
        
        hop_events = []
        proton_oxygen_bonds = {}  # Track which O each proton is bonded to
        
        # Initialize bonds in first frame
        frame = self.trajectory[start_frame]
        for h_idx in proton_indices:
            o_idx = self._find_closest_oxygen_pbc(frame, h_idx)
            if o_idx is not None:
                proton_oxygen_bonds[h_idx] = o_idx
        
        # Apply smoothing if requested
        if smooth:
            print("Applying trajectory smoothing...")
            for h_idx in proton_indices:
                positions = self.unwrapped_positions[h_idx][start_frame:end_frame]
                smoothed = self.smooth_trajectory(positions)
                self.proton_trajectories[h_idx] = smoothed
        
        # Scan trajectory for hops
        last_hop_frame = {h_idx: -MIN_HOP_FRAMES for h_idx in proton_indices}
        
        # Use progress bar if available
        iterator = range(start_frame + 1, end_frame)
        if HAS_TQDM:
            iterator = tqdm(iterator, desc="Finding hops with PBC")
        
        for frame_idx in iterator:
            frame = self.trajectory[frame_idx]
            time_ps = frame_idx * self.timestep_ps
            
            for h_idx in proton_indices:
                # Find current closest oxygen
                current_o_idx = self._find_closest_oxygen_pbc(frame, h_idx)
                
                if current_o_idx is None:
                    continue
                    
                # Check if proton has hopped
                if h_idx in proton_oxygen_bonds:
                    previous_o_idx = proton_oxygen_bonds[h_idx]
                    
                    # Check if oxygen changed and minimum frames elapsed
                    if (current_o_idx != previous_o_idx and 
                        frame_idx - last_hop_frame[h_idx] >= MIN_HOP_FRAMES):
                        
                        # Calculate hop distance using unwrapped coordinates
                        unwrapped_h = self.unwrapped_positions[h_idx][frame_idx]
                        unwrapped_o_prev = self.unwrapped_positions[previous_o_idx][frame_idx]
                        unwrapped_o_curr = self.unwrapped_positions[current_o_idx][frame_idx]
                        
                        # Hop distance is O-O distance
                        hop_distance = np.linalg.norm(unwrapped_o_curr - unwrapped_o_prev)
                        
                        # Also calculate with PBC for comparison
                        pos_o_prev = frame.positions[previous_o_idx]
                        pos_o_curr = frame.positions[current_o_idx]
                        pbc_distance = self.calculate_mic_distance(pos_o_prev, pos_o_curr, frame.get_cell())
                        
                        # Filter reasonable hops
                        if MIN_HOP_DISTANCE < min(hop_distance, pbc_distance) < MAX_HOP_DISTANCE:
                            # Calculate O-H-O angle
                            angle = self._calculate_angle_pbc(
                                unwrapped_o_prev, unwrapped_h, unwrapped_o_curr
                            )
                            
                            # Calculate displacement
                            displacement = unwrapped_o_curr - unwrapped_o_prev
                            
                            hop_events.append({
                                'frame': frame_idx,
                                'time_ps': time_ps,
                                'proton': h_idx,
                                'from_O': previous_o_idx,
                                'to_O': current_o_idx,
                                'distance': hop_distance,
                                'pbc_distance': pbc_distance,
                                'angle': angle,
                                'displacement': displacement,
                                'displacement_magnitude': np.linalg.norm(displacement)
                            })
                            
                            last_hop_frame[h_idx] = frame_idx
                            
                            if verbose:
                                print(f"Hop detected: Frame {frame_idx}, H{h_idx}: "
                                      f"O{previous_o_idx} -> O{current_o_idx}, "
                                      f"distance={hop_distance:.2f} Å (PBC: {pbc_distance:.2f} Å), "
                                      f"angle={angle:.1f}°")
                
                # Update current bond
                proton_oxygen_bonds[h_idx] = current_o_idx
        
        return hop_events
    
    def _find_closest_oxygen_pbc(self, frame, h_idx):
        """Find the closest oxygen to a hydrogen atom with PBC"""
        h_pos = frame.positions[h_idx]
        o_positions = frame.positions[self.o_indices]
        
        # Calculate distances with PBC
        cell = frame.get_cell()
        distances = []
        for o_pos in o_positions:
            dist = self.calculate_mic_distance(h_pos, o_pos, cell)
            distances.append(dist)
        
        distances = np.array(distances)
        
        # Find closest O within cutoff
        min_idx = np.argmin(distances)
        if distances[min_idx] < OH_CUTOFF:
            return self.o_indices[min_idx]
        return None
    
    def _calculate_angle_pbc(self, pos1, pos2, pos3):
        """Calculate angle between three positions (already unwrapped)"""
        # Vector from pos2 to pos1
        v1 = pos1 - pos2
        # Vector from pos2 to pos3
        v2 = pos3 - pos2
        
        # Calculate angle
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        cos_angle = np.clip(cos_angle, -1, 1)
        angle = np.degrees(np.arccos(cos_angle))
        
        return angle
    
    def smooth_trajectory(self, positions, window=SMOOTH_WINDOW, polyorder=SMOOTH_POLY_ORDER):
        """Apply Savitzky-Golay filter to smooth trajectory"""
        if len(positions) < window:
            return positions
            
        smoothed = np.zeros_like(positions)
        for i in range(3):  # x, y, z
            smoothed[:, i] = savgol_filter(positions[:, i], window, polyorder, mode='nearest')
        return smoothed
    
    def analyze_hop_statistics_pbc(self, hop_events):
        """Analyze hop statistics with PBC considerations"""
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
            'mean_pbc_distance': df['pbc_distance'].mean(),
            'std_pbc_distance': df['pbc_distance'].std(),
            'mean_angle': df['angle'].mean(),
            'std_angle': df['angle'].std(),
            'mean_displacement': df['displacement_magnitude'].mean(),
            'std_displacement': df['displacement_magnitude'].std(),
            'temperature': self.temperature
        }
        
        # Calculate directional bias
        displacements = np.array([hop['displacement'] for hop in hop_events])
        if len(displacements) > 0:
            mean_displacement = np.mean(displacements, axis=0)
            stats['displacement_bias'] = mean_displacement
            stats['displacement_bias_magnitude'] = np.linalg.norm(mean_displacement)
        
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
            
        return stats
    
    def plot_analysis_pbc(self, hop_events, output_dir):
        """Create analysis plots with PBC-specific information"""
        if not hop_events:
            print("No hop events to plot")
            return
            
        df = pd.DataFrame(hop_events)
        
        # Create figure with subplots
        fig, axes = plt.subplots(3, 2, figsize=(15, 12))
        
        # 1. Hop distance distribution (unwrapped vs PBC)
        ax = axes[0, 0]
        bins = np.linspace(0, max(df['distance'].max(), df['pbc_distance'].max()), 30)
        ax.hist(df['distance'], bins=bins, alpha=0.5, color='blue', 
               edgecolor='black', label='Unwrapped')
        ax.hist(df['pbc_distance'], bins=bins, alpha=0.5, color='red', 
               edgecolor='black', label='PBC')
        ax.set_xlabel('Hop Distance (Å)')
        ax.set_ylabel('Count')
        ax.set_title('Proton Hop Distance Distribution')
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
        
        # 4. Displacement vectors
        ax = axes[1, 1]
        displacements = np.array([hop['displacement'] for hop in hop_events])
        if len(displacements) > 0:
            # Project onto xy plane
            ax.scatter(displacements[:, 0], displacements[:, 1], alpha=0.5)
            
            # Show mean displacement
            mean_disp = np.mean(displacements, axis=0)
            ax.arrow(0, 0, mean_disp[0], mean_disp[1], 
                    head_width=0.2, head_length=0.1, fc='red', ec='red',
                    label=f'Mean: ({mean_disp[0]:.2f}, {mean_disp[1]:.2f})')
            
            ax.set_xlabel('Δx (Å)')
            ax.set_ylabel('Δy (Å)')
            ax.set_title('Hop Displacement Vectors (XY projection)')
            ax.grid(True, alpha=0.3)
            ax.axis('equal')
            ax.legend()
        
        # 5. Displacement magnitude distribution
        ax = axes[2, 0]
        ax.hist(df['displacement_magnitude'], bins=30, alpha=0.7, 
               color='purple', edgecolor='black')
        ax.set_xlabel('Displacement Magnitude (Å)')
        ax.set_ylabel('Count')
        ax.set_title('Total Displacement Distribution')
        ax.axvline(df['displacement_magnitude'].mean(), color='red', linestyle='--',
                  label=f'Mean: {df["displacement_magnitude"].mean():.2f} Å')
        ax.legend()
        
        # 6. Waiting time distribution
        ax = axes[2, 1]
        waiting_times = []
        for proton in df['proton'].unique():
            proton_hops = df[df['proton'] == proton].sort_values('time_ps')
            if len(proton_hops) > 1:
                times = proton_hops['time_ps'].values
                waiting_times.extend(np.diff(times))
        
        if waiting_times:
            ax.hist(waiting_times, bins=30, alpha=0.7, color='orange', edgecolor='black')
            ax.set_xlabel('Waiting Time (ps)')
            ax.set_ylabel('Count')
            ax.set_title('Waiting Time Distribution')
            ax.set_yscale('log')
        
        plt.suptitle(f'MACE Proton Transport Analysis (PBC) - {self.temperature}K', fontsize=16)
        plt.tight_layout()
        
        # Save plot
        plot_file = os.path.join(output_dir, f'hop_analysis_pbc_{self.temperature}K.png')
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()


def save_analysis_results_pbc(stats, hop_events, output_dir, temperature):
    """Save analysis results with PBC information"""
    
    # Save statistics
    stats_file = os.path.join(output_dir, f'hop_statistics_pbc_{temperature}K.txt')
    with open(stats_file, 'w') as f:
        f.write(f"MACE Microscopic Transport Analysis with PBC\n")
        f.write(f"Temperature: {temperature} K\n")
        f.write(f"Total simulation time: {stats['total_time_ps']:.2f} ps\n")
        f.write(f"Number of protons: {stats['n_protons']}\n")
        f.write(f"\nHop Statistics:\n")
        f.write(f"  Total hops: {stats['n_hops']}\n")
        f.write(f"  Hop rate: {stats['hop_rate']:.4f} hops/ps/proton\n")
        f.write(f"  Mean hop distance (unwrapped): {stats['mean_distance']:.3f} ± {stats['std_distance']:.3f} Å\n")
        f.write(f"  Mean hop distance (PBC): {stats['mean_pbc_distance']:.3f} ± {stats['std_pbc_distance']:.3f} Å\n")
        f.write(f"  Mean O-H-O angle: {stats['mean_angle']:.1f} ± {stats['std_angle']:.1f}°\n")
        f.write(f"  Mean displacement: {stats['mean_displacement']:.3f} ± {stats['std_displacement']:.3f} Å\n")
        
        if 'displacement_bias' in stats:
            bias = stats['displacement_bias']
            f.write(f"  Displacement bias: ({bias[0]:.3f}, {bias[1]:.3f}, {bias[2]:.3f}) Å\n")
            f.write(f"  Bias magnitude: {stats['displacement_bias_magnitude']:.3f} Å\n")
        
        if 'mean_waiting_time' in stats:
            f.write(f"  Mean waiting time: {stats['mean_waiting_time']:.3f} ps\n")
    
    # Save detailed hop events
    events_file = os.path.join(output_dir, f'hop_events_pbc_{temperature}K.csv')
    df = pd.DataFrame(hop_events)
    
    # Add displacement components
    if len(hop_events) > 0:
        df['displacement_x'] = [hop['displacement'][0] for hop in hop_events]
        df['displacement_y'] = [hop['displacement'][1] for hop in hop_events]
        df['displacement_z'] = [hop['displacement'][2] for hop in hop_events]
    
    df.to_csv(events_file, index=False)
    
    print(f"\nResults saved to {output_dir}/")
    print(f"  - Statistics: hop_statistics_pbc_{temperature}K.txt")
    print(f"  - Hop events: hop_events_pbc_{temperature}K.csv")
    print(f"  - Plots: hop_analysis_pbc_{temperature}K.png")


def main():
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"MACE Microscopic Transport Analysis with PBC")
    print(f"Temperature: {args.temperature} K")
    print(f"Trajectory: {args.trajectory}")
    
    # Initialize analysis
    analysis = ProtonTransportAnalysisPBC(
        args.trajectory,
        args.temperature,
        args.timestep,
        args.save_interval
    )
    
    # Find proton hops with PBC
    print("\nSearching for proton hops with PBC...")
    hop_events = analysis.find_proton_hops_pbc(
        proton_indices=args.proton_indices,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        smooth=args.smooth_trajectory,
        verbose=args.verbose
    )
    
    print(f"Found {len(hop_events)} hop events")
    
    # Analyze statistics
    stats = analysis.analyze_hop_statistics_pbc(hop_events)
    
    if stats:
        print(f"\nHop Statistics:")
        print(f"  Hop rate: {stats['hop_rate']:.4f} hops/ps/proton")
        print(f"  Mean distance: {stats['mean_distance']:.3f} ± {stats['std_distance']:.3f} Å")
        print(f"  Mean angle: {stats['mean_angle']:.1f} ± {stats['std_angle']:.1f}°")
        if 'displacement_bias_magnitude' in stats:
            print(f"  Displacement bias: {stats['displacement_bias_magnitude']:.3f} Å")
    
    # Create plots
    analysis.plot_analysis_pbc(hop_events, args.output_dir)
    
    # Save results
    save_analysis_results_pbc(stats, hop_events, args.output_dir, args.temperature)
    
    print("\nAnalysis complete!")


if __name__ == '__main__':
    main()
