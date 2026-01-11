#!/usr/bin/env python3
"""
Microscopic transport mechanism analysis with PBC-corrected MSD calculation.
Tracks proton hopping events, MSD regimes, O-H-O angles, and network percolation.
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from ase.io import read
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Microscopic transport mechanism analysis')
    
    parser.add_argument('--traj_file', required=True, help='Trajectory file path')
    parser.add_argument('--temperature', type=int, required=True, help='Temperature in K')
    parser.add_argument('--time_step', type=float, default=0.5, help='Time step in fs')
    parser.add_argument('--save_freq', type=int, default=100, help='Trajectory save frequency (steps between saved frames)')
    parser.add_argument('--oh_cutoff', type=float, default=1.0, help='O-H bond cutoff (Å)')
    parser.add_argument('--hop_cutoff', type=float, default=2.0, help='Hop detection cutoff (Å)')
    parser.add_argument('--output_dir', default='./microscopic_analysis', help='Output directory')
    parser.add_argument('--save_all', action='store_true', help='Save all intermediate data')
    
    return parser.parse_args()


def calculate_angle_with_pbc(atoms, idx1, idx2, idx3):
    """
    Calculate angle between three atoms with periodic boundary conditions
    
    Args:
        atoms: ASE atoms object
        idx1, idx2, idx3: Indices for atoms forming angle 1-2-3
        
    Returns:
        angle in degrees
    """
    # Get positions
    pos1 = atoms.positions[idx1]
    pos2 = atoms.positions[idx2]
    pos3 = atoms.positions[idx3]
    
    # Calculate vectors from central atom (2) to outer atoms (1,3)
    # Using ASE's mic (minimum image convention) for PBC
    vec21 = atoms.get_distance(idx2, idx1, mic=True, vector=True)
    vec23 = atoms.get_distance(idx2, idx3, mic=True, vector=True)
    
    # Calculate angle
    cos_angle = np.dot(vec21, vec23) / (np.linalg.norm(vec21) * np.linalg.norm(vec23))
    cos_angle = np.clip(cos_angle, -1.0, 1.0)  # Ensure within valid range
    angle = np.arccos(cos_angle) * 180 / np.pi
    
    return angle


def identify_proton_hops(trajectory, oh_cutoff=1.2, hop_cutoff=2.0, time_step=0.5, save_freq=100):
    """
    Identify proton hopping events in trajectory
    Using ASE for angle calculations with PBC
    
    Args:
        trajectory: List of ASE atoms objects
        oh_cutoff: O-H bond cutoff distance
        hop_cutoff: Distance to consider a hop event
        time_step: MD time step in fs
        save_freq: Trajectory save frequency
        
    Returns:
        hop_events: List of hop events with details
    """
    hop_events = []
    
    # Get atom indices
    symbols = trajectory[0].get_chemical_symbols()
    h_indices = [i for i, s in enumerate(symbols) if s == 'H']
    o_indices = [i for i, s in enumerate(symbols) if s == 'O']
    
    print(f"Tracking {len(h_indices)} protons across {len(o_indices)} oxygen atoms")
    
    # Track proton-oxygen associations over time
    proton_hosts = []
    
    for frame_idx, atoms in enumerate(trajectory):
        frame_hosts = {}
        
        for h_idx in h_indices:
            # Find closest oxygen
            min_dist = float('inf')
            host_o = None
            
            for o_idx in o_indices:
                dist = atoms.get_distance(h_idx, o_idx, mic=True)
                if dist < min_dist and dist < oh_cutoff:
                    min_dist = dist
                    host_o = o_idx
            
            frame_hosts[h_idx] = host_o
        
        proton_hosts.append(frame_hosts)
        
        # Detect hops by comparing with previous frame
        if frame_idx > 0:
            for h_idx in h_indices:
                prev_host = proton_hosts[frame_idx-1].get(h_idx)
                curr_host = proton_hosts[frame_idx].get(h_idx)
                
                if prev_host is not None and curr_host is not None and prev_host != curr_host:
                    # Hop detected!
                    hop_event = {
                        'frame': frame_idx,
                        'time': frame_idx * time_step * save_freq / 1000,  # Convert to ps
                        'proton': h_idx,
                        'from_oxygen': prev_host,
                        'to_oxygen': curr_host,
                        'distance': atoms.get_distance(prev_host, curr_host, mic=True)
                    }
                    
                    # Calculate O-H-O angle during hop
                    # For proton transfer, we need the angle O1-H-O2 at the transition state
                    if frame_idx > 0:
                        # For transition state approximation, we can either:
                        # 1. Use the average H position between frames
                        # 2. Calculate angle at both frames and average
                        # We'll use approach 2 for robustness
                        
                        # Angle in previous frame (O1-H-O2 where H is bonded to O1)
                        try:
                            angle1 = calculate_angle_with_pbc(trajectory[frame_idx-1], 
                                                            prev_host, h_idx, curr_host)
                        except Exception as e:
                            print(f"Warning: Angle calculation failed for frame {frame_idx-1}: {e}")
                            angle1 = None
                        
                        # Angle in current frame (O1-H-O2 where H is bonded to O2)
                        try:
                            angle2 = calculate_angle_with_pbc(trajectory[frame_idx], 
                                                            prev_host, h_idx, curr_host)
                        except Exception as e:
                            print(f"Warning: Angle calculation failed for frame {frame_idx}: {e}")
                            angle2 = None
                        
                        # Average angle as approximation of transition state
                        if angle1 is not None and angle2 is not None:
                            angle = (angle1 + angle2) / 2
                        elif angle1 is not None:
                            angle = angle1
                        elif angle2 is not None:
                            angle = angle2
                        else:
                            # Skip angle if both calculations failed
                            print(f"Warning: Both angle calculations failed for hop at frame {frame_idx}")
                            angle = None
                        
                        if angle is not None:
                            hop_event['angle'] = angle
                        # For Grotthuss mechanism, we expect angles close to 180°
                    
                    hop_events.append(hop_event)
    
    print(f"Detected {len(hop_events)} hop events")
    return hop_events


def analyze_hop_statistics(hop_events, total_time, n_protons):
    """
    Analyze hopping statistics
    
    Args:
        hop_events: List of hop events
        total_time: Total simulation time in ps
        n_protons: Number of protons
        
    Returns:
        Dictionary with statistics
    """
    if not hop_events:
        return {
            'hop_rate': 0,
            'mean_distance': 0,
            'mean_angle': 0,
            'waiting_times': []
        }
    
    # Calculate hop rate
    hop_rate = len(hop_events) / (total_time * n_protons)  # hops/ps/proton
    
    # Distance statistics
    distances = [hop['distance'] for hop in hop_events]
    mean_distance = np.mean(distances)
    std_distance = np.std(distances)
    
    # Angle statistics
    angles = [hop['angle'] for hop in hop_events if 'angle' in hop]
    mean_angle = np.mean(angles) if angles else 0
    std_angle = np.std(angles) if angles else 0
    
    # Waiting time analysis
    waiting_times = defaultdict(list)
    proton_last_hop = {}
    
    for hop in sorted(hop_events, key=lambda x: x['time']):
        proton = hop['proton']
        if proton in proton_last_hop:
            wait_time = hop['time'] - proton_last_hop[proton]
            waiting_times[proton].append(wait_time)
        proton_last_hop[proton] = hop['time']
    
    # Flatten waiting times
    all_waiting_times = []
    for times in waiting_times.values():
        all_waiting_times.extend(times)
    
    return {
        'hop_rate': hop_rate,
        'mean_distance': mean_distance,
        'std_distance': std_distance,
        'mean_angle': mean_angle,
        'std_angle': std_angle,
        'waiting_times': all_waiting_times,
        'distances': distances,
        'angles': angles
    }


def apply_mic(dr, cell):
    """Apply minimum image convention for periodic boundaries."""
    if cell is None:
        return dr
    
    # Check if cell is valid (non-zero and non-singular)
    try:
        # Check for zero or near-zero cell
        if np.allclose(cell, 0):
            print("Warning: Zero cell detected, skipping PBC correction")
            return dr
        
        # Convert to fractional coordinates
        inv_cell = np.linalg.inv(cell)
        frac_dr = np.dot(dr, inv_cell)
        
        # Wrap to [-0.5, 0.5]
        frac_dr = frac_dr - np.round(frac_dr)
        
        # Convert back to Cartesian
        return np.dot(frac_dr, cell)
    except np.linalg.LinAlgError:
        print("Warning: Singular cell matrix detected, skipping PBC correction")
        return dr


def analyze_msd_regimes(trajectory, time_step=0.5, save_freq=100):
    """
    Analyze different MSD regimes (ballistic, subdiffusive, diffusive)
    
    Args:
        trajectory: ASE trajectory
        time_step: Time step in fs
        save_freq: Trajectory save frequency
        
    Returns:
        Dictionary with MSD analysis
    """
    # Get hydrogen positions
    symbols = trajectory[0].get_chemical_symbols()
    h_indices = [i for i, s in enumerate(symbols) if s == 'H']
    
    n_frames = len(trajectory)
    n_h = len(h_indices)
    
    # Extract positions and cells
    positions = np.zeros((n_frames, n_h, 3))
    cells = []
    
    # Check if trajectory has valid cell information
    has_valid_cell = False
    for i, atoms in enumerate(trajectory):
        positions[i] = atoms.positions[h_indices]
        cell = atoms.get_cell()
        
        # Check if cell is valid
        if cell is not None and not np.allclose(cell, 0):
            cells.append(cell[:])
            has_valid_cell = True
        else:
            # Try to get cell from the first valid frame
            if has_valid_cell and len(cells) > 0:
                cells.append(cells[-1])  # Use last valid cell
            else:
                cells.append(np.eye(3) * 100)  # Large dummy cell
    
    if not has_valid_cell:
        print("Warning: No valid cell information found in trajectory")
        print("MSD calculation will proceed without PBC correction")
    
    # Calculate MSD for different time lags
    max_lag = min(n_frames // 2, 1000)  # Limit for efficiency
    msd_data = []
    time_points = []
    
    print("Calculating MSD...")
    if has_valid_cell:
        print("  Using PBC correction")
    else:
        print("  No PBC correction (invalid cell)")
    
    for lag in range(1, max_lag, 5):  # Sample every 5 lags
        displacements = []
        
        for t0 in range(n_frames - lag):
            # Apply PBC to displacement
            for h_idx in range(n_h):
                dr = positions[t0 + lag, h_idx] - positions[t0, h_idx]
                # Use cell at t0 for consistency
                if has_valid_cell:
                    dr = apply_mic(dr, cells[t0])
                displacements.append(np.sum(dr**2))
        
        msd = np.mean(displacements)
        msd_data.append(msd)
        time_points.append(lag * time_step * save_freq / 1000)  # Convert to ps
    
    msd_data = np.array(msd_data)
    time_points = np.array(time_points)
    
    # Identify regimes by fitting power law: MSD ~ t^α
    def power_law(t, a, alpha):
        return a * t**alpha
    
    # Fit different time regions
    regimes = {}
    
    # Ballistic regime (very short times, < 0.5 ps)
    ballistic_mask = time_points < 0.5
    if np.sum(ballistic_mask) > 3:
        try:
            popt, _ = curve_fit(power_law, time_points[ballistic_mask], msd_data[ballistic_mask])
            regimes['ballistic'] = {
                'alpha': popt[1],
                'time_range': (time_points[ballistic_mask][0], 0.5),  # Use first non-zero time
                'expected_alpha': 2.0
            }
        except:
            pass  # Skip if fitting fails
    
    # Subdiffusive regime (intermediate times, 0.5-10 ps)
    subdiff_mask = (time_points > 0.5) & (time_points < 10)
    if np.sum(subdiff_mask) > 3:
        try:
            popt, _ = curve_fit(power_law, time_points[subdiff_mask], msd_data[subdiff_mask])
            regimes['subdiffusive'] = {
                'alpha': popt[1],
                'time_range': (0.5, min(10, time_points[subdiff_mask][-1])),
                'expected_alpha': 0.5  # Typical for confined diffusion
            }
        except:
            pass  # Skip if fitting fails
    
    # Diffusive regime (long times, > 10 ps)
    diff_mask = time_points > 10
    if np.sum(diff_mask) > 3:
        try:
            popt, _ = curve_fit(power_law, time_points[diff_mask], msd_data[diff_mask])
            regimes['diffusive'] = {
                'alpha': popt[1],
                'time_range': (10, time_points[-1]),
                'expected_alpha': 1.0
            }
        except:
            pass  # Skip if fitting fails
    
    return {
        'time_points': time_points,
        'msd_data': msd_data,
        'regimes': regimes
    }


def plot_hop_analysis(stats, temperature, output_dir):
    """Create comprehensive plots for hop analysis."""
    
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Hop distance distribution
    ax1 = plt.subplot(2, 3, 1)
    if stats['distances']:
        ax1.hist(stats['distances'], bins=20, alpha=0.7, color='blue', edgecolor='black')
        ax1.axvline(stats['mean_distance'], color='red', linestyle='--', 
                   label=f'Mean = {stats["mean_distance"]:.2f} Å')
        ax1.set_xlabel('Hop Distance (Å)', fontsize=12)
        ax1.set_ylabel('Count', fontsize=12)
        ax1.set_title('Hop Distance Distribution', fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
    
    # 2. O-H-O angle distribution
    ax2 = plt.subplot(2, 3, 2)
    if stats['angles']:
        ax2.hist(stats['angles'], bins=20, alpha=0.7, color='green', edgecolor='black')
        ax2.axvline(stats['mean_angle'], color='red', linestyle='--',
                   label=f'Mean = {stats["mean_angle"]:.1f}°')
        ax2.axvline(180, color='orange', linestyle=':', label='Linear (180°)')
        ax2.set_xlabel('O-H-O Angle (degrees)', fontsize=12)
        ax2.set_ylabel('Count', fontsize=12)
        ax2.set_title('O-H-O Angle Distribution', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    
    # 3. Waiting time distribution
    ax3 = plt.subplot(2, 3, 3)
    if stats['waiting_times']:
        # Exponential fit
        times = np.array(stats['waiting_times'])
        hist, bins = np.histogram(times, bins=30)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        
        # Fit exponential
        def exp_decay(t, tau, A):
            return A * np.exp(-t/tau)
        
        try:
            popt, _ = curve_fit(exp_decay, bin_centers, hist, p0=[np.mean(times), max(hist)])
            tau = popt[0]
            
            ax3.hist(times, bins=30, alpha=0.7, color='purple', edgecolor='black', density=True)
            t_fit = np.linspace(0, max(times), 100)
            ax3.plot(t_fit, exp_decay(t_fit, *popt) / np.sum(hist) / (bins[1]-bins[0]), 
                    'r-', linewidth=2, label=f'τ = {tau:.2f} ps')
            ax3.set_xlabel('Waiting Time (ps)', fontsize=12)
            ax3.set_ylabel('Probability Density', fontsize=12)
            ax3.set_title('Waiting Time Distribution', fontsize=14)
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        except:
            ax3.text(0.5, 0.5, 'Insufficient data for fitting', 
                    transform=ax3.transAxes, ha='center')
    
    # 4. Summary statistics
    ax4 = plt.subplot(2, 3, 4)
    ax4.axis('off')
    summary_text = f"Temperature: {temperature} K\n\n"
    summary_text += f"Hop Statistics:\n"
    summary_text += f"  Total hops: {len(stats['distances'])}\n"
    summary_text += f"  Hop rate: {stats['hop_rate']:.3f} hops/ps/proton\n"
    summary_text += f"  Mean distance: {stats['mean_distance']:.3f} ± {stats['std_distance']:.3f} Å\n"
    summary_text += f"  Mean angle: {stats['mean_angle']:.1f} ± {stats['std_angle']:.1f}°\n"
    
    if stats['waiting_times']:
        summary_text += f"  Mean waiting time: {np.mean(stats['waiting_times']):.2f} ps\n"
    
    ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes, 
            fontsize=12, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray"))
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/hop_analysis_{temperature}K.png", dpi=300, bbox_inches='tight')
    plt.close()


def plot_msd_regimes(msd_analysis, temperature, output_dir):
    """Plot MSD with different regime analysis."""
    
    plt.figure(figsize=(12, 8))
    
    # Main plot: log-log MSD
    plt.subplot(2, 1, 1)
    plt.loglog(msd_analysis['time_points'], msd_analysis['msd_data'], 
              'b-', linewidth=2, label='MSD data (PBC corrected)')
    
    # Mark different regimes
    colors = {'ballistic': 'red', 'subdiffusive': 'orange', 'diffusive': 'green'}
    
    for regime_name, regime_data in msd_analysis['regimes'].items():
        t_start, t_end = regime_data['time_range']
        mask = (msd_analysis['time_points'] >= t_start) & (msd_analysis['time_points'] <= t_end)
        
        if np.sum(mask) > 0:
            t_regime = msd_analysis['time_points'][mask]
            plt.axvspan(t_regime[0], t_regime[-1], alpha=0.2, color=colors[regime_name])
            
            # Add power law fit
            # Avoid log(0) by ensuring positive values
            if t_start > 0 and t_end > 0:
                mid_point = np.exp((np.log(t_start) + np.log(t_end)) / 2)
            else:
                mid_point = (t_start + t_end) / 2
            
            # Get current y-limits to position text
            ylim = plt.ylim()
            y_position = np.exp(np.log(ylim[0]) + (np.log(ylim[1]) - np.log(ylim[0])) * 0.7)
            
            plt.text(mid_point, y_position, 
                    f'{regime_name}\nα = {regime_data["alpha"]:.2f}',
                    ha='center', fontsize=10, 
                    bbox=dict(boxstyle="round,pad=0.3", facecolor=colors[regime_name], alpha=0.5))
    
    plt.xlabel('Time (ps)', fontsize=14)
    plt.ylabel('MSD (Å²)', fontsize=14)
    plt.title(f'MSD Regime Analysis at {temperature}K (PBC Corrected)', fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3, which='both')
    
    # Subplot: Local slope analysis
    plt.subplot(2, 1, 2)
    
    # Calculate local slope (d log(MSD) / d log(t))
    log_t = np.log(msd_analysis['time_points'])
    log_msd = np.log(msd_analysis['msd_data'])
    
    # Use finite differences for slope
    local_slope = np.gradient(log_msd, log_t)
    
    plt.semilogx(msd_analysis['time_points'][1:], local_slope[1:], 'k-', linewidth=2)
    plt.axhline(y=2, color='red', linestyle='--', label='Ballistic (α=2)')
    plt.axhline(y=1, color='green', linestyle='--', label='Diffusive (α=1)')
    plt.axhline(y=0.5, color='orange', linestyle='--', label='Subdiffusive (α=0.5)')
    
    plt.xlabel('Time (ps)', fontsize=14)
    plt.ylabel('Local Slope α', fontsize=14)
    plt.title('Time-dependent Diffusion Exponent', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 2.5)
    
    # Use constrained layout to avoid overlap warnings
    try:
        plt.tight_layout()
    except:
        # Fallback if tight_layout fails
        plt.subplots_adjust(left=0.1, right=0.95, top=0.95, bottom=0.08, hspace=0.3)
    
    plt.savefig(f"{output_dir}/msd_regimes_{temperature}K_pbc.png", dpi=300, bbox_inches='tight')
    plt.close()


def main():
    """Main analysis function."""
    args = parse_arguments()
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("Microscopic Transport Mechanism Analysis (PBC Corrected)")
    print("=" * 50)
    print(f"Temperature: {args.temperature} K")
    print(f"Trajectory: {args.traj_file}")
    
    # Read trajectory
    print("\nReading trajectory...")
    trajectory = read(args.traj_file, index=':')
    total_time = len(trajectory) * args.time_step * args.save_freq / 1000  # ps
    print(f"Loaded {len(trajectory)} frames ({total_time:.1f} ps)")
    
    # Identify hop events
    print("\nIdentifying proton hops...")
    hop_events = identify_proton_hops(trajectory, args.oh_cutoff, args.hop_cutoff, 
                                      args.time_step, args.save_freq)
    
    # Get number of protons
    symbols = trajectory[0].get_chemical_symbols()
    n_protons = sum(1 for s in symbols if s == 'H')
    
    # Analyze hop statistics
    print("\nAnalyzing hop statistics...")
    stats = analyze_hop_statistics(hop_events, total_time, n_protons)
    
    # MSD regime analysis with PBC correction
    print("\nAnalyzing MSD regimes with PBC correction...")
    msd_analysis = analyze_msd_regimes(trajectory, args.time_step, args.save_freq)
    
    # Create plots
    print("\nGenerating plots...")
    plot_hop_analysis(stats, args.temperature, args.output_dir)
    plot_msd_regimes(msd_analysis, args.temperature, args.output_dir)
    
    # Save hop events
    if hop_events:
        with open(f"{args.output_dir}/hop_events_{args.temperature}K.txt", 'w') as f:
            f.write("# Frame Time(ps) Proton From_O To_O Distance(Å) Angle(deg)\n")
            for hop in hop_events:
                angle = hop.get('angle', None)
                angle_str = f"{angle:8.1f}" if angle is not None else "     N/A"
                f.write(f"{hop['frame']:6d} {hop['time']:8.3f} {hop['proton']:6d} "
                       f"{hop['from_oxygen']:6d} {hop['to_oxygen']:6d} "
                       f"{hop['distance']:8.3f} {angle_str}\n")
    
    # Save summary
    with open(f"{args.output_dir}/transport_summary_{args.temperature}K_pbc.txt", 'w') as f:
        f.write(f"Microscopic Transport Analysis Summary (PBC Corrected)\n")
        f.write(f"Temperature: {args.temperature} K\n")
        f.write(f"Total simulation time: {total_time:.2f} ps\n")
        f.write(f"Number of protons: {n_protons}\n")
        f.write(f"\nHop Statistics:\n")
        f.write(f"  Total hops: {len(hop_events)}\n")
        f.write(f"  Hop rate: {stats['hop_rate']:.4f} hops/ps/proton\n")
        f.write(f"  Mean hop distance: {stats['mean_distance']:.3f} ± {stats['std_distance']:.3f} Å\n")
        if stats['mean_angle'] > 0:
            f.write(f"  Mean O-H-O angle: {stats['mean_angle']:.1f} ± {stats['std_angle']:.1f}°\n")
        else:
            f.write(f"  Mean O-H-O angle: N/A (calculation failed)\n")
        
        if stats['waiting_times']:
            f.write(f"  Mean waiting time: {np.mean(stats['waiting_times']):.3f} ps\n")
        
        f.write(f"\nMSD Regime Analysis (PBC Corrected):\n")
        for regime, data in msd_analysis['regimes'].items():
            f.write(f"  {regime}: α = {data['alpha']:.3f} (expected: {data['expected_alpha']:.1f})\n")
    
    print(f"\nAnalysis complete! Results saved to: {args.output_dir}/")
    print("Note: MSD calculation now includes proper PBC correction.")


if __name__ == "__main__":
    main()
