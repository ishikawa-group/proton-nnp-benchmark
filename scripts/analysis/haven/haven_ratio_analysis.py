import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def calculate_msd(positions, dt=0.01):
    """
    Calculate mean square displacement from trajectory
    
    Args:
        positions: array of shape (n_frames, n_atoms, 3)
        dt: timestep in ps
    
    Returns:
        time: time array
        msd: mean square displacement
    """
    n_frames, n_atoms, _ = positions.shape
    max_tau = n_frames // 4  # Use 1/4 of trajectory for good statistics
    
    msd = np.zeros(max_tau)
    time = np.arange(max_tau) * dt
    
    for tau in range(max_tau):
        displacements = positions[tau:] - positions[:-tau] if tau > 0 else positions - positions[0:1]
        squared_displacements = np.sum(displacements**2, axis=2)  # Sum over x,y,z
        msd[tau] = np.mean(squared_displacements)
    
    return time, msd

def calculate_self_diffusion_coefficient(positions, dt=0.01, fit_range=(10, 50)):
    """
    Calculate self-diffusion coefficient D* from individual proton MSDs
    
    Args:
        positions: array of shape (n_frames, n_protons, 3)
        dt: timestep in ps
        fit_range: tuple of (start_ps, end_ps) for linear fitting
    
    Returns:
        D_self: self-diffusion coefficient in cm²/s
        individual_D: array of diffusion coefficients for each proton
    """
    n_frames, n_protons, _ = positions.shape
    individual_D = []
    
    for i in range(n_protons):
        # Calculate MSD for individual proton
        time, msd = calculate_msd(positions[:, i:i+1, :], dt)
        
        # Linear fit in diffusive regime
        start_idx = int(fit_range[0] / dt)
        end_idx = int(fit_range[1] / dt)
        
        if end_idx < len(time):
            # D = slope / 6 (3D), convert from Å²/ps to cm²/s
            slope = np.polyfit(time[start_idx:end_idx], msd[start_idx:end_idx], 1)[0]
            D_individual = slope / 6 * 1e-8  # Å²/ps to cm²/s
            individual_D.append(D_individual)
    
    D_self = np.mean(individual_D)
    return D_self, np.array(individual_D)

def calculate_collective_diffusion_coefficient(positions, dt=0.01, fit_range=(10, 50)):
    """
    Calculate collective diffusion coefficient D_sigma from center-of-mass motion
    
    Args:
        positions: array of shape (n_frames, n_protons, 3)
        dt: timestep in ps
        fit_range: tuple of (start_ps, end_ps) for linear fitting
    
    Returns:
        D_collective: collective diffusion coefficient in cm²/s
    """
    # Calculate center of mass trajectory
    com_positions = np.mean(positions, axis=1, keepdims=True)  # (n_frames, 1, 3)
    
    # Calculate MSD of center of mass
    time, msd_com = calculate_msd(com_positions, dt)
    
    # Linear fit in diffusive regime
    start_idx = int(fit_range[0] / dt)
    end_idx = int(fit_range[1] / dt)
    
    if end_idx < len(time):
        slope = np.polyfit(time[start_idx:end_idx], msd_com[start_idx:end_idx], 1)[0]
        D_collective = slope / 6 * 1e-8  # Å²/ps to cm²/s
    else:
        D_collective = 0.0
    
    return D_collective

def calculate_haven_ratio(positions, dt=0.01, fit_range=(10, 50)):
    """
    Calculate Haven ratio from proton trajectory
    
    Args:
        positions: array of shape (n_frames, n_protons, 3) in Angstroms
        dt: timestep in ps
        fit_range: tuple for linear fitting range in ps
    
    Returns:
        haven_ratio: HR = D*/D_sigma
        D_self: self-diffusion coefficient
        D_collective: collective diffusion coefficient
    """
    D_self, individual_D = calculate_self_diffusion_coefficient(positions, dt, fit_range)
    D_collective = calculate_collective_diffusion_coefficient(positions, dt, fit_range)
    
    if D_collective > 0:
        haven_ratio = D_self / D_collective
    else:
        haven_ratio = np.nan
    
    return haven_ratio, D_self, D_collective

def analyze_trajectory_file(trajectory_file, temperature, dt=0.01):
    """
    Analyze trajectory file to extract Haven ratio
    
    Args:
        trajectory_file: path to trajectory file (xyz, npy, etc.)
        temperature: temperature in K
        dt: timestep in ps
    
    Returns:
        results: dictionary with HR, D*, D_sigma
    """
    # Read trajectory (adapt based on your file format)
    if trajectory_file.endswith('.npy'):
        data = np.load(trajectory_file, allow_pickle=True)
        if isinstance(data, dict) or hasattr(data, 'item'):
            if hasattr(data, 'item'):
                data = data.item()
            positions = data['positions']  # (n_frames, n_atoms, 3)
            symbols = data['symbols']
        else:
            positions = data
            symbols = None
    else:
        # For xyz files, you'd need to parse them
        raise NotImplementedError("Add XYZ parser here")
    
    # Extract proton positions only
    if symbols is not None:
        proton_mask = symbols == 'H'
        proton_positions = positions[:, proton_mask, :]
    else:
        # Assume last N atoms are protons (adjust as needed)
        n_protons = 6  # For 4x4x4 supercell with 6 Y dopants
        proton_positions = positions[:, -n_protons:, :]
    
    # Calculate Haven ratio
    hr, d_self, d_collective = calculate_haven_ratio(proton_positions, dt)
    
    results = {
        'temperature': temperature,
        'haven_ratio': hr,
        'D_self': d_self,
        'D_collective': d_collective,
        'n_protons': proton_positions.shape[1],
        'n_frames': proton_positions.shape[0]
    }
    
    return results

def batch_analyze_trajectories():
    """
    Batch analyze trajectories for multiple models and temperatures
    """
    # Configuration
    models = ['CHGNet_ft', 'MACE_ft', 'MatterSim_ft']
    temperatures = [400, 550, 700, 850, 1000]  # K
    
    results = {}
    
    for model in models:
        results[model] = {}
        
        for temp in temperatures:
            trajectory_file = f"data/{model.lower()}/trajectory_{temp}K.npy"
            
            if Path(trajectory_file).exists():
                print(f"Analyzing {model} at {temp}K...")
                
                try:
                    result = analyze_trajectory_file(trajectory_file, temp)
                    results[model][temp] = result
                    
                    print(f"  HR = {result['haven_ratio']:.3f}")
                    print(f"  D* = {result['D_self']:.2e} cm²/s")
                    print(f"  D_σ = {result['D_collective']:.2e} cm²/s")
                    
                except Exception as e:
                    print(f"  Error: {e}")
                    results[model][temp] = None
            else:
                print(f"File not found: {trajectory_file}")
    
    return results

def plot_msd_analysis(positions, dt=0.01, title="MSD Analysis"):
    """
    Plot MSD analysis for visualization
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Individual proton MSDs
    for i in range(min(3, positions.shape[1])):  # Plot first 3 protons
        time, msd = calculate_msd(positions[:, i:i+1, :], dt)
        ax1.plot(time, msd, label=f'Proton {i+1}', alpha=0.7)
    
    # Center of mass MSD
    com_positions = np.mean(positions, axis=1, keepdims=True)
    time, msd_com = calculate_msd(com_positions, dt)
    ax2.plot(time, msd_com, 'r-', linewidth=2, label='Center of Mass')
    
    # Formatting
    ax1.set_xlabel('Time (ps)')
    ax1.set_ylabel('MSD (Å²)')
    ax1.set_title('Individual Proton MSDs')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.set_xlabel('Time (ps)')
    ax2.set_ylabel('MSD (Å²)')
    ax2.set_title('Collective (COM) MSD')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(title)
    plt.tight_layout()
    
    return fig

def main():
    """
    Example usage and testing
    """
    print("Haven Ratio Calculation Example")
    print("=" * 40)
    
    # Generate example data for testing
    n_frames = 5000
    n_protons = 6
    dt = 0.01  # ps
    
    # Simulate correlated random walk (HR < 1)
    np.random.seed(42)
    positions = np.zeros((n_frames, n_protons, 3))
    
    for i in range(1, n_frames):
        # Individual random steps with some correlation
        individual_steps = np.random.normal(0, 0.1, (n_protons, 3))
        # Add collective component (reduces HR)
        collective_step = np.random.normal(0, 0.05, (1, 3))
        
        positions[i] = positions[i-1] + individual_steps + collective_step
    
    # Calculate Haven ratio
    hr, d_self, d_collective = calculate_haven_ratio(positions, dt)
    
    print(f"Example calculation:")
    print(f"Haven Ratio: {hr:.3f}")
    print(f"D* (self): {d_self:.2e} cm²/s")
    print(f"D_σ (collective): {d_collective:.2e} cm²/s")
    
    # Plot MSD analysis
    fig = plot_msd_analysis(positions, dt, "Example MSD Analysis")
    plt.show()
    
    print(f"\nFor real data, use:")
    print(f"results = batch_analyze_trajectories()")

if __name__ == "__main__":
    main()