"""
SevenNet Model Evaluation and Plotting Script
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from tqdm import tqdm
import ase.io
from sevenn.calculator import SevenNetCalculator


def density_colored_scatter_plot(dft_data, nnp_data, labels, title=None, output_path=None):
    """Create density-colored scatter plots for energy, force, and stress"""
    unit = {"energy": "eV/atom", "force": r"eV/$\rm{\AA}$", "stress": "kbar"}
    
    plt.figure(figsize=(18/2.54, 6/2.54))
    
    for num, (x, y, label) in enumerate(zip(dft_data, nnp_data, labels)):
        mode = label
        
        # Sample for density calculation if too many points
        idx = np.random.choice(len(x), 1000) if len(x) > 1000 else list(range(len(x)))
        xsam = [x[i] for i in idx]
        ysam = [y[i] for i in idx]
        
        xy = np.vstack([x, y])
        xysam = np.vstack([xsam, ysam])
        zsam = gaussian_kde(xysam)
        
        z = zsam.pdf(xy)
        idx = z.argsort()
        
        x = [x[i] for i in idx]
        y = [y[i] for i in idx]
        z = [z[i] for i in idx]
        
        ax = plt.subplot(int(f'13{num+1}'))
        plt.scatter(x, y, c=z, s=4, cmap='plasma')
        
        mini = min(min(x), min(y))
        maxi = max(max(x), max(y))
        ran = (maxi - mini) / 20
        plt.plot([mini-ran, maxi+ran], [mini-ran, maxi+ran], color='grey', linestyle='dashed')
        plt.xlim(mini-ran, maxi+ran)
        plt.ylim(mini-ran, maxi+ran)
        
        plt.xlabel(f'DFT {mode} ({unit[mode]})')
        plt.ylabel(f'MLP {mode} ({unit[mode]})')
        ax.set_aspect('equal')
        if title:
            ax.set_title(f'{title} {mode}')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved: {output_path}")
    else:
        plt.show()
    
    plt.close()


def evaluate_trajectory(trajectory_file, checkpoint_path, output_dir):
    """Evaluate model on trajectory and create parity plots"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading checkpoint: {checkpoint_path}")
    calc = SevenNetCalculator(checkpoint_path)
    
    print(f"Loading trajectory: {trajectory_file}")
    traj = ase.io.read(trajectory_file, index=':')
    
    dft_energy, dft_forces, dft_stress = [], [], []
    nnp_energy, nnp_forces, nnp_stress = [], [], []
    to_kBar = 1602.1766208
    
    print("Evaluating structures...")
    for atoms in tqdm(traj):
        atoms.calc = calc
        
        # NNP predictions
        nnp_energy.append(atoms.get_potential_energy() / len(atoms))
        nnp_forces.append(atoms.get_forces())
        nnp_stress.extend(-1 * atoms.get_stress() * to_kBar)
        
        # DFT reference
        dft_energy.append(atoms.info['DFT_energy'] / len(atoms))
        dft_forces.append(atoms.arrays['DFT_forces'])
        dft_stress.append(-1 * atoms.info['DFT_stress'] * to_kBar)
    
    # Flatten forces and stress
    nnp_forces = np.concatenate([f.reshape(-1,) for f in nnp_forces])
    nnp_stress = np.concatenate([s.reshape(-1,) for s in nnp_stress])
    dft_forces = np.concatenate([f.reshape(-1,) for f in dft_forces])
    dft_stress = np.concatenate([s.reshape(-1,) for s in dft_stress])
    
    # Calculate metrics
    energy_rmse = np.sqrt(np.mean((np.array(dft_energy) - np.array(nnp_energy))**2))
    force_rmse = np.sqrt(np.mean((dft_forces - nnp_forces)**2))
    stress_rmse = np.sqrt(np.mean((dft_stress - nnp_stress)**2))
    
    print(f"\n=== Evaluation Results ===")
    print(f"Energy RMSE: {energy_rmse:.6f} eV/atom")
    print(f"Force RMSE:  {force_rmse:.6f} eV/Å")
    print(f"Stress RMSE: {stress_rmse:.6f} kbar")
    
    # Save metrics
    metrics_file = os.path.join(output_dir, 'metrics.txt')
    with open(metrics_file, 'w') as f:
        f.write(f"Energy RMSE: {energy_rmse:.6f} eV/atom\n")
        f.write(f"Force RMSE:  {force_rmse:.6f} eV/Å\n")
        f.write(f"Stress RMSE: {stress_rmse:.6f} kbar\n")
    
    # Create parity plots
    model_name = os.path.basename(checkpoint_path).replace('.pth', '')
    plot_path = os.path.join(output_dir, f'{model_name}_parity.png')
    
    density_colored_scatter_plot(
        dft_data=[dft_energy, dft_forces, dft_stress],
        nnp_data=[nnp_energy, nnp_forces, nnp_stress],
        labels=['energy', 'force', 'stress'],
        title=model_name,
        output_path=plot_path
    )
    
    return energy_rmse, force_rmse, stress_rmse


def main():
    parser = argparse.ArgumentParser(description='Evaluate SevenNet model')
    parser.add_argument('--trajectory', type=str, required=True,
                       help='Test trajectory file (extxyz)')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Model checkpoint path')
    parser.add_argument('--output_dir', type=str, default='./evaluation',
                       help='Output directory')
    
    args = parser.parse_args()
    
    evaluate_trajectory(args.trajectory, args.checkpoint, args.output_dir)


if __name__ == '__main__':
    main()
