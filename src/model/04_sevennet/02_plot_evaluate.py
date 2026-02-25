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


def _density_scatter(ax, x, y, xlabel, ylabel, title):
    if len(x) == 0 or len(y) == 0:
        ax.set_axis_off()
        return
    idx = np.random.choice(len(x), 1000) if len(x) > 1000 else list(range(len(x)))
    xsam = [x[i] for i in idx]
    ysam = [y[i] for i in idx]
    xy = np.vstack([x, y])
    xysam = np.vstack([xsam, ysam])
    zsam = gaussian_kde(xysam)
    z = zsam.pdf(xy)
    order = z.argsort()
    x = [x[i] for i in order]
    y = [y[i] for i in order]
    z = [z[i] for i in order]
    ax.scatter(x, y, c=z, s=4, cmap='plasma')
    mini = min(min(x), min(y))
    maxi = max(max(x), max(y))
    ran = (maxi - mini) / 20
    ax.plot([mini - ran, maxi + ran], [mini - ran, maxi + ran], color='grey', linestyle='dashed')
    ax.set_xlim(mini - ran, maxi + ran)
    ax.set_ylim(mini - ran, maxi + ran)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect('equal')
    ax.set_title(title)


def evaluate_trajectory(trajectory_file, checkpoint_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    print(f"Loading checkpoint: {checkpoint_path}")
    calc = SevenNetCalculator(checkpoint_path)
    print(f"Loading trajectory: {trajectory_file}")
    traj = ase.io.read(trajectory_file, index=':')

    dft_energy, dft_forces, dft_stress = [], [], []
    nnp_energy, nnp_forces, nnp_stress = [], [], []
    to_kbar = 1602.1766208

    print("Evaluating structures...")
    for atoms in tqdm(traj):
        atoms.calc = calc
        nnp_energy.append(atoms.get_potential_energy() / len(atoms))
        nnp_forces.append(atoms.get_forces())
        nnp_stress.extend(-1 * atoms.get_stress() * to_kbar)

        # DFT reference keys (plain keys for SevenNet)
        if "energy" in atoms.info:
            dft_energy.append(atoms.info["energy"] / len(atoms))
        if "forces" in atoms.arrays:
            dft_forces.append(atoms.arrays["forces"])
        if "stress" in atoms.info:
            dft_stress.append(-1 * atoms.info["stress"] * to_kbar)

    dft_forces = np.concatenate([f.reshape(-1,) for f in dft_forces]) if dft_forces else np.array([])
    nnp_forces = np.concatenate([f.reshape(-1,) for f in nnp_forces]) if nnp_forces else np.array([])
    dft_stress = np.concatenate([s.reshape(-1,) for s in dft_stress]) if dft_stress else np.array([])
    nnp_stress = np.concatenate([s.reshape(-1,) for s in nnp_stress]) if nnp_stress else np.array([])

    # Metrics
    def rmse(a, b):
        return float(np.sqrt(np.mean((np.array(a) - np.array(b))**2))) if len(a) and len(b) else float("nan")

    energy_rmse = rmse(dft_energy, nnp_energy)
    force_rmse = rmse(dft_forces, nnp_forces)
    stress_rmse = rmse(dft_stress, nnp_stress)

    print(f"\n=== Evaluation Results ===")
    print(f"Energy RMSE: {energy_rmse:.6f} eV/atom")
    print(f"Force RMSE:  {force_rmse:.6f} eV/Å")
    print(f"Stress RMSE: {stress_rmse:.6f} kbar")

    metrics_file = os.path.join(output_dir, 'metrics.txt')
    with open(metrics_file, 'w') as f:
        f.write(f"Energy RMSE: {energy_rmse:.6f} eV/atom\n")
        f.write(f"Force RMSE:  {force_rmse:.6f} eV/Å\n")
        f.write(f"Stress RMSE: {stress_rmse:.6f} kbar\n")

    # 2x2 summary figure
    fig, axs = plt.subplots(2, 2, figsize=(10, 9))
    _density_scatter(
        axs[0, 0],
        dft_energy, nnp_energy,
        "DFT energy (eV/atom)", "SevenNet energy (eV/atom)",
        "Energy"
    )
    _density_scatter(
        axs[0, 1],
        dft_forces, nnp_forces,
        r"DFT force (eV/$\AA$)", r"SevenNet force (eV/$\AA$)",
        "Force"
    )
    _density_scatter(
        axs[1, 0],
        dft_stress, nnp_stress,
        "DFT stress (kbar)", "SevenNet stress (kbar)",
        "Stress"
    )
    axs[1, 1].axis("off")
    axs[1, 1].text(
        0.05, 0.8,
        f"Energy RMSE: {energy_rmse:.4f} eV/atom\n"
        f"Force RMSE:  {force_rmse:.4f} eV/Å\n"
        f"Stress RMSE: {stress_rmse:.4f} kbar",
        fontsize=10
    )
    fig.tight_layout()
    plot_path = os.path.join(output_dir, "summary_2x2.png")
    fig.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved: {plot_path}")
    plt.close(fig)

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
