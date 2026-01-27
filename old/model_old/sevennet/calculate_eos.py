"""
SevenNet EOS (Equation of State) Calculation Script
"""

import os
import argparse
import warnings
import numpy as np
import matplotlib.pyplot as plt
from copy import deepcopy
from tqdm import tqdm
import ase.io
from ase.constraints import UnitCellFilter
from ase.optimize import LBFGS
from ase.calculators.singlepoint import SinglePointCalculator
from sevenn.calculator import SevenNetCalculator

warnings.filterwarnings("ignore")


def atom_cell_relax(atoms, calc, fmax=0.02, steps=1000):
    """Relax structure with cell optimization"""
    atoms.calc = calc
    cf = UnitCellFilter(atoms, hydrostatic_strain=True)
    opt = LBFGS(cf, logfile=None)
    opt.run(fmax=fmax, steps=steps)
    return atoms


def make_eos_structures(relaxed, strain_range=(-0.05, 0.05), num_points=11):
    """Generate strained structures for EOS curve"""
    relaxed.calc = None
    relaxed_cell = relaxed.get_cell()
    relaxed_lat = relaxed_cell.lengths()[0]
    
    eos_structures = []
    for strain in np.linspace(strain_range[0], strain_range[1], num_points):
        strained_lat = relaxed_lat * (1 + strain)
        relaxed.set_cell([strained_lat]*3, scale_atoms=True)
        eos_structures.append(deepcopy(relaxed))
    
    return eos_structures


def calculate_eos_energies(structures, calc):
    """Calculate energies for EOS structures"""
    energies = []
    volumes = []
    
    for atoms in tqdm(structures, desc="Computing energies"):
        atoms.calc = calc
        energies.append(atoms.get_potential_energy())
        volumes.append(atoms.get_volume())
    
    # Convert to relative energies
    rel_energies = np.array(energies) - min(energies)
    
    return rel_energies, volumes


def plot_eos_curve(dft_vol, dft_en, nnp_vol, nnp_en, output_path, model_name='Model'):
    """Plot EOS curve comparison"""
    plt.figure(figsize=(10/2.54, 8/2.54))
    
    plt.plot(dft_vol, dft_en, 'o-', label='DFT', linewidth=2)
    plt.plot(nnp_vol, nnp_en, 's-', label=model_name, linewidth=2)
    
    plt.xlabel(r"Volume ($\rm{\AA}^3$)")
    plt.ylabel("Relative energy (eV)")
    plt.legend()
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"EOS plot saved: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Calculate EOS curve')
    parser.add_argument('--structure', type=str, required=True,
                       help='Input structure file (extxyz with DFT EOS data)')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Model checkpoint path')
    parser.add_argument('--output_dir', type=str, default='./eos_results',
                       help='Output directory')
    parser.add_argument('--fmax', type=float, default=0.02,
                       help='Force convergence criterion')
    parser.add_argument('--strain_range', type=float, nargs=2, default=[-0.05, 0.05],
                       help='Strain range for EOS')
    parser.add_argument('--num_points', type=int, default=11,
                       help='Number of EOS points')
    
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load calculator
    print(f"Loading checkpoint: {args.checkpoint}")
    calc = SevenNetCalculator(args.checkpoint)
    
    # Load and find most stable DFT structure
    print(f"Loading structures: {args.structure}")
    atoms_list = ase.io.read(args.structure, ':')
    
    dft_energies = [at.get_potential_energy() for at in atoms_list]
    most_stable_idx = np.argmin(dft_energies)
    atoms = atoms_list[most_stable_idx]
    
    print(f"Most stable DFT energy: {dft_energies[most_stable_idx] / len(atoms):.6f} eV/atom")
    
    # Relax structure with NNP
    print("\nRelaxing structure with NNP...")
    relaxed = atom_cell_relax(deepcopy(atoms), calc, fmax=args.fmax)
    nnp_energy = relaxed.get_potential_energy() / len(relaxed)
    print(f"NNP relaxed energy: {nnp_energy:.6f} eV/atom")
    
    # Generate EOS structures
    print("\nGenerating EOS structures...")
    eos_structures = make_eos_structures(
        relaxed, 
        strain_range=tuple(args.strain_range),
        num_points=args.num_points
    )
    
    # Calculate energies
    print("Calculating EOS energies...")
    nnp_energies, nnp_volumes = calculate_eos_energies(eos_structures, calc)
    
    # Get DFT EOS data
    dft_energies = []
    dft_volumes = []
    for at in atoms_list:
        dft_energies.append(at.get_potential_energy())
        dft_volumes.append(at.get_volume())
    
    dft_energies = np.array(dft_energies) - min(dft_energies)
    
    # Save EOS structures
    eos_file = os.path.join(args.output_dir, 'eos_structures.extxyz')
    ase.io.write(eos_file, eos_structures)
    print(f"EOS structures saved: {eos_file}")
    
    # Save data
    data_file = os.path.join(args.output_dir, 'eos_data.npz')
    np.savez(data_file,
             dft_volumes=dft_volumes,
             dft_energies=dft_energies,
             nnp_volumes=nnp_volumes,
             nnp_energies=nnp_energies)
    print(f"EOS data saved: {data_file}")
    
    # Plot EOS curve
    model_name = os.path.basename(args.checkpoint).replace('.pth', '')
    plot_path = os.path.join(args.output_dir, 'eos_curve.png')
    plot_eos_curve(dft_volumes, dft_energies, nnp_volumes, nnp_energies, 
                   plot_path, model_name)
    
    print("\n=== EOS calculation completed ===")


if __name__ == '__main__':
    main()
