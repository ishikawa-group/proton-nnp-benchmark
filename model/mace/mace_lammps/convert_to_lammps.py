#!/usr/bin/env python3
"""
Convert ASE structure to LAMMPS format for MACE simulations
"""

from ase.io import read
import numpy as np
import argparse


def create_lammps_data(structure_file, output_file="bzy.data", add_protons=True):
    """
    Convert CIF/other structure formats to LAMMPS data file
    
    Args:
        structure_file: Path to structure file (CIF, POSCAR, etc.)
        output_file: Output LAMMPS data file name
        add_protons: Whether the structure contains protons
    
    Returns:
        output_file: Path to created LAMMPS data file
    """
    atoms = read(structure_file)
    
    # Define element types in consistent order for MACE
    if add_protons:
        species = ['Ba', 'Zr', 'O', 'H']
    else:
        species = ['Ba', 'Zr', 'O']
    
    # Create type mapping
    type_map = {s: i+1 for i, s in enumerate(species)}
    
    # Get atom types
    atom_types = []
    for atom in atoms:
        if atom.symbol in type_map:
            atom_types.append(type_map[atom.symbol])
        else:
            raise ValueError(f"Unknown element: {atom.symbol}")
    
    with open(output_file, 'w') as f:
        # Header
        f.write("BaZrO3 structure for MACE-LAMMPS\n\n")
        f.write(f"{len(atoms)} atoms\n")
        f.write(f"{len(species)} atom types\n\n")
        
        # Box dimensions
        cell = atoms.get_cell()
        
        # Check if cell is orthorhombic or triclinic
        is_ortho = (cell[0,1] == 0 and cell[0,2] == 0 and 
                    cell[1,0] == 0 and cell[1,2] == 0 and
                    cell[2,0] == 0 and cell[2,1] == 0)
        
        if is_ortho:
            # Orthorhombic cell
            f.write(f"0.0 {cell[0,0]:.6f} xlo xhi\n")
            f.write(f"0.0 {cell[1,1]:.6f} ylo yhi\n")
            f.write(f"0.0 {cell[2,2]:.6f} zlo zhi\n\n")
        else:
            # Triclinic cell
            xlo = 0.0
            xhi = cell[0,0]
            ylo = 0.0
            yhi = cell[1,1]
            zlo = 0.0
            zhi = cell[2,2]
            xy = cell[1,0]
            xz = cell[2,0]
            yz = cell[2,1]
            
            f.write(f"{xlo:.6f} {xhi:.6f} xlo xhi\n")
            f.write(f"{ylo:.6f} {yhi:.6f} ylo yhi\n")
            f.write(f"{zlo:.6f} {zhi:.6f} zlo zhi\n")
            f.write(f"{xy:.6f} {xz:.6f} {yz:.6f} xy xz yz\n\n")
        
        # Masses section
        f.write("Masses\n\n")
        masses = {'Ba': 137.327, 'Zr': 91.224, 'O': 15.999, 'H': 1.008}
        for i, s in enumerate(species):
            f.write(f"{i+1} {masses[s]}\n")
        
        # Atoms section
        f.write("\nAtoms # atomic\n\n")
        for i in range(len(atoms)):
            pos = atoms.positions[i]
            f.write(f"{i+1} {atom_types[i]} {pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}\n")
    
    print(f"Created LAMMPS data file: {output_file}")
    print(f"  Number of atoms: {len(atoms)}")
    print(f"  Cell dimensions: {cell[0,0]:.2f} x {cell[1,1]:.2f} x {cell[2,2]:.2f} Å")
    print(f"  Elements: {', '.join(species)}")
    
    return output_file


def main():
    parser = argparse.ArgumentParser(description='Convert structure to LAMMPS format')
    parser.add_argument('structure', help='Input structure file (CIF, POSCAR, etc.)')
    parser.add_argument('-o', '--output', default='bzy.data', help='Output LAMMPS data file')
    parser.add_argument('--no-protons', action='store_true', help='Structure does not contain protons')
    
    args = parser.parse_args()
    
    create_lammps_data(args.structure, args.output, add_protons=not args.no_protons)


if __name__ == "__main__":
    main()
