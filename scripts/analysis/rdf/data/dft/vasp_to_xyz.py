from ase.io import read, write
from pathlib import Path
import sys

def convert_outcar_to_xyz(outcar_file, output_file):
    """Convert VASP OUTCAR to XYZ trajectory"""
    try:
        print(f"Reading {outcar_file}...")
        atoms_list = read(outcar_file, index=':', format='vasp-out')
        
        print(f"Found {len(atoms_list)} frames")
        write(output_file, atoms_list, format='xyz')
        
        print(f"Successfully converted to {output_file}")
        return True
        
    except Exception as e:
        print(f"Error converting OUTCAR: {e}")
        return False

def convert_xdatcar_to_xyz(xdatcar_file, output_file):
    """Convert VASP XDATCAR to XYZ trajectory"""
    try:
        print(f"Reading {xdatcar_file}...")
        atoms_list = read(xdatcar_file, index=':')
        
        print(f"Found {len(atoms_list)} frames")
        write(output_file, atoms_list, format='xyz')
        
        print(f"Successfully converted to {output_file}")
        return True
        
    except Exception as e:
        print(f"Error converting XDATCAR: {e}")
        return False

def convert_vasprun_to_xyz(vasprun_file, output_file):
    """Convert VASP vasprun.xml to XYZ trajectory"""
    try:
        print(f"Reading {vasprun_file}...")
        atoms_list = read(vasprun_file, index=':')
        
        print(f"Found {len(atoms_list)} frames")
        write(output_file, atoms_list, format='xyz')
        
        print(f"Successfully converted to {output_file}")
        return True
        
    except Exception as e:
        print(f"Error converting vasprun.xml: {e}")
        return False

def auto_convert_vasp(input_dir, output_file):
    """Automatically find and convert VASP files"""
    input_path = Path(input_dir)
    
    # Priority order for VASP files
    vasp_files = [
        ('OUTCAR', convert_outcar_to_xyz),
        ('XDATCAR', convert_xdatcar_to_xyz), 
        ('vasprun.xml', convert_vasprun_to_xyz)
    ]
    
    for filename, converter_func in vasp_files:
        file_path = input_path / filename
        if file_path.exists():
            print(f"Found {filename}, attempting conversion...")
            if converter_func(str(file_path), output_file):
                return True
    
    print("No VASP trajectory files found!")
    print("Looking for: OUTCAR, XDATCAR, vasprun.xml")
    return False

def convert_other_dft_codes(input_file, output_file):
    """Convert other DFT codes to XYZ"""
    input_path = Path(input_file)
    
    # Detect format by file extension/name
    if 'cp2k' in input_file.lower() or input_file.endswith('.xyz'):
        # CP2K trajectory
        try:
            atoms_list = read(input_file, index=':')
            write(output_file, atoms_list, format='xyz')
            print(f"Converted CP2K trajectory: {len(atoms_list)} frames")
            return True
        except Exception as e:
            print(f"Error converting CP2K file: {e}")
            return False
    
    elif 'pwscf' in input_file.lower() or input_file.endswith('.out'):
        # Quantum ESPRESSO
        try:
            atoms_list = read(input_file, index=':')
            write(output_file, atoms_list, format='xyz')
            print(f"Converted QE trajectory: {len(atoms_list)} frames")
            return True
        except Exception as e:
            print(f"Error converting QE file: {e}")
            return False
    
    else:
        # Generic attempt
        try:
            atoms_list = read(input_file, index=':')
            write(output_file, atoms_list, format='xyz')
            print(f"Converted trajectory: {len(atoms_list)} frames")
            return True
        except Exception as e:
            print(f"Error converting file: {e}")
            return False

def batch_convert_dft():
    """Batch convert all DFT trajectories"""
    
    # Define conversion tasks
    conversions = [
        {
            'input_dir': 'data/dft/',
            'output_file': 'data/dft/trajectory.xyz',
            'description': 'DFT (VASP)'
        }
    ]
    
    print("Batch DFT trajectory conversion")
    print("=" * 40)
    
    for task in conversions:
        print(f"\nConverting {task['description']}...")
        
        # Create output directory
        output_path = Path(task['output_file'])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert
        success = auto_convert_vasp(task['input_dir'], task['output_file'])
        
        if success:
            print(f"✓ {task['description']} conversion completed")
        else:
            print(f"✗ {task['description']} conversion failed")

def main():
    """Main conversion function"""
    
    if len(sys.argv) == 1:
        # No arguments - run batch conversion
        batch_convert_dft()
        
    elif len(sys.argv) == 3:
        # Two arguments - convert specific file
        input_file = sys.argv[1]
        output_file = sys.argv[2]
        
        input_path = Path(input_file)
        
        if input_path.is_dir():
            # Directory - look for VASP files
            auto_convert_vasp(input_file, output_file)
        else:
            # Single file
            if any(vasp_file in input_file for vasp_file in ['OUTCAR', 'XDATCAR', 'vasprun']):
                # VASP file
                if 'OUTCAR' in input_file:
                    convert_outcar_to_xyz(input_file, output_file)
                elif 'XDATCAR' in input_file:
                    convert_xdatcar_to_xyz(input_file, output_file)
                elif 'vasprun' in input_file:
                    convert_vasprun_to_xyz(input_file, output_file)
            else:
                # Other DFT codes
                convert_other_dft_codes(input_file, output_file)
    
    else:
        print("Usage:")
        print("  python vasp_to_xyz.py                          # Batch convert")
        print("  python vasp_to_xyz.py input_file output.xyz    # Convert specific file")
        print("  python vasp_to_xyz.py input_dir/ output.xyz    # Auto-find VASP files")
        print("\nExamples:")
        print("  python vasp_to_xyz.py OUTCAR trajectory.xyz")
        print("  python vasp_to_xyz.py XDATCAR trajectory.xyz") 
        print("  python vasp_to_xyz.py data/dft/ data/dft/trajectory.xyz")

if __name__ == "__main__":
    main()