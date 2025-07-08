import numpy as np
import matplotlib.pyplot as plt
import MDAnalysis as mda
from MDAnalysis.analysis import rdf
import json
from pathlib import Path
from ase.io import read, write


def convert_dft_trajectory(dft_dir, output_file):
    """Convert DFT trajectory to XYZ format"""
    
    dft_path = Path(dft_dir)
    
    # Try different VASP files in priority order
    vasp_files = ['OUTCAR', 'XDATCAR', 'vasprun.xml']
    
    for vasp_file in vasp_files:
        file_path = dft_path / vasp_file
        if file_path.exists():
            try:
                print(f"Converting {vasp_file} to XYZ...")
                
                if vasp_file == 'OUTCAR':
                    atoms_list = read(str(file_path), index=':', format='vasp-out')
                else:
                    atoms_list = read(str(file_path), index=':')
                
                write(output_file, atoms_list, format='xyz')
                print(f"Successfully converted {len(atoms_list)} frames to {output_file}")
                return True
                
            except Exception as e:
                print(f"Failed to convert {vasp_file}: {e}")
                continue
    
    print("No VASP trajectory files found in", dft_dir)
    return False

def calculate_rdf(trajectory_file, species1, species2, rmax=6.0, nbins=300):
    """Calculate RDF using MDAnalysis"""
    u = mda.Universe(trajectory_file)
    
    if species1 == species2:
        group1 = group2 = u.select_atoms(f'name {species1}')
    else:
        group1 = u.select_atoms(f'name {species1}')
        group2 = u.select_atoms(f'name {species2}')
    
    rdf_analysis = rdf.InterRDF(group1, group2, nbins=nbins, range=(0.0, rmax))
    rdf_analysis.run()
    
    return rdf_analysis.bins, rdf_analysis.rdf

def calculate_coordination_number(r, g_r, r_min, r_max):
    """Calculate coordination number by integration"""
    mask = (r >= r_min) & (r <= r_max)
    dr = r[1] - r[0]
    integrand = g_r[mask] * r[mask]**2
    return 4 * np.pi * np.trapz(integrand, dx=dr)

def analyze_model(trajectory_file, model_name):
    """Analyze single model trajectory"""
    print(f"Analyzing {model_name}...")
    
    pairs = [('O', 'O'), ('Y', 'O'), ('H', 'O')]
    coord_ranges = {
        'O-O': (2.5, 3.2),
        'Y-O': (2.0, 2.8), 
        'H-O': (0.8, 1.2)
    }
    
    results = {}
    
    for species1, species2 in pairs:
        pair_name = f"{species1}-{species2}"
        
        try:
            r, g_r = calculate_rdf(trajectory_file, species1, species2)
            r_min, r_max = coord_ranges[pair_name]
            coord = calculate_coordination_number(r, g_r, r_min, r_max)
            
            results[pair_name] = {
                'r': r,
                'rdf': g_r,
                'coordination': coord
            }
            
            print(f"  {pair_name}: coordination = {coord:.2f}")
            
        except Exception as e:
            print(f"  Failed {pair_name}: {e}")
    
    return results

def plot_rdf_comparison(all_results, output_dir):
    """Create three-panel RDF comparison plot"""
    plt.rcParams.update({
        'font.size': 12,
        'font.family': 'Arial',
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight'
    })
    
    colors = {
        'DFT': '#000000',
        'CHGNet': '#1f77b4', 
        'MACE': '#ff7f0e',
        'MatterSim': '#2ca02c'
    }
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    panels = [
        ('O-O', 'O-O RDF', (1.5, 6.0), (0, 4.0), 2.82),
        ('Y-O', 'Y-O RDF', (1.8, 4.0), (0, 3.0), 2.35),
        ('H-O', 'H-O RDF', (0.5, 3.0), (0, 8.0), 0.98)
    ]
    
    for idx, (pair, title, xlim, ylim, peak_pos) in enumerate(panels):
        ax = axes[idx]
        
        for model_name, model_data in all_results.items():
            if pair in model_data:
                r = model_data[pair]['r']
                rdf_data = model_data[pair]['rdf']
                
                linewidth = 2.5 if model_name == 'DFT' else 1.5
                ax.plot(r, rdf_data, color=colors[model_name], 
                       linewidth=linewidth, label=model_name)
        
        ax.set_xlabel('Distance (Å)')
        ax.set_ylabel('g(r)')
        ax.set_title(f'({chr(97+idx)}) {title}')
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.grid(True, alpha=0.3)
        
        ax.axvline(x=peak_pos, color='red', linestyle='--', alpha=0.6)
        ax.text(peak_pos + 0.1, ylim[1] * 0.9, f'{peak_pos} Å', 
               fontsize=10, color='red')
        
        if idx == 0:
            ax.legend(fontsize=10)
    
    plt.tight_layout()
    
    output_path = Path(output_dir) / "rdf_comparison.png"
    plt.savefig(output_path, dpi=300)
    print(f"Saved plot to {output_path}")
    
    return fig

def save_results(all_results, output_dir):
    """Save coordination numbers to JSON"""
    coord_data = {}
    for model_name, model_data in all_results.items():
        coord_data[model_name] = {}
        for pair_name, pair_data in model_data.items():
            coord_data[model_name][pair_name] = float(pair_data['coordination'])
    
    output_path = Path(output_dir) / "coordination_numbers.json"
    with open(output_path, 'w') as f:
        json.dump(coord_data, f, indent=2)
    
    print(f"Saved results to {output_path}")
    
    # Print summary
    print("\nCoordination Numbers Summary:")
    print("=" * 50)
    print(f"{'Model':<12} {'O-O':<8} {'Y-O':<8} {'H-O':<8}")
    print("-" * 50)
    
    for model_name, coord_dict in coord_data.items():
        oo = coord_dict.get('O-O', 0)
        yo = coord_dict.get('Y-O', 0) 
        ho = coord_dict.get('H-O', 0)
        print(f"{model_name:<12} {oo:<8.2f} {yo:<8.2f} {ho:<8.2f}")

def main():
    """Main analysis function"""
    # Configuration: modify these paths as needed
    trajectories = {
        'DFT': 'data/dft/trajectory.xyz',
        'CHGNet': 'data/chgnet/trajectory.xyz',
        'MACE': 'data/mace/trajectory.xyz',
        'MatterSim': 'data/mattersim/trajectory.xyz'
    }
    
    output_dir = "figures/validation/structural/"
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Check and convert DFT trajectory if needed
    dft_xyz = trajectories['DFT']
    if not Path(dft_xyz).exists():
        print("DFT XYZ trajectory not found, attempting conversion...")
        dft_dir = Path(dft_xyz).parent
        if convert_dft_trajectory(dft_dir, dft_xyz):
            print("DFT conversion successful!")
        else:
            print("DFT conversion failed, will skip DFT analysis")
    
    # Analyze all models
    all_results = {}
    for model_name, trajectory_file in trajectories.items():
        if Path(trajectory_file).exists():
            all_results[model_name] = analyze_model(trajectory_file, model_name)
        else:
            print(f"Warning: {trajectory_file} not found, skipping {model_name}")
    
    if not all_results:
        print("No trajectory files found! Check your file paths.")
        return
    
    # Generate plots and save results
    plot_rdf_comparison(all_results, output_dir)
    save_results(all_results, output_dir)
    
    print("\nRDF analysis complete!")

if __name__ == "__main__":
    main()