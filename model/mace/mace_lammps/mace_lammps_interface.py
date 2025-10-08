#!/usr/bin/env python3
"""
Python interface for MACE-LAMMPS MD simulations
Provides high-level API for running and analyzing MACE-LAMMPS simulations
"""

import os
import numpy as np
from lammps import lammps
from ase.io import read, write
import subprocess
import glob


class MACELammpsRunner:
    """
    Interface for running MACE MD simulations in LAMMPS
    """
    
    def __init__(self, mace_model_path, lammps_exec="lmp_mpi", ncores=1):
        """
        Initialize MACE-LAMMPS runner
        
        Args:
            mace_model_path: Path to MACE model file (.pt)
            lammps_exec: LAMMPS executable name/path
            ncores: Number of MPI cores
        """
        self.model_path = os.path.abspath(mace_model_path)
        self.lammps_exec = lammps_exec
        self.ncores = ncores
        self.lmp = None
        
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"MACE model not found: {self.model_path}")
    
    def prepare_structure(self, structure_file, output_data="structure.data"):
        """
        Convert structure to LAMMPS format
        
        Args:
            structure_file: Input structure file (CIF, POSCAR, etc.)
            output_data: Output LAMMPS data file
        
        Returns:
            output_data: Path to created data file
        """
        from convert_to_lammps import create_lammps_data
        return create_lammps_data(structure_file, output_data)
    
    def create_input_script(self, data_file, temperature, steps, output_prefix="md"):
        """
        Create LAMMPS input script
        
        Args:
            data_file: LAMMPS data file
            temperature: Simulation temperature (K)
            steps: Number of MD steps
            output_prefix: Prefix for output files
        
        Returns:
            input_file: Path to created input script
        """
        input_file = f"{output_prefix}_{temperature}K.in"
        
        script = f"""# MACE-LAMMPS MD at {temperature}K
units metal
atom_style atomic
boundary p p p

read_data {data_file}

pair_style mace no_domain_decomposition
pair_coeff * * {self.model_path} Ba Zr O H

neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes

group proton type 4

timestep 0.0005

velocity all create {temperature} {np.random.randint(100000)} dist gaussian

thermo 100
thermo_style custom step time temp ke pe etotal press vol

dump 1 all custom 100 {output_prefix}_{temperature}K.lammpstrj id type x y z vx vy vz
dump 2 all xyz 100 {output_prefix}_{temperature}K.xyz

compute msd_h proton msd
fix msd_out all ave/time 1 1 100 c_msd_h[4] file msd_{temperature}K.dat

fix nvt all nvt temp {temperature} {temperature} 0.1

run 10000  # Equilibration
reset_timestep 0
run {steps}  # Production

write_data final_{temperature}K.data
"""
        
        with open(input_file, 'w') as f:
            f.write(script)
        
        return input_file
    
    def run_simulation(self, input_file, log_file=None):
        """
        Run LAMMPS simulation
        
        Args:
            input_file: LAMMPS input script
            log_file: Output log file (optional)
        
        Returns:
            success: True if simulation completed successfully
        """
        if log_file is None:
            log_file = input_file.replace('.in', '.log')
        
        cmd = []
        if self.ncores > 1:
            cmd.extend(['mpirun', '-np', str(self.ncores)])
        
        cmd.extend([self.lammps_exec, '-in', input_file, '-log', log_file])
        
        print(f"Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        # Check if successful
        if result.returncode == 0 and os.path.exists(log_file):
            with open(log_file, 'r') as f:
                log_content = f.read()
                if "Total wall time" in log_content:
                    print(f"Simulation completed successfully")
                    return True
        
        print(f"Simulation failed - check {log_file}")
        if result.stderr:
            print(f"Error: {result.stderr}")
        return False
    
    def run_temperature_scan(self, structure_file, temperatures, steps=100000, output_dir="lammps_md"):
        """
        Run MD at multiple temperatures
        
        Args:
            structure_file: Input structure file
            temperatures: List of temperatures (K)
            steps: MD steps per temperature
            output_dir: Output directory
        
        Returns:
            results: Dictionary of results
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Convert structure
        data_file = os.path.join(output_dir, "structure.data")
        self.prepare_structure(structure_file, data_file)
        
        results = {}
        
        for temp in temperatures:
            print(f"\n{'='*50}")
            print(f"Running MD at {temp}K")
            print(f"{'='*50}")
            
            # Create temperature directory
            temp_dir = os.path.join(output_dir, f"md_{temp}K")
            os.makedirs(temp_dir, exist_ok=True)
            os.chdir(temp_dir)
            
            # Copy data file
            os.system(f"cp ../{os.path.basename(data_file)} .")
            
            # Create and run simulation
            input_file = self.create_input_script(
                os.path.basename(data_file), temp, steps, "md"
            )
            
            success = self.run_simulation(input_file)
            
            if success:
                results[temp] = {
                    'status': 'completed',
                    'trajectory': f"md_{temp}K.xyz",
                    'msd_file': f"msd_{temp}K.dat",
                    'final_data': f"final_{temp}K.data"
                }
            else:
                results[temp] = {'status': 'failed'}
            
            os.chdir('../..')
        
        return results
    
    def extract_msd_data(self, msd_file):
        """
        Extract MSD data from LAMMPS output
        
        Args:
            msd_file: Path to MSD file
        
        Returns:
            time, msd: Arrays of time and MSD values
        """
        data = np.loadtxt(msd_file, skiprows=2)
        time = data[:, 0] * 0.0005  # timestep to ps
        msd = data[:, 1]  # 4th component is total MSD
        return time, msd
    
    def calculate_diffusion_coefficient(self, msd_file, fit_range=(10, 40)):
        """
        Calculate diffusion coefficient from MSD
        
        Args:
            msd_file: Path to MSD file
            fit_range: Time range for linear fit (ps)
        
        Returns:
            D: Diffusion coefficient (cm²/s)
        """
        time, msd = self.extract_msd_data(msd_file)
        
        # Select fitting range
        mask = (time >= fit_range[0]) & (time <= fit_range[1])
        
        if np.sum(mask) < 2:
            print(f"Insufficient data points in fit range {fit_range}")
            return None
        
        # Linear fit: MSD = 6*D*t
        coeffs = np.polyfit(time[mask], msd[mask], 1)
        slope = coeffs[0]  # Å²/ps
        
        # Convert to cm²/s
        D = slope / 6.0 * 1e-8
        
        return D


class MACELammpsAnalyzer:
    """
    Analyze MACE-LAMMPS simulation results
    """
    
    def __init__(self, results_dir):
        """
        Initialize analyzer
        
        Args:
            results_dir: Directory containing LAMMPS results
        """
        self.results_dir = results_dir
    
    def get_temperatures(self):
        """Get list of simulated temperatures"""
        temp_dirs = glob.glob(os.path.join(self.results_dir, "md_*K"))
        temps = []
        for d in temp_dirs:
            temp = int(os.path.basename(d).replace("md_", "").replace("K", ""))
            temps.append(temp)
        return sorted(temps)
    
    def analyze_diffusion(self, fit_range=(10, 40)):
        """
        Analyze diffusion coefficients at all temperatures
        
        Args:
            fit_range: Time range for MSD fitting (ps)
        
        Returns:
            results: Dictionary with temperature and diffusion data
        """
        temps = self.get_temperatures()
        results = {'temperature': [], 'diffusion': []}
        
        runner = MACELammpsRunner("dummy")  # Just for analysis methods
        
        for temp in temps:
            msd_file = os.path.join(self.results_dir, f"md_{temp}K", f"msd_{temp}K.dat")
            
            if os.path.exists(msd_file):
                D = runner.calculate_diffusion_coefficient(msd_file, fit_range)
                if D is not None:
                    results['temperature'].append(temp)
                    results['diffusion'].append(D)
                    print(f"{temp}K: D = {D:.2e} cm²/s")
        
        return results
    
    def plot_arrhenius(self, results, output_file="arrhenius.png"):
        """
        Create Arrhenius plot
        
        Args:
            results: Dictionary from analyze_diffusion()
            output_file: Output plot file
        """
        import matplotlib.pyplot as plt
        
        temps = np.array(results['temperature'])
        D_values = np.array(results['diffusion'])
        
        # Arrhenius plot
        inv_T = 1000 / temps  # 1000/T for better scale
        ln_D = np.log(D_values)
        
        # Linear fit
        coeffs = np.polyfit(inv_T, ln_D, 1)
        fit_line = np.poly1d(coeffs)
        
        # Calculate activation energy (eV)
        # ln(D) = ln(D0) - Ea/(kB*T)
        # slope = -Ea/kB * 1000
        Ea_eV = -coeffs[0] * 8.617e-5 * 1000  # kB in eV/K
        
        plt.figure(figsize=(8, 6))
        plt.plot(inv_T, ln_D, 'o', markersize=10, label='MD data')
        plt.plot(inv_T, fit_line(inv_T), 'r--', 
                label=f'Fit: Ea = {Ea_eV:.3f} eV')
        
        plt.xlabel('1000/T (K⁻¹)', fontsize=14)
        plt.ylabel('ln(D) [D in cm²/s]', fontsize=14)
        plt.title('Arrhenius Plot - MACE-LAMMPS', fontsize=16)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300)
        print(f"Arrhenius plot saved to {output_file}")
        
        return Ea_eV


def main():
    """Example usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description='MACE-LAMMPS interface')
    parser.add_argument('action', choices=['run', 'analyze'], 
                       help='Action to perform')
    parser.add_argument('--model', help='MACE model path')
    parser.add_argument('--structure', help='Structure file')
    parser.add_argument('--temps', nargs='+', type=int, 
                       default=[400, 550, 700, 850, 1000],
                       help='Temperatures to simulate')
    parser.add_argument('--steps', type=int, default=100000,
                       help='MD steps')
    parser.add_argument('--ncores', type=int, default=4,
                       help='Number of MPI cores')
    parser.add_argument('--results-dir', default='lammps_md',
                       help='Results directory')
    
    args = parser.parse_args()
    
    if args.action == 'run':
        if not args.model or not args.structure:
            parser.error("--model and --structure required for 'run'")
        
        runner = MACELammpsRunner(args.model, ncores=args.ncores)
        results = runner.run_temperature_scan(
            args.structure, args.temps, args.steps, args.results_dir
        )
        
        print("\nSimulation Summary:")
        for temp, res in results.items():
            print(f"  {temp}K: {res['status']}")
    
    elif args.action == 'analyze':
        analyzer = MACELammpsAnalyzer(args.results_dir)
        results = analyzer.analyze_diffusion()
        
        if len(results['temperature']) > 2:
            Ea = analyzer.plot_arrhenius(results)
            print(f"\nActivation energy: {Ea:.3f} eV")


if __name__ == "__main__":
    main()
