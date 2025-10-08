# MACE-LAMMPS Integration for MD Simulations

This directory contains tools and scripts for running molecular dynamics (MD) simulations using MACE potentials in LAMMPS, specifically designed for studying proton transport in BaZrO₃.

Based on the official MACE documentation: https://mace-docs.readthedocs.io/en/latest/guide/lammps.html

## Overview

The MACE-LAMMPS interface allows you to leverage LAMMPS's efficient MD engine while using MACE's accurate machine learning potentials. This combination provides:

- High performance through LAMMPS's parallelization
- Accurate forces from MACE models
- Built-in analysis tools for proton transport
- GPU acceleration support

## Prerequisites

### 1. LAMMPS with MACE Support (GPU)

For GPU-accelerated simulations (recommended):

```bash
# Clone LAMMPS with MACE branch
git clone --branch=mace --depth=1 https://github.com/ACEsuit/lammps.git

# Download PyTorch for GPU
wget https://download.pytorch.org/libtorch/cu121/libtorch-shared-with-deps-2.2.0%2Bcu121.zip
unzip libtorch-shared-with-deps-2.2.0+cu121.zip
rm libtorch-shared-with-deps-2.2.0+cu121.zip
mv libtorch libtorch-gpu

# Configure and compile LAMMPS
cd lammps
mkdir build-gpu
cd build-gpu

cmake \
    -D CMAKE_BUILD_TYPE=Release \
    -D CMAKE_INSTALL_PREFIX=$(pwd) \
    -D CMAKE_CXX_STANDARD=17 \
    -D CMAKE_CXX_STANDARD_REQUIRED=ON \
    -D BUILD_MPI=ON \
    -D BUILD_SHARED_LIBS=ON \
    -D PKG_KOKKOS=ON \
    -D Kokkos_ENABLE_CUDA=ON \
    -D CMAKE_CXX_COMPILER=$(pwd)/../lib/kokkos/bin/nvcc_wrapper \
    -D Kokkos_ARCH_AMDAVX=ON \
    -D Kokkos_ARCH_AMPERE100=ON \
    -D CMAKE_PREFIX_PATH=$(pwd)/../../libtorch-gpu \
    -D PKG_ML-MACE=ON \
    ../cmake

make -j 20
make install
```

### 2. LAMMPS with MACE Support (CPU)

For CPU-only installations:

```bash
# Clone LAMMPS
git clone --branch=mace --depth=1 https://github.com/ACEsuit/lammps.git

# Download PyTorch for CPU
wget https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-1.13.0%2Bcpu.zip
unzip libtorch-shared-with-deps-1.13.0+cpu.zip
rm libtorch-shared-with-deps-1.13.0+cpu.zip

# Configure and compile
cd lammps
mkdir build
cd build

cmake -DCMAKE_INSTALL_PREFIX=$(pwd) \
      -D CMAKE_CXX_STANDARD=17 \
      -D CMAKE_CXX_STANDARD_REQUIRED=ON \
      -D BUILD_MPI=ON \
      -D BUILD_OMP=ON \
      -D PKG_OPENMP=ON \
      -D PKG_ML-MACE=ON \
      -D CMAKE_PREFIX_PATH=$(pwd)/../../libtorch \
      ../cmake

make -j 4
make install
```

### 3. Python Dependencies

```bash
pip install numpy matplotlib ase scipy MDAnalysis
pip install mace-torch  # For MACE models
```

### 4. MPI for Parallel Execution

```bash
# Ubuntu/Debian
sudo apt-get install mpich

# macOS
brew install mpich
```

## Directory Structure

```
mace_lammps/
├── convert_to_lammps.py         # Convert structures to LAMMPS format
├── create_lammps_model.py       # Convert MACE models to LAMMPS format
├── mace_md.in                   # LAMMPS input template
├── run_temperature_scan.sh      # Batch MD simulations
├── run_temperature_scan_tsubame.sh  # TSUBAME-specific batch script
├── mace_lammps_interface.py     # Python API for MACE-LAMMPS
├── analyze_lammps_trajectories.py # Analysis tools
└── README.md                    # This file
```

## Quick Start

### 1. Prepare MACE Model for LAMMPS

**IMPORTANT**: You must convert your trained MACE model to LAMMPS format:

```bash
# Convert MACE model to LAMMPS-compatible format
python create_lammps_model.py ../mace_finetune_results/latest/MACE_models/finetuned_MACE.model

# This creates: finetuned_MACE-lammps.pt
```

### 2. Convert Structure to LAMMPS Format

```bash
# Convert CIF file to LAMMPS data format
python convert_to_lammps.py ../optimized_structure.cif -o bzy.data

# For structures without protons
python convert_to_lammps.py structure.cif -o bzy.data --no-protons
```

### 3. Run Single Temperature MD

Create a custom LAMMPS input file based on `mace_md.in`:

```bash
# Replace temperature and steps in template
sed 's/TEMP_REPLACE/800/g' mace_md.in | sed 's/STEPS_REPLACE/100000/g' > md_800K.in

# Run LAMMPS (GPU)
lmp -k on g 1 -sf kk -in md_800K.in

# Run LAMMPS (CPU with MPI)
mpirun -np 4 lmp_mpi -in md_800K.in
```

### 4. Run Temperature Scan

Edit configuration in `run_temperature_scan.sh`:

```bash
# Configuration section
TEMPS=(400 550 700 850 1000)
STEPS=100000  # 50 ps with 0.5 fs timestep
MACE_MODEL="../path/to/mace_model.model"
STRUCTURE="../path/to/structure.cif"
PREPARE_MODEL=true  # Auto-convert MACE model
```

Then run:

```bash
bash run_temperature_scan.sh
```

### 5. Use Python Interface

```python
from mace_lammps_interface import MACELammpsRunner

# Initialize runner
runner = MACELammpsRunner("path/to/mace_model.model", ncores=4)

# Run temperature scan
results = runner.run_temperature_scan(
    "structure.cif",
    temperatures=[400, 600, 800, 1000],
    steps=100000,
    output_dir="lammps_results"
)
```

### 6. Analyze Results

```bash
# Analyze all results in directory
python analyze_lammps_trajectories.py lammps_results/

# Only analyze MSD files (faster)
python analyze_lammps_trajectories.py lammps_results/ --msd-only
```

## TSUBAME Usage

For running on TSUBAME supercomputer:

### 1. Submit Job

```bash
# Submit the TSUBAME-specific script
qsub run_temperature_scan_tsubame.sh
```

### 2. TSUBAME Script Features

- Uses `$T4TMPDIR` for better I/O performance
- Supports GPU acceleration with `-sf gpu` flag
- Automatically copies results back to home directory
- Module loading for LAMMPS environment

### 3. Configuration for TSUBAME

Edit `run_temperature_scan_tsubame.sh`:

```bash
#$ -l node_f=1      # Node type (f_node, h_node, etc.)
#$ -l h_rt=24:00:00 # Runtime limit
USE_GPU=true        # Enable GPU acceleration
NCORES=4            # Number of MPI processes
```

## LAMMPS Input File Details

The template `mace_md.in` includes key settings from official documentation:

```lammps
# Required settings for MACE
units         metal
atom_style    atomic
atom_modify   map yes
newton        on

# MACE potential (with no_domain_decomposition for small systems)
pair_style mace no_domain_decomposition
pair_coeff * * mace_model-lammps.pt Ba Zr O H
```

Key parameters to adjust:

- `timestep`: Default 0.0005 ps (0.5 fs)
- `neighbor`: Cutoff for neighbor list
- `thermo`: Output frequency

## Analysis Outputs

### From LAMMPS simulation:

- `traj_*K.xyz`: Trajectory in XYZ format
- `traj_*K.lammpstrj`: LAMMPS trajectory format
- `msd_proton_*K.dat`: Mean squared displacement data
- `rdf_*K.dat`: Radial distribution functions
- `final_*K.data`: Final configuration

### From analysis scripts:

- `msd_*K_plot.png`: MSD plots with linear fits
- `arrhenius_lammps.png`: Arrhenius plot for activation energy
- `arrhenius_lammps_results.txt`: Numerical results

## Performance Tips

1. **Parallelization**: Use MPI for better performance

   ```bash
   mpirun -np 8 lmp_mpi -in input.in
   ```

2. **GPU acceleration**:

   - For single GPU: `lmp -k on g 1 -sf kk -in input.in`
   - For TSUBAME: Use `-sf gpu` with appropriate module

3. **Neighbor list optimization**: Adjust `neighbor` and `neigh_modify` parameters

4. **Domain decomposition**: For very large systems, you may need to remove `no_domain_decomposition`

## Troubleshooting

### Common Issues:

1. **"pair_style mace not found"**

   - Ensure LAMMPS is compiled with ML-MACE package
   - Check with: `lmp_mpi -h | grep mace`

2. **Model loading errors**

   - Verify MACE model is converted with `create_lammps_model.py`
   - Check element order matches training
   - Ensure model file path is absolute or correct relative path

3. **Memory issues**

   - Reduce system size or use more MPI ranks
   - Use `no_domain_decomposition` for small systems

4. **Poor performance**
   - Check if using MPI correctly
   - Consider GPU version of LAMMPS
   - Optimize neighbor list settings

## Advanced Usage

### Custom Analysis

```python
from analyze_lammps_trajectories import read_lammps_trajectory

# Load trajectory
u = read_lammps_trajectory("bzy.data", "traj_800K.lammpstrj")

# Custom analysis here
```

### Extending the Scripts

The scripts are designed to be modular and extensible:

- `mace_lammps_interface.py`: Add new simulation protocols
- `analyze_lammps_trajectories.py`: Add custom analysis functions
- `mace_md.in`: Modify for different ensembles or constraints

## References

- [Official MACE Documentation](https://mace-docs.readthedocs.io/)
- [MACE-LAMMPS Guide](https://mace-docs.readthedocs.io/en/latest/guide/lammps.html)
- [LAMMPS Documentation](https://docs.lammps.org/)
- [TSUBAME User Guide](https://www.t3.gsic.titech.ac.jp/en)
