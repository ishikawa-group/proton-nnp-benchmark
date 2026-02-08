# mdkit

Local postprocessing utilities for MD outputs (NEP/GPUMD, MACE-LAMMPS, SevenNet-LAMMPS).

## Layout

```
mdkit/
  scripts/
    gpumd/
      run_00_gpumd_plots.sh
      run_01_arrhenius.py
      run_02_rdf_plot.py
    macemd/
      run_01_lammps_rdf_plot.py
      run_02_lammps_msd.py
    sevennetmd/
      run_01_lammps_rdf_plot.py
      run_02_lammps_msd.py
    plt_scripts/        # plotting scripts
```

## Notes

- `plt_scripts/` is kept as-is to avoid breaking upstream paths.
- `run_00_gpumd_plots.sh` assumes `gpumdkit.sh` is available in PATH.
- LAMMPS outputs (`msd.dat`, `rdf.dat`) require the LAMMPS-specific scripts.

## Usage

### GPUMD plots (if GPUMDkit is available)

```bash
qsub scripts/gpumd/run_00_gpumd_plots.sh /path/to/gpumd/output
```

### Arrhenius fit (GPUMD)

```bash
python scripts/gpumd/run_01_arrhenius.py --input diffusion_coeffs.txt
```

### RDF plot (GPUMD rdf.out)

```bash
python scripts/gpumd/run_02_rdf_plot.py --input rdf.out --output rdf.png
```

### RDF plot (LAMMPS rdf.dat)

```bash
python scripts/macemd/run_01_lammps_rdf_plot.py --input rdf.dat --output rdf_lammps.png
```

### Diffusion coefficient (LAMMPS msd.dat)

```bash
python scripts/macemd/run_02_lammps_msd.py --input msd.dat --timestep_fs 0.5
```
