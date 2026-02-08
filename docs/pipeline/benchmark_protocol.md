# Benchmark Protocol

This document defines the benchmark metrics and analysis outputs for BYZ proton diffusion across VASP/NEP/SevenNet/MACE.

---

## 1. MD Configuration (Benchmark-Consistent)

- Ensemble: NVT
- Time step: 0.5 fs
- Thermostat: consistent type and parameters across all models
- Temperatures: 500-1200 K (same grid as AIMD)
- Seeds: multiple seeds for MLMD to reduce statistical variance

Output per run:

- `traj.extxyz`
- `thermo.log`

---

## 2. Core Metrics

### A. Diffusion (Primary)

- MSD(t) for each seed
- Diffusion coefficient D(T) from linear fit in the diffusive regime
- Arrhenius fit: ln(D) vs 1/T to extract activation energy Ea

Scripts:
- `src/simulation/03_mace_md/plot_msd.py`
- `src/simulation/03_mace_md/plot_diffusion.py`
- `src/simulation/03_mace_md/plot_arrhenius.py`

Recommendation:

- Use 900-1200 K for main Arrhenius fit
- 500-700 K data used for structural comparison unless enough hop events

### B. Mechanism Statistics

- Transfer count per time
- Waiting time distribution
- Reorientation vs transfer ratios (if reorientation is tracked)

### C. Structural Consistency

- RDF: O-O, O-H, H...O
- O-H bond length distribution
- Hydrogen bond angle distribution

Script:
- `src/simulation/analyze_rdf.py`
### D. Stability and Efficiency

- Energy drift
- Temperature stability
- Walltime performance (ns/day) for each model

---

## 3. Output Layout

Suggested structure:

- `result/<model>/md/` for raw MD output
- `result/<model>/analysis/` for plots and summary files

Summary tables:

- `benchmark_matrix.csv` (RMSE, D(T), Ea, stability)
- `diffusion_coefficients.txt`
- `arrhenius_parameters.txt`

---

## 4. Reporting Notes

- Always report temperature grid and MD length for each model
- Report error bars from multiple seeds
- For any low-temperature points with insufficient hops, mark as not used in Arrhenius fit
