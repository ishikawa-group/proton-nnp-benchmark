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

## 2. Required Benchmark Metrics

These metrics are the mandatory comparison set for this project.

### A. Static Accuracy (single-point vs DFT)

- Energy MAE/RMSE (meV/atom)
- Force MAE/RMSE (eV/Angstrom)
- Stress MAE (GPa, required when discussing cell/pressure behavior)

Notes:

- Report on a held-out test set and keep the same split for all models.
- Provide both overall values and per-temperature subsets when possible.

### B. MD Structural and Transport Consistency (AIMD vs NNP-MD)

- RDF g(r): peak position and peak height deviations
- MSD(t) and diffusion coefficient D(T)
- Arrhenius fit from D(T): ln(D) vs 1/T to extract Ea
- Key bond-length distribution (especially O-H)
- Coordination-number distribution (for relevant local environments)

Scripts:

- `src/simulation/03_mace_md/plot_msd.py`
- `src/simulation/03_mace_md/plot_diffusion.py`
- `src/simulation/03_mace_md/analyze_rdf.py`

### C. Stability and Practical Usability

- Long-run stability (whether MD crashes: atom overlap, energy blow-up)
- Stable trajectory length before failure (steps or ps)
- Runtime cost (steps/s or ns/day)
- Resource usage (GPU memory, device type)

---

## 3. Optional (Nice-to-Have) Metrics

- Transfer count and waiting-time statistics
- Reorientation vs transfer ratios (if tracked)
- Energy drift and temperature stability diagnostics

Recommendation:

- Use 900-1200 K for main Arrhenius fit.
- Use 500-700 K mainly for structural comparison unless hop statistics are sufficient.

---

## 4. Output Layout

Suggested structure:

- `result/<model>/md/` for raw MD output
- `result/<model>/analysis/` for plots and summary files

Required summary tables:

- `result/benchmark/table_01_static_accuracy.csv`
- `result/benchmark/table_02_md_behavior_and_cost.csv`
- `result/benchmark/arrhenius_parameters.txt`

Optional summary tables:

- `result/benchmark/diffusion_coefficients.txt`

---

## 5. Reporting Notes

- Always report temperature grid and MD length for each model.
- Report error bars from multiple seeds where available.
- For low-temperature points with insufficient hops, mark as excluded from Arrhenius fitting.
- Report Arrhenius fitting range (recommended: 900-1200 K), R^2, and uncertainty of Ea.
