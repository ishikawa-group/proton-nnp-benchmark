# Stage 10: MLMD + Benchmark

Status: TODO

This stage reuses existing MD scripts and analysis tools.

## Inputs
- Finetuned model checkpoints/potentials
- Consistent MD settings (NVT, 0.5 fs, 500–1200 K)

## Existing Scripts (do not modify)
- SevenNet deploy: `src/simulation/04_sevennet_md/deploy_lammps.sh`
- MACE analysis: `src/simulation/03_mace_md/analyze_proton_diffusion.py`

## Required Outputs
- `result/<model>/md/` trajectories
- `result/<model>/analysis/` plots
- `result/benchmark/table_01_static_accuracy.csv`
- `result/benchmark/table_02_md_behavior_and_cost.csv`
- `result/benchmark/arrhenius_parameters.txt`

## Required Metrics
- Energy MAE/RMSE (meV/atom)
- Force MAE/RMSE (eV/Angstrom)
- Stress MAE (GPa, when relevant)
- RDF g(r): peak position and peak height
- MSD(t) and diffusion coefficient D(T)
- Arrhenius Ea from ln(D) vs 1/T fit
- Key bond-length and coordination-number distributions
- Long-run MD stability (crash/failure tracking)
- Runtime cost (steps/s or ns/day) and resource usage

## Notes
- Use multiple seeds per temperature
- Prefer 900–1200 K for Arrhenius fit
- Report fitting range, R^2, and Ea uncertainty
