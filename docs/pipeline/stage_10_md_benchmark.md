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
- `benchmark_matrix.csv`

## Notes
- Use multiple seeds per temperature
- Prefer 900–1200 K for Arrhenius fit
