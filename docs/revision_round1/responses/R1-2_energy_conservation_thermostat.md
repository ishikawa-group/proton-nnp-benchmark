# R1-2 Energy Conservation and Thermostat Effect

## Reviewer Comment

> Energy conservation should be validated with a NVE simulation and it should be shown that the thermostat does not materially affect diffusion.

## Response

We thank the reviewer for pointing out this important validation step. To test numerical stability and the possible influence of thermostatting, we performed additional paired NVT/NVE validation trajectories at 1000 K using the same \(4\times4\times4\) BZY cell and the same 0.5 fs time step as in the production simulations. These validation calculations were performed for all three production workflows: NEP/GPUMD, MACE/LAMMPS, and SevenNet/LAMMPS. For each workflow, three independent validation trajectories were generated, resulting in a total of nine paired NVT/NVE trajectories.

The NVE trajectories were initialized from equilibrated NVT configurations and propagated for 1 ns. Across the nine paired validation trajectories, the mean NVE total-energy drift was \(0.0076 \pm 0.0012\) meV atom\(^{-1}\) ps\(^{-1}\), and the NVE total-energy range was \(8.2 \pm 1.3\) meV atom\(^{-1}\). These values indicate stable energy-conserving dynamics over the validation timescale.

We also compared proton mean-square displacement (MSD) curves from paired NVT and NVE trajectories using the same 100 ps MSD correlation setting as in the production diffusion analysis. The fitted proton MSD slopes were \(1.59 \pm 0.22\) \(\AA^2\) ps\(^{-1}\) for NVT and \(1.82 \pm 0.24\) \(\AA^2\) ps\(^{-1}\) for NVE, corresponding to an average NVE/NVT slope difference of \(16 \pm 23\)% across the paired runs. The ensemble spread is comparable to the trajectory-to-trajectory uncertainty, indicating that the thermostat does not qualitatively change the proton mobility on this validation timescale.

We have added the NVE total-energy drift and NVT/NVE MSD comparison to the Supporting Information and added a short discussion in the revised manuscript. We emphasize that these validation trajectories are used as numerical controls; the production diffusion coefficients and Arrhenius analysis remain based on the production NVT protocol.

## SI Figure/Table Materials

- Energy-drift figure: `docs/revision_round1/figures/R1-2/fig_R1-2_three_model_1ns_nve_energy_drift.png`
- NVT/NVE MSD comparison: `docs/revision_round1/figures/R1-2/fig_R1-2_three_model_1ns_nvt_nve_msd.png`
- Per-trajectory summary table: `docs/revision_round1/tables/R1-2_nve_1ns_grouped_validation_summary.csv`
- Ensemble summary table: `docs/revision_round1/tables/R1-2_nve_1ns_grouped_validation_ensemble_summary.csv`

## Numerical Summary

| Quantity | Mean | Standard deviation | Number of paired trajectories |
| --- | ---: | ---: | ---: |
| NVE energy drift | 0.0076 meV atom\(^{-1}\) ps\(^{-1}\) | 0.0012 meV atom\(^{-1}\) ps\(^{-1}\) | 9 |
| NVE energy range | 8.2 meV atom\(^{-1}\) | 1.3 meV atom\(^{-1}\) | 9 |
| NVT MSD slope | 1.59 \(\AA^2\) ps\(^{-1}\) | 0.22 \(\AA^2\) ps\(^{-1}\) | 9 |
| NVE MSD slope | 1.82 \(\AA^2\) ps\(^{-1}\) | 0.24 \(\AA^2\) ps\(^{-1}\) | 9 |
| NVE minus NVT slope change | 16% | 23% | 9 |

