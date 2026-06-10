# R1-5 Local Proton Structure and Dynamics

## Reviewer Comment

> Some characterization of the fine-grained proton structure and transport properties must be included; the structural validation provided is insufficient. This will help motivate that the favorable bulk diffusion observed is emerging from the right local dynamics. At least two of the following should be included and compared to short AIMD trajectories: proton residence times near Y versus Zr-rich regions; O-H reorientation correlation times; O-H bond-switching statistics; proton transfer coordinate distributions; O-O distances at successful transfer events; local Y-H trapping/de-trapping rates; fraction of time spent in associated versus non-associated proton configurations.

## Response

We thank the reviewer for this important suggestion. We agree that radial distribution functions alone do not fully validate the local proton dynamics underlying the bulk diffusion coefficients.

In the revised work, we added three local proton-dynamics analyses at 1000 K and compared the NNP-MD trajectories with short AIMD reference trajectories: (i) O-H bond-switching statistics, (ii) proton-transfer coordinate distributions, and (iii) Y-associated versus non-associated proton fractions based on the nearest Y-H distance. The O-H bond switching was evaluated by assigning each proton to its nearest oxygen and counting persistent changes in the nearest-O identity; a reassignment was counted only when the new nearest-O identity persisted for at least 1 ps. This filters transient nearest-neighbor flickering and focuses on chemically sustained O-H reassignment events. The proton-transfer coordinate was defined as the difference between the second-nearest and nearest O-H distances, which measures whether the proton is localized on one oxygen or approaches a shared-transfer geometry. The Y-associated fraction was evaluated using a nearest Y-H distance cutoff of 3.0 Å, which corresponds to the first association peak region in the Y-H RDF and has been verified to be robust under small cutoff variations.

These additional analyses show that the fine-tuned models reproduce the main local proton environments sampled by AIMD, including short O-H bonding distances and finite persistent O-H bond-switching events. They also reveal model-dependent differences in local proton trapping and transfer-coordinate statistics. We have therefore revised the discussion to avoid relying only on bulk diffusion agreement and to state more explicitly that the transport comparison is supported by local structural and dynamic validation, but should not be interpreted as a universal architecture ranking.

The new results are included in the Supporting Information as a local proton-dynamics validation figure and summary table.

## Added Files

- `docs/revision_round1/figures/R1-5/fig_R1-5_local_proton_dynamics_1000K.png`
- `docs/revision_round1/tables/R1-5_local_proton_dynamics_by_trajectory.csv`
- `docs/revision_round1/tables/R1-5_local_proton_dynamics_summary.csv`

## Key Numerical Summary

| Model/reference | Persistent O-H switching rate (H\(^{-1}\) ps\(^{-1}\)) | Y-associated fraction | Mean O-H distance (Å) | Mean transfer coordinate (Å) |
| --- | ---: | ---: | ---: | ---: |
| AIMD | 0.289 ± 0.053 | 0.724 ± 0.103 | 1.016 ± 0.006 | 0.810 ± 0.035 |
| NEP | 0.227 ± 0.014 | 0.636 ± 0.023 | 0.997 ± 0.003 | 0.980 ± 0.011 |
| MACE | 0.232 ± 0.002 | 0.518 ± 0.026 | 1.003 ± <0.001 | 0.941 ± 0.003 |
| SevenNet | 0.240 ± 0.008 | 0.589 ± 0.039 | 0.998 ± 0.002 | 0.983 ± 0.003 |

## Revision Made

- Add a short paragraph in Results and Discussion stating that local proton dynamics were benchmarked against AIMD using O-H bond switching, proton-transfer coordinate distributions, and Y-associated fractions.
- Avoid claiming that exact AIMD and NNP switching rates must match quantitatively, because AIMD and NNP-MD differ in cell size and accessible trajectory length.
- Use these analyses to support local-chemistry validation and to moderate claims about model architecture differences.
