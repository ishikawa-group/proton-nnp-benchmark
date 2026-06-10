# R1-6 Separating NNP Error from DFT and Setup Artifacts

## Reviewer Comment

> More effort should be taken to disentangle error/deviation from experiment attributable to the NNP versus the underlying DFT training data and other setup artifacts. In particular, there is a logical error comparing NNP results directly to experiment without DFT as an intermediate. If, for instance, MACE has lower DFT force and energy errors but gives a diffusion trend slightly farther from experiment, that may reflect DFT error, finite-size error, missing nuclear quantum effects, dopant-ordering artifacts, or experimental-comparison issues, not a failure of MACE. Comparing the fine-tuned data to the unrefined NNP helps provide a picture here, but these competing effects should be enumerated and explored in more detail.

## Response

We thank the reviewer for pointing out this important interpretational issue. We agree that agreement or disagreement with experiment cannot be assigned solely to the NNP architecture. The NNPs are trained to reproduce the underlying DFT reference data, and transport deviations from experiment may also arise from the DFT functional, finite cell size, dopant/proton ordering, classical treatment of the nuclei, absence of nuclear quantum effects, differences between the simulated and experimental compositions or hydration states, and details of the MD workflow.

In the revised manuscript, we have reframed the experimental comparison as an external transport-level reference rather than as a direct measure of NNP correctness. We now avoid statements implying that a model is intrinsically superior or inferior only because its Arrhenius parameters are closer to experiment. Instead, we describe the comparison as a workflow-level benchmark in which static DFT consistency, AIMD-level local structural and proton-dynamics checks, diffusion-regime diagnostics, pre-trained to fine-tuned changes, and experimental transport trends are considered together.

To provide a DFT-level intermediate, we have added and emphasized AIMD-based local proton descriptors before making the comparison to experiment. These include persistent O-H bond-switching statistics, proton-transfer coordinate distributions, and Y-associated versus non-associated proton fractions at 1000 K. This additional comparison tests whether the NNP trajectories reproduce the local proton chemistry sampled by AIMD, rather than relying only on bulk diffusion coefficients.

We have also added or clarified several setup controls that address non-NNP sources of deviation. First, short NVE and NVT/NVE control simulations were analyzed to check energy conservation and thermostat influence. Second, an alternative dopant/proton arrangement control was added to assess whether the 1000 K diffusion coefficient remains in the same range under a different local arrangement. Third, the discussion now explicitly enumerates remaining sources of discrepancy, including DFT functional error, finite-size effects, dopant/proton ordering, missing nuclear quantum effects, experimental-composition differences, and MD-engine differences.

Therefore, the revised interpretation is that static accuracy alone does not determine transport reliability, while the apparent transport behavior should be understood within DFT, setup, workflow, and sampling uncertainties. The comparison with experiment is retained as a useful external transport reference, but it is no longer presented as a direct decomposition of NNP error or as an architecture-only ranking.

## Revision Made

- The experiment comparison is now described as an external transport-level reference, not as a direct proof of NNP correctness.
- The manuscript now uses AIMD-based local proton descriptors as an intermediate validation layer between DFT-labeled training data and experimental transport comparison.
- The discussion now enumerates competing non-NNP error sources, including DFT functional error, finite-size effects, dopant/proton ordering, classical nuclei and missing nuclear quantum effects, experimental-composition differences, thermostat choices, and MD-engine differences.
- Model-failure and architecture-ranking language has been replaced with workflow-level and uncertainty-aware language.
- This response is coordinated with the added controls in R1-2, R1-3, R1-5, and the softened architecture interpretation in R1-7.

## Files and Related Evidence

- R1-2 energy conservation and thermostat control:
  - `docs/revision_round1/figures/R1-2/fig_R1-2_three_model_1ns_nve_energy_drift.png`
  - `docs/revision_round1/figures/R1-2/fig_R1-2_three_model_1ns_nvt_nve_msd.png`
- R1-3 dopant/proton arrangement control:
  - `docs/revision_round1/figures/R1-3/fig_R1-3_dopant_ordering_1000K_diffusion_control.png`
- R1-5 local proton dynamics against AIMD:
  - `docs/revision_round1/figures/R1-5/fig_R1-5_local_proton_dynamics_1000K.png`
  - `docs/revision_round1/tables/R1-5_local_proton_dynamics_summary.csv`
