# Reviewer 2 Comments and Action Plan

## Overall Assessment

Reviewer 2 considers the case study relevant and the comparison of fine-tuned foundational machine-learned interatomic potentials interesting. However, the reviewer argues that the current manuscript does not yet provide enough methodological detail or statistical support for the central claim that static benchmark errors are insufficient for predicting transport behavior.

The main concerns are methodological transparency, statistical uncertainty in Arrhenius fitting, ambiguity in the fine-tuning setup, and overinterpretation of model differences.

## Major Issues

### R2-1. Static Test Set Is Insufficiently Described

Reviewer comment:

> The manuscript does not contain an adequate description of this test set. How many structures were included in the test set? How were they selected?

Core issue:

The static benchmark is central to the paper, but the reviewer cannot judge its meaning without knowing the test set composition and selection protocol.

Required action:

- State the number of test structures.
- Describe how train/validation/test structures were selected.
- Clarify whether the test set is independent at the configuration level.
- Specify whether it contains AIMD frames, equilibrium-like structures, high-temperature frames, proton-transfer-like configurations, or other motifs.

Likely manuscript location:

- Dataset construction and static benchmark methods.
- Static Prediction Accuracy results.

Priority: Highest

Action type: Text revision, possibly table.

### R2-2. Static Benchmark Relevance Depends on Included Structures

Reviewer comment:

> Making the claim that "static" benchmarks are incomplete when compared to transport properties such as diffusion coefficients depends significantly on the specific structures used in the static benchmark.

Core issue:

The manuscript must distinguish between static tests on equilibrium-like MD structures and static tests on explicit diffusion paths or transition barriers.

Required action:

- Clarify that the static benchmark uses held-out DFT-labeled configurations from the sampled data pool.
- State whether explicit proton hopping paths or barrier structures were included.
- If not included, acknowledge that such tests would be a more targeted kinetic benchmark.
- Reframe the static benchmark as an energy/force consistency test over the sampled dataset, not a complete kinetic validation.

Likely manuscript location:

- Static Prediction Accuracy discussion.
- Conclusion or scope paragraph.

Priority: Highest

Action type: Text revision.

### R2-3. Arrhenius Fit Needs Uncertainty for Ea and D0

Reviewer comment:

> Please include error bars for the fit activation energy and D0 to support the claim that the ranking between models is precise enough to be statistically meaningful.

Core issue:

The diffusion coefficients have error bars, but the derived Arrhenius parameters do not. The reviewer notes that all models are close to experiment within about 22 meV.

Required action:

- Propagate diffusion-coefficient uncertainty to activation energy and prefactor.
- Report Ea and D0 with uncertainties.
- Reassess whether model ranking is statistically meaningful.
- If rankings overlap within uncertainty, soften claims accordingly.

Likely manuscript location:

- Arrhenius figure or caption.
- Results and Discussion.
- Supporting Information for fitting details.

Priority: Highest

Action type: Analysis and text revision.

### R2-4. Foundational Model Differences Need Description

Reviewer comment:

> Three foundational models are fine tuned in this work, all of which have significant differences in both architecture and datasets trained to.

Core issue:

The paper needs a minimal but concrete description of the pre-trained models, including architecture and pretraining datasets.

Required action:

- Describe NEP89, MACE-MP-0, and SevenNet-Omni at a comparable level.
- State that they differ not only by architecture but also by pretraining data and deployment workflow.
- Avoid attributing differences solely to architecture.

Likely manuscript location:

- Introduction.
- Model fine-tuning workflow.
- Discussion/scope.

Priority: High

Action type: Text revision.

### R2-5. Fine-Tuning Methodology Is Underspecified

Reviewer comment:

> Please provide a more complete description of the fine tuning methodology, including loss function, number of epochs trained, learning rate, what weights were trained during fine tuning, etc. Additionally, for the multi task models - what task was used for inference and fine tuning?

Core issue:

The reviewer needs enough fine-tuning detail to reproduce the workflow and evaluate whether model differences are confounded by training protocol.

Required action:

- Add model-specific fine-tuning settings:
  - loss terms and weights.
  - number of epochs.
  - learning rate or schedule.
  - trained/frozen weights.
  - stress inclusion.
  - multi-task head/task selection for MACE and SevenNet if applicable.
- Move overly detailed command-line settings to Supporting Information if needed.

Likely manuscript location:

- Model fine-tuning workflow.
- Supporting Information table.

Priority: Highest

Action type: Text plus table from input files/logs.

### R2-6. Pre-Optimization and Cell Parameters

Reviewer comment:

> Did this optimization include the lattice parameters? Diffusion coefficients can be sensitive to the density and I would expect at least an initial NPT equilibration of the box at each temperature to account for thermal expansion.

Core issue:

The reviewer questions whether the production density/volume is physically appropriate and whether thermal expansion was considered.

Required action:

- State whether pre-optimization relaxed atomic positions only or also cell parameters.
- State whether MD used fixed cell volume.
- Discuss thermal expansion and density sensitivity as a limitation or add an NPT-equilibrated control if available.

Likely manuscript location:

- Long-time MD benchmark conditions.
- Scope/limitations.

Priority: High

Action type: Text revision; possible control simulation.

### R2-7. AIMD Ensemble Must Be Specified

Reviewer comment:

> Similarly, what ensemble was the AIMD sampling run using?

Core issue:

The AIMD sampling protocol is incomplete.

Required action:

- Specify AIMD ensemble.
- Specify thermostat if used.
- State whether volume/cell was fixed during AIMD.

Likely manuscript location:

- DFT/AIMD method section.

Priority: High

Action type: Text revision.

### R2-8. DFT Single-Point Labeling Settings Need Clarification

Reviewer comment:

> After selecting the final dataset of 500 structures, were single point calculations run? If so, please specify the settings used. If not, please reconcile the different settings used.

Core issue:

The reviewer wants to know the exact DFT labeling protocol for the final dataset.

Required action:

- Explicitly state whether DFT single-point calculations were performed on selected frames.
- Specify the labeling settings at a physics-based level.
- Clarify consistency between relaxation, AIMD sampling, and single-point labeling settings.

Likely manuscript location:

- DFT and dataset construction methods.

Priority: High

Action type: Text revision.

### R2-9. Training/Validation Split Distribution

Reviewer comment:

> How were the training/validation sets distributed during training?

Core issue:

The manuscript needs exact split information.

Required action:

- Report train/validation/test counts.
- State whether the same split was used across all models.
- Clarify whether validation was used for checkpoint selection.

Likely manuscript location:

- Dataset construction.
- Model fine-tuning workflow.

Priority: High

Action type: Text revision.

### R2-10. RDF Noise and Significance

Reviewer comment:

> The RDFs in figures 3 and 4 seem noisy, and I wouldn't trust that RDFs from 10ps of AIMD are converged. Please comment on whether differences between models in these RDFs can be considered significant or due to noise from undersampling.

Core issue:

The reviewer doubts the convergence and significance of RDF differences.

Required action:

- State that RDFs are qualitative local-structure checks unless convergence is proven.
- Avoid overinterpreting small RDF differences.
- Add smoothing/averaging description if used.
- If possible, use multiple AIMD trajectories or block averaging to estimate RDF uncertainty.

Likely manuscript location:

- Structural Analysis results.
- Figure captions.

Priority: High

Action type: Text revision; optional block-averaged uncertainty.

### R2-11. Initial Y/H Configuration Selection and Representativeness

Reviewer comment:

> Please provide more context on how the four initial Y/H configurations were chosen, and whether they can be expected to provide a representative sampling of the experimental doped system.

Core issue:

The reviewer questions representativeness of the four starting configurations.

Required action:

- Explain the Y/H configuration selection logic.
- State whether the configurations span associated and non-associated proton environments.
- Cite prior BZY defect-configuration studies, including Ref. 28 and J. Phys. Chem. Lett. 2025, 16, 34, 8833-8840.
- Avoid claiming exhaustive experimental disorder sampling.

Likely manuscript location:

- Computational model section.
- Dataset construction.

Priority: High

Action type: Text revision plus references.

### R2-12. Stress Loss Statement Is Ambiguous

Reviewer comment:

> In 2.3 it's noted that fine tuning occurs "with stress included when supported and remaining numerically stable". Please elaborate what this means. Which models included stress in the loss function? What sort of numerical instability is present when training to stress?

Core issue:

The current wording sounds vague and potentially ad hoc.

Required action:

- Replace vague wording with model-specific facts.
- State which models used stress in training and which did not.
- If stress was omitted due to instability, explain briefly or move details to SI.
- If stress was not central, remove this phrase from the main text.

Likely manuscript location:

- Model fine-tuning workflow.

Priority: Medium-High

Action type: Text revision.

### R2-13. Typo: RDSs to RDFs

Reviewer comment:

> 3.2 typo RDSs -> RDFs

Core issue:

Typographical correction.

Required action:

- Correct RDSs to RDFs.

Likely manuscript location:

- Structural Analysis section.

Priority: Low

Action type: Text edit.

### R2-14. Workflow-Level Routes and Deployed Equivariant Workflow Are Unclear

Reviewer comment:

> Please elaborate what is meant by distinct workflow-level routes for transport simulation, and what a "deployed equivariant workflow" refers to.

Core issue:

The reviewer finds the workflow language unclear and possibly irrelevant to pre-trained model or architecture performance.

Required action:

- Replace vague terms such as "workflow-level routes" and "deployed equivariant workflow" with explicit descriptions.
- Clarify that the benchmark compares practical end-to-end workflows, not architecture alone.
- State that MD engine and deployment pathway are potential confounders, not purely model-intrinsic differences.

Likely manuscript location:

- Introduction.
- Scope/conclusion.

Priority: High

Action type: Text revision.

## Suggested Response Strategy

Reviewer 2's concerns overlap strongly with Reviewer 1. The safest response is to revise the manuscript from an architecture-ranking paper into a protocol-focused benchmark paper:

- Static energy/force RMSE is useful but depends on what configurations are tested.
- Diffusion benchmarks require uncertainty propagation to Arrhenius parameters.
- Experiment is a reference point, not a direct decomposition of NNP error.
- Local proton dynamics and AIMD comparison are needed to connect bulk diffusion to local chemistry.
- Differences between NEP, MACE, and SevenNet should be interpreted as workflow-level outcomes unless architecture-only controls are available.

## Immediate Action List

| ID | Task | Priority | New calculation? |
| --- | --- | --- | --- |
| R2-1 | Define static test set count and composition | Highest | No |
| R2-2 | Reframe static benchmark scope | Highest | No |
| R2-3 | Add Ea and D0 uncertainties | Highest | Analysis needed |
| R2-5 | Add fine-tuning settings table | Highest | No, needs logs/configs |
| R2-14 | Replace unclear workflow/architecture wording | High | No |
| R2-6 | Clarify fixed-cell optimization and thermal expansion | High | Possibly control |
| R2-7 | Specify AIMD ensemble | High | No |
| R2-8 | Clarify DFT single-point labeling | High | No |
| R2-9 | Report data splits | High | No |
| R2-10 | Discuss RDF noise/significance | High | Optional analysis |
| R2-11 | Explain initial Y/H configuration sampling | High | No |
| R2-12 | Clarify stress loss use | Medium-High | No |
| R2-4 | Describe model/pretraining differences | High | No |
| R2-13 | Fix typo | Low | No |

