# Reviewer 1 Comments and Action Plan

## Overall Assessment

Reviewer 1 considers the topic well motivated and the main conclusion important: static accuracy does not guarantee good dynamics. However, the reviewer argues that the manuscript currently needs stronger validation of local proton chemistry, clearer separation of neural network potential errors from density functional theory and simulation artifacts, and a more cautious interpretation of model-to-model differences.

## Major Issues

### R1-1. Throughput and Accessible Time Scale

Reviewer comment:

> A discussion and comparison of throughput on fixed hardware, and of the time and length scales needed to access the transport properties of interest, would help motivate the need to use a NNP over traditional AIMD and should be included.

Core issue:

The manuscript needs a quantitative performance argument explaining why neural network potentials are necessary for this diffusion benchmark.

Required action:

- Add a throughput comparison on fixed hardware or comparable hardware.
- Report approximate simulation speed for each workflow if available.
- Compare accessible time scales of ab initio molecular dynamics and neural network potential molecular dynamics.
- Explain why proton diffusion requires longer trajectories than practical AIMD.

Likely manuscript location:

- Methods: simulation workflow and computational cost.
- Results and Discussion: practical benchmark scope.

Priority: High

Action type: Text plus timing table from existing logs if available.

### R1-2. Energy Conservation and Thermostat Effect

Reviewer comment:

> Energy conservation should be validated with a NVE simulation and it should be shown that the thermostat does not materially affect diffusion.

Core issue:

The reviewer wants evidence that diffusion behavior is not an artifact of thermostat choice.

Required action:

- Run or collect short microcanonical ensemble validation trajectories.
- Show total-energy drift for at least representative systems/models.
- Compare diffusion or MSD trend under thermostat settings versus energy-conserving dynamics, if feasible.
- If full diffusion comparison is too expensive, present a limited control calculation and clearly state its scope.

Likely manuscript location:

- Supporting Information for energy drift and thermostat comparison.
- Methods for thermostat protocol.
- Results text for a concise statement.

Priority: High

Action type: New validation calculation likely needed.

### R1-3. Finite-Size and Dopant Ordering Effects

Reviewer comment:

> Finite size and dopant ordering effects should be analyzed. In particular, it is unclear whether the 4x4x4 production cell is simply a replication of the smaller 2x2x2. If so, Y and H atoms will be artificially ordered, which could distort results.

Core issue:

The reviewer questions whether the production cell contains artificial periodic dopant/proton ordering.

Required action:

- Clarify how the 4x4x4 production cell was constructed.
- State whether it is a direct replication of the 2x2x2 cell or independently generated.
- If it is replicated, quantify or discuss the resulting dopant ordering limitation.
- If possible, compare at least one alternative dopant/proton arrangement or supercell size.

Likely manuscript location:

- Computational model section.
- Supporting Information for alternate-cell or ordering analysis.

Priority: High

Action type: Text clarification plus possible new control calculation.

### R1-4. Fine-Tuning Procedure and Out-of-Distribution Robustness

Reviewer comment:

> I have some concerns with the NNP fine-tuning procedure. In particular, it appears a naive fine-tuning scheme was used. Naive fine-tuning tends to overfit on the finetuning data, which can catastrophically degrade performance on even marginally out-of-distribution configurations, with the severity somewhat dependent on NNP architecture. In this case, it is clear that the finetuning improves accuracy across all cases. However, care should be taken in using the fine-tuned NNP in even marginally different chemical conditions.

Core issue:

The manuscript needs to acknowledge the scope of fine tuning and avoid overclaiming transferability beyond the sampled BZY environment.

Required action:

- Clarify that conclusions apply to the sampled Y-doped BaZrO3 proton-diffusion conditions.
- Add validation language about train/validation/test separation and trajectory-level checks.
- Avoid implying broad transferability to different chemistry, composition, hydration level, or defect environments.
- If available, add pre-trained versus fine-tuned static and dynamic comparison to show fine tuning improves the target domain.

Likely manuscript location:

- Model fine-tuning workflow.
- Results: static prediction and transport comparison.
- Conclusion: scope statement.

Priority: Medium-High

Action type: Text revision, possibly additional table/figure if existing data support it.

### R1-5. Local Proton Structure and Transport Validation

Reviewer comment:

> Some characterization of the fine-grained proton structure and transport properties must be included; the structural validation provided is insufficient. This will help motivate that the favorable bulk diffusion observed is emerging from the right local dynamics. At least two of the following should be included and compared to short AIMD trajectories: proton residence times near Y versus Zr-rich regions; O-H reorientation correlation times; O-H bond-switching statistics; proton transfer coordinate distributions; O-O distances at successful transfer events; local Y-H trapping/de-trapping rates; fraction of time spent in associated versus non-associated proton configurations.

Core issue:

The current O-H and Y-H radial distribution functions are not enough. The manuscript needs finer dynamic proton descriptors compared against AIMD.

Required action:

- Add at least two local proton dynamic analyses.
- Prefer analyses feasible from existing trajectories:
  - O-H bond-switching statistics.
  - Proton residence time near Y versus Zr-rich regions.
  - O-O distance distribution at successful transfer events.
  - Fraction of associated versus non-associated proton configurations.
- Compare these descriptors to short AIMD trajectories.

Likely manuscript location:

- Results and Discussion: structural and local transport validation.
- Supporting Information for detailed distributions.

Priority: Highest

Action type: New analysis from existing AIMD/NNP trajectories likely needed.

### R1-6. Separating NNP Error from DFT and Setup Artifacts

Reviewer comment:

> More effort should be taken to disentangle error/deviation from experiment attributable to the NNP versus the underlying DFT training data and other setup artifacts. In particular, there is a logical error comparing NNP results directly to experiment without DFT as an intermediate. If, for instance, MACE has lower DFT force and energy errors but gives a diffusion trend slightly farther from experiment, that may reflect DFT error, finite-size error, missing nuclear quantum effects, dopant-ordering artifacts, or experimental-comparison issues, not a failure of MACE. Comparing the fine-tuned data to the unrefined NNP helps provide a picture here, but these competing effects should be enumerated and explored in more detail.

Core issue:

The manuscript should not interpret agreement or disagreement with experiment as solely a model-architecture effect.

Required action:

- Reframe experiment comparison as a transport-level reference, not a direct proof of model correctness.
- Explicitly enumerate possible non-NNP error sources:
  - DFT functional error.
  - Finite-size effects.
  - Dopant ordering.
  - Classical nuclei and missing nuclear quantum effects.
  - Experimental sample/composition differences.
  - Thermostat and MD engine differences.
- Use AIMD/local descriptors as the DFT-level intermediate where possible.
- Soften claims that a model "fails" if it differs from experiment.

Likely manuscript location:

- Results and Discussion: Arrhenius comparison.
- Conclusion and scope.

Priority: Highest

Action type: Major text revision plus additional validation framing.

### R1-7. Model Architecture Claims Are Overstated

Reviewer comment:

> The differences between the three NNPs on diffusion are all within sampling error of each other, and the NNP comparison is potentially confounded by MD engine differences and differences in the fine tuning setup. As such, conclusions about diffusion behavior differences motivated by NNP model architecture are not justified by the provided data.

Core issue:

The reviewer rejects strong architecture-based conclusions because sampling error and workflow differences confound the comparison.

Required action:

- Avoid claiming that architecture alone explains diffusion differences.
- Reframe as a workflow-level benchmark of fine-tuned potentials under practical simulation pathways.
- State that observed transport differences are within or near sampling uncertainty where applicable.
- Emphasize what is robust:
  - Static accuracy does not uniquely determine transport behavior.
  - Local structural/dynamic validation is necessary.
  - PT-to-FT comparison and transport diagnostics are important.
- De-emphasize ranking models by architecture unless supported by error bars.

Likely manuscript location:

- Abstract.
- Introduction aim statement.
- Results and Discussion.
- Conclusion.

Priority: Highest

Action type: Major text revision.

## Suggested Response Strategy

The response should not defend the original claims unchanged. The strongest revision path is to narrow the claim:

Original broad claim:

> Different architectures produce meaningfully different proton diffusion behavior.

Safer revised claim:

> Comparable static accuracy alone is insufficient for validating transport simulations. A robust benchmark must combine static errors, local proton chemistry, diffusion-regime diagnostics, finite-size and thermostat checks, and PT-to-FT comparisons. Under this protocol, the three fine-tuned potentials show broadly comparable but not identical transport behavior, and differences should be interpreted with sampling and workflow uncertainties in mind.

## Immediate Action List

| ID | Task | Priority | New calculation? |
| --- | --- | --- | --- |
| R1-5 | Add two local proton dynamic descriptors compared with AIMD | Highest | Likely yes or new analysis |
| R1-7 | Soften architecture-based conclusions | Highest | No |
| R1-6 | Reframe experiment comparison and enumerate non-NNP errors | Highest | No, but analysis helps |
| R1-2 | Add NVE and thermostat validation | High | Likely yes |
| R1-3 | Clarify and test finite-size/dopant ordering | High | Possibly |
| R1-1 | Add throughput/time-scale comparison | High | Logs may be enough |
| R1-4 | Clarify fine-tuning scope and OOD limits | Medium-High | No |

