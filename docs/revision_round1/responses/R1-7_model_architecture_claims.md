# R1-7 Model Architecture Claims and Sampling Uncertainty

## Reviewer Comment

> The differences between the three NNPs on diffusion are all within sampling error of each other, and the NNP comparison is potentially confounded by MD engine differences and differences in the fine tuning setup. As such, conclusions about diffusion behavior differences motivated by NNP model architecture are not justified by the provided data.

## Response

We thank the reviewer for this important clarification. We agree that the diffusion results should not be interpreted as a clean architecture-only comparison. The three models were evaluated through practical production workflows, and the comparison can be influenced by finite sampling, fine-tuning details, MD engines, thermostat implementations, and numerical settings. Therefore, we have revised the manuscript to avoid attributing the observed diffusion differences solely to NNP architecture.

In the revised manuscript, we now describe the study as a workflow-level benchmark of fine-tuned neural-network potentials for BZY proton transport. We have softened model-ranking language and removed statements implying that one architecture is intrinsically superior based only on the Arrhenius comparison. Where the diffusion coefficients overlap within uncertainty, we now state this explicitly and interpret the differences cautiously.

The central conclusion has been reframed as follows: comparable static energy/force accuracy does not by itself guarantee equally reliable transport behavior, and transport-focused benchmarks require additional validation layers, including local proton-structure checks, diffusion-regime diagnostics, pre-trained versus fine-tuned comparisons, and uncertainty-aware Arrhenius analysis. This revised framing preserves the main contribution of the work while avoiding unsupported architecture-level claims.

## Revision Made

- Replace architecture-ranking language with workflow-level benchmark language.
- State that diffusion differences are interpreted with sampling uncertainty and MD-engine differences in mind.
- Avoid claims that NEP, MACE, or SevenNet is intrinsically better solely from the diffusion comparison.
- Emphasize robust conclusions:
  - Static RMSE ranking does not map directly onto transport behavior.
  - Local proton dynamics and diffusion-regime validation are required.
  - PT-to-FT comparisons are informative for target-domain adaptation.
  - Experimental comparison is an external reference, not a direct architecture ranking.

## Manuscript Text Added

```text
Because the three potentials were evaluated through their practical production workflows, the observed diffusion differences should not be interpreted as an architecture-only ranking. Sampling uncertainty, fine-tuning details, MD-engine implementations, and finite-size effects can all contribute to the apparent transport behavior. We therefore interpret the results as a workflow-level benchmark: static DFT consistency is necessary but not sufficient, and reliable proton-transport assessment requires local structural validation, diffusion-regime diagnostics, and uncertainty-aware comparison of transport coefficients.
```

