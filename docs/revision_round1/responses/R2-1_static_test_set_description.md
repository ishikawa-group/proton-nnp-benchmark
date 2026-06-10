# R2-1 Static Test Set Description

## Reviewer Comment

> The manuscript does not contain an adequate description of this test set. How many structures were included in the test set? How were they selected?

## Response

We thank the reviewer for pointing out that the held-out static evaluation set was not described sufficiently. In the revised manuscript, we have added the number of structures and the selection protocol for the held-out static benchmark.

The final DFT-labeled dataset contains 500 configurations selected from the merged AIMD-derived pool using SOAP/FPS diversity selection. From this common source pool, 50 configurations were reserved as a held-out static evaluation set and were not used for parameter updates. The remaining configurations were used for model training and, where required by a specific training workflow, internal validation/model selection. The same held-out evaluation configurations were used to evaluate the fine-tuned NEP, MACE, and SevenNet models in the static benchmark.

The held-out configurations are independent at the configuration level from the training structures. They were selected from the same AIMD-derived BZY proton-containing configuration pool and therefore test interpolation/generalization within the sampled target domain rather than extrapolation to unrelated chemistries. We have clarified this point in the dataset-construction section and in the caption/discussion of the static benchmark figure.

Because the native training workflows differ in their validation/checkpoint-selection conventions, the held-out set should be interpreted as a common target-domain static evaluation set rather than a package-independent blind test in all workflows.

## Revision Made

- State that the final labeled dataset contains 500 configurations.
- State that 50 configurations were reserved as a common held-out static evaluation set.
- Clarify that these structures were not used for parameter updates.
- Clarify that the held-out set samples the same AIMD-derived BZY proton-diffusion domain and is therefore a target-domain held-out evaluation set, not a broad out-of-distribution test.
- Add a clarification that the held-out set functions as a common target-domain static evaluation set given workflow-specific validation conventions.

## Manuscript Text Added

```text
The final DFT-labeled pool contained 500 configurations. A common held-out set of 50 configurations was reserved for static evaluation and was not used during fine-tuning. The remaining configurations were used for training and, where required by a given workflow, internal validation or model selection. The held-out structures were selected from the same AIMD-derived BZY proton-containing configuration pool and therefore evaluate target-domain interpolation/generalization rather than transfer to unrelated chemical environments. Because the native training workflows differ in their validation/checkpoint-selection conventions, the held-out set should be interpreted as a common target-domain static evaluation set rather than a package-independent blind test in all workflows.
```

