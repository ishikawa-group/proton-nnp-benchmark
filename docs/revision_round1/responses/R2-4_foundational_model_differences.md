# R2-4 Foundational Model Differences

## Reviewer Comment

> Three foundational models are fine tuned in this work, all of which have significant differences in both architecture and datasets trained to.

## Response

We thank the reviewer for this comment. We agree that the pre-trained models differ not only in architecture but also in pretraining data, intended scope, and deployment pathway. In the revised manuscript, we have added a concise description of the three starting models and have clarified that the comparison should not be interpreted as an architecture-only comparison.

The three fine-tuning workflows start from different pre-trained models: NEP from a pre-trained NEP89 initialization, MACE from the MACE-MPA-0 medium foundation model, and SevenNet from SevenNet-Omni. NEP is a descriptor-based neural-network potential using local atomic environment descriptors, whereas MACE and SevenNet are equivariant graph-neural-network models. In addition, the pretraining datasets and model objectives differ across these models. Therefore, the benchmark compares practical target-domain adaptation workflows for BZY proton transport rather than isolating architecture as the only variable.

We have revised the manuscript to state this distinction explicitly and to avoid attributing transport differences solely to model architecture. The revised discussion now treats architecture, pretraining data, fine-tuning protocol, and MD deployment pathway as coupled components of each workflow.

## Revision Made

- Add a concise description of NEP89, MACE-MPA-0 medium, and SevenNet-Omni.
- State that the starting models differ in architecture, pretraining data, and intended scope.
- Clarify that the benchmark is a practical workflow comparison after target-domain fine-tuning.
- Avoid architecture-only ranking language.

## Manuscript Text Added

```text
The three starting points also differ in their pretraining histories and deployment workflows. NEP was initialized from a pre-trained NEP89 model based on descriptor-based local atomic environments, MACE from the MACE-MPA-0 medium equivariant foundation model, and SevenNet from the SevenNet-Omni equivariant graph-neural-network model. Because these models differ in architecture, pretraining data, and implementation pathway, the present comparison should be interpreted as a benchmark of practical target-domain fine-tuning workflows rather than an architecture-only test.
```

