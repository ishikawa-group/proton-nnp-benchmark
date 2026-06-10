# R1-4 Fine-Tuning Procedure and Out-of-Distribution Robustness

## Reviewer Comment

> I have some concerns with the NNP fine-tuning procedure. In particular, it appears a naive fine-tuning scheme was used. Naive fine-tuning tends to overfit on the finetuning data, which can catastrophically degrade performance on even marginally out-of-distribution configurations, with the severity somewhat dependent on NNP architecture. In this case, it is clear that the finetuning improves accuracy across all cases. However, care should be taken in using the fine-tuned NNP in even marginally different chemical conditions.

## Response

We thank the reviewer for this important caution. We agree that fine-tuning a pre-trained neural-network potential on a focused dataset should not be interpreted as producing a broadly transferable potential. In the revised manuscript, we have clarified that the fine-tuned models are target-domain potentials for the sampled Y-doped BaZrO\(_3\) proton-diffusion environments, not general-purpose models for arbitrary compositions, hydration states, defect concentrations, interfaces, or substantially different local chemistries.

We have revised the fine-tuning description to make the workflow and scope more explicit. NEP was fine-tuned from a pre-trained NEP89 initialization, MACE from the MACE-MPA-0 medium foundation model, and SevenNet from SevenNet-Omni. All three models were adapted using the same DFT-labeled BZY source pool and evaluated on held-out configurations from the same target domain. Thus, the comparison tests target-domain adaptation for BZY proton diffusion rather than out-of-distribution transferability.

To address the risk of overfitting, the revised manuscript now emphasizes the validation layers used in the benchmark: held-out static test structures for energy and force errors, local structural diagnostics against AIMD, pre-trained versus fine-tuned transport comparisons, and diffusion-regime checks for the trajectories used to extract transport coefficients. These checks do not prove transferability outside the sampled domain, but they reduce the risk that the reported behavior is only a memorization of the fine-tuning structures.

We have therefore softened the claims about model generality and added a scope statement noting that applications to different dopant concentrations, hydration levels, interfacial structures, strain states, grain boundaries, or other defect chemistries would require additional validation or further data augmentation.

## Revision Made

- Clarify that the fine-tuned models are target-domain BZY potentials, not broadly transferable universal potentials.
- Add a sentence that the benchmark evaluates interpolation/generalization within the sampled BZY proton-diffusion domain, not extrapolation to different chemistry.
- Mention held-out test evaluation, AIMD structural diagnostics, pre-trained versus fine-tuned transport comparison, and diffusion-regime checks as safeguards against pure training-set memorization.
- Add a limitation statement that different dopant concentrations, hydration states, interfaces, grain boundaries, or strain states require additional validation.

## Manuscript Text Added

```text
The fine-tuned models should be regarded as target-domain BZY potentials rather than general-purpose models after fine-tuning. The present benchmark evaluates their performance for the sampled Y-doped BaZrO3 proton-diffusion environments represented in the DFT-labeled data and subsequent MD validation. Transfer to different dopant concentrations, hydration levels, interfacial structures, strain states, or other defect chemistries would require additional validation or further data augmentation.
```

