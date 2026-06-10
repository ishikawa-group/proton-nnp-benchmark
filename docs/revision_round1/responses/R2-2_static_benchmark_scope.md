# R2-2 Scope of the Static Benchmark

## Reviewer Comment

> Making the claim that "static" benchmarks are incomplete when compared to transport properties such as diffusion coefficients depends significantly on the specific structures used in the static benchmark.

## Response

We thank the reviewer for this clarification. We agree that the meaning of a static benchmark depends on the configurations included in the test set. In the revised manuscript, we have clarified that our static benchmark is an energy/force consistency test on held-out DFT-labeled configurations from the sampled BZY proton-containing dataset. It should not be interpreted as a complete kinetic validation of all possible proton-transfer pathways or transition states.

The held-out test set contains AIMD-derived and thermally perturbed BZY configurations selected from the same target-domain data pool used for fine-tuning. It therefore probes model consistency for local environments represented in the sampled dataset. However, it does not constitute an explicit minimum-energy-path or transition-state benchmark for proton transfer and hydroxide reorientation. We have added this distinction to avoid overgeneralizing the static RMSE results.

Accordingly, the revised manuscript frames the static benchmark as a necessary first validation layer rather than a sufficient test of transport reliability. The main conclusion is not that every possible static benchmark must fail to predict diffusion, but that conventional held-out energy/force errors on sampled configurations do not by themselves establish reliable long-time proton transport. Targeted kinetic tests, such as proton-transfer barriers or transition-path benchmarks, would provide complementary information and are now noted as a useful extension.

## Revision Made

- Clarify that the static benchmark uses held-out DFT-labeled configurations from the sampled BZY data pool.
- State that the test set is not an explicit transition-state or minimum-energy-path benchmark.
- Reframe static RMSE as a necessary but insufficient validation layer.
- Avoid implying that all possible static benchmarks are inadequate.
- Mention explicit barrier/pathway tests as complementary kinetic validation.

## Manuscript Text Added

```text
The static benchmark should be interpreted as a held-out energy/force consistency test on sampled BZY proton-containing configurations. It does not explicitly test minimum-energy proton-transfer paths, transition states, or hydroxide-reorientation barriers. Thus, the result does not imply that all static tests are uninformative; rather, it shows that conventional held-out energy and force errors over the sampled configuration pool are not sufficient, by themselves, to establish reliable long-time transport behavior.
```

