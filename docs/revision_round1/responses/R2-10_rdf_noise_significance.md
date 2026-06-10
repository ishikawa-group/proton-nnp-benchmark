# R2-10 RDF Noise and Significance

## Reviewer Comment

> The RDFs in figures 3 and 4 seem noisy, and I wouldn't trust that RDFs from 10ps of AIMD are converged. Please comment on whether differences between models in these RDFs can be considered significant or due to noise from undersampling.

## Response

We thank the reviewer for this comment. We agree that short AIMD trajectories do not provide fully converged RDFs and that small differences between RDF curves should not be interpreted as statistically significant without additional convergence analysis.

In the revised manuscript, we have softened the interpretation of the O--H and Y--H RDFs. The RDFs are now described as qualitative local-structure diagnostics used to check whether the main proton-associated coordination motifs are retained by the NNP trajectories. We no longer use small peak-height or weak shoulder differences to support model ranking. Instead, the discussion focuses only on robust qualitative features, such as the presence and approximate location of the O--H bonded peak and the Y--H association region.

We have also added a statement to the figure captions/methods describing the smoothing or averaging used for visual comparison, and we explicitly note that RDF differences in weakly sampled regions may reflect finite-trajectory noise. Where appropriate, the RDFs are treated as an intermediate AIMD-level check rather than a quantitative proof of local kinetic equivalence.

## Revision Made

- State that AIMD RDFs from 10 ps trajectories are qualitative local-structure references.
- Avoid claiming statistical significance for small RDF differences.
- Clarify any smoothing/averaging procedure used for visualization.
- Interpret RDFs as checks of major local proton motifs, not as precise model-ranking metrics.
- Treat detailed RDF/noise discussion as part of the Supporting Information and use the main text only for robust qualitative structural features.

## Manuscript Text Added

```text
Because the AIMD reference trajectories are short, the RDF comparison is used here as a qualitative local-structure diagnostic rather than as a statistically converged structural benchmark. We therefore focus on robust features, such as the O--H bonded peak and the Y--H association region, and avoid interpreting small peak-height differences or weak shoulders as significant model-to-model trends.
```

## Caption Text Added

```text
Curves are averaged/smoothed for visual comparison; small differences in weakly sampled regions should be interpreted qualitatively because the AIMD reference trajectories are short.
```
