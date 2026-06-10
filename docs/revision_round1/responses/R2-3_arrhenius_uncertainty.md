# R2-3 Arrhenius Fit Uncertainty for Ea and D0

## Reviewer Comment

> Please include error bars for the fit activation energy and D0 to support the claim that the ranking between models is precise enough to be statistically meaningful.

## Response

We thank the reviewer for this important point. We agree that the diffusion-coefficient uncertainties should be propagated to the Arrhenius parameters and that model rankings should not be overinterpreted when the resulting confidence intervals overlap.

In the revision, we have propagated the uncertainty in the diffusion coefficients to the fitted activation energy and prefactor using a Monte Carlo resampling procedure. For each model and state, diffusion coefficients were sampled from the reported mean and standard deviation at each temperature using a positive log-normal approximation, and the Arrhenius relation was refitted for each resampled dataset. The resulting distributions were used to estimate uncertainties and 95% confidence intervals for both \(E_a\) and \(D_0\).

The resulting fine-tuned activation energies are NEP: \(0.428 \pm 0.027\) eV, MACE: \(0.416 \pm 0.034\) eV, and SevenNet: \(0.408 \pm 0.043\) eV, where the uncertainty denotes one standard deviation from the Monte Carlo propagation. The corresponding 95% confidence intervals overlap substantially. We have therefore revised the text to avoid claiming a statistically precise ranking among the three fine-tuned models based solely on \(E_a\). Instead, the revised manuscript emphasizes that all three fine-tuned models produce transport parameters in a similar range, while the broader conclusion remains that static accuracy alone is not sufficient for validating transport behavior.

We have added the propagated Arrhenius uncertainties to the Supporting Information as both a summary table and an uncertainty bar plot, and modified the main-text discussion accordingly.

## Arrhenius Uncertainty Summary

| Model | State | \(E_a\) (eV) | \(E_a\) std (eV) | 95% CI for \(E_a\) (eV) | \(D_0\) (cm\(^2\) s\(^{-1}\)) | 95% CI for \(D_0\) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NEP | FT | 0.428 | 0.027 | 0.377--0.484 | 3.41e-3 | 1.84e-3--6.59e-3 |
| MACE | FT | 0.416 | 0.034 | 0.352--0.487 | 2.86e-3 | 1.38e-3--6.31e-3 |
| SevenNet | FT | 0.408 | 0.043 | 0.328--0.497 | 2.78e-3 | 1.09e-3--7.76e-3 |
| NEP | PT | 0.321 | 0.026 | 0.270--0.372 | 1.35e-3 | 7.04e-4--2.57e-3 |
| MACE | PT | 0.352 | 0.017 | 0.318--0.387 | 1.75e-3 | 1.17e-3--2.68e-3 |
| SevenNet | PT | 0.348 | 0.030 | 0.288--0.404 | 1.93e-3 | 8.15e-4--4.18e-3 |

## Revision Made

- Add Arrhenius parameter uncertainties to the Supporting Information.
- State in the main text that the fine-tuned \(E_a\) confidence intervals overlap.
- Remove or soften any language implying statistically precise ranking among fine-tuned models.
- Retain the broader conclusion that static accuracy does not by itself guarantee transport validation.

## Manuscript Text Added

```text
Uncertainty propagation from the diffusion coefficients to the Arrhenius fits shows that the fine-tuned activation energies overlap within their confidence intervals. Therefore, the Arrhenius analysis should not be interpreted as a statistically precise ranking of the three fine-tuned models. Rather, it shows that the models yield broadly similar transport barriers under the present protocol, while their static error ordering does not map uniquely onto the extracted transport behavior.
```

## Analysis Files

- `docs/revision_round1/scripts/analyze_r2_3_arrhenius_uncertainty.py`
- `docs/revision_round1/scripts/plot_r2_3_arrhenius_uncertainty.py`
- `docs/revision_round1/tables/R2-3_arrhenius_uncertainty.csv`
- `docs/revision_round1/figures/R2-3/fig_R2-3_arrhenius_parameter_uncertainty.png`
