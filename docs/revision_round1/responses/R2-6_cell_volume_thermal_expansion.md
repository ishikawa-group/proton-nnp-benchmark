# R2-6 Cell Optimization, Fixed Volume, and Thermal Expansion

## Reviewer Comment

> Did this optimization include the lattice parameters? Diffusion coefficients can be sensitive to the density and I would expect at least an initial NPT equilibration of the box at each temperature to account for thermal expansion.

## Response

We thank the reviewer for raising this important point. The structural optimizations used in the DFT dataset-generation stage relaxed the atomic positions while keeping the simulation cell fixed. The AIMD sampling and the long-time NNP-MD production simulations were also performed at fixed cell volume. We have clarified this point in the revised manuscript.

The fixed-volume protocol was chosen to keep the reference DFT data, fine-tuning structures, and production NNP-MD simulations on a common structural scale and to avoid introducing model-dependent equilibrium volumes into the comparison. This choice improves consistency across NEP, MACE, and SevenNet, but it also means that thermal expansion and density sensitivity are not explicitly sampled in the present work.

We agree with the reviewer that proton diffusion can be sensitive to volume and that NPT equilibration or temperature-dependent lattice parameters would be valuable for a more complete treatment. We have therefore added this as a limitation of the present benchmark and have softened the interpretation of quantitative agreement with experiment. The revised manuscript now states that the reported transport comparison should be interpreted under the fixed-cell protocol used here, and that future work should assess temperature-dependent cell volumes and finite-pressure equilibration.

## Revision Made

- State that DFT relaxation relaxed atomic positions at fixed cell volume.
- State that AIMD and NNP-MD were run at fixed volume.
- Explain that fixed volume was used to keep model comparisons consistent.
- Add thermal expansion/density sensitivity as a limitation.
- Avoid overclaiming quantitative agreement with experiment because NPT/thermal expansion was not included.

## Manuscript Text Added

```text
The DFT structural relaxations optimized atomic positions at fixed cell volume, and the subsequent AIMD and NNP-MD simulations were also performed under fixed-cell conditions. This protocol keeps the DFT reference data and the three NNP production workflows on a common structural scale, but it does not explicitly include temperature-dependent thermal expansion. Because proton diffusion can be sensitive to density, the reported transport comparison should be interpreted within this fixed-volume protocol; NPT equilibration or temperature-dependent lattice parameters would be a useful extension for assessing volume effects.
```

