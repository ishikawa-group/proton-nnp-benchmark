# R2-7 AIMD Ensemble

## Reviewer Comment

> Similarly, what ensemble was the AIMD sampling run using?

## Response

We thank the reviewer for noting that the AIMD ensemble was not stated explicitly. In the revised manuscript, we have clarified the AIMD sampling protocol.

The AIMD trajectories used for dataset generation were run under fixed-cell NVT conditions. The temperature was controlled with the thermostat available in VASP for molecular dynamics, using constant target temperature for each trajectory. The AIMD time step was 0.5 fs, and each AIMD task was run for 10 ps. The AIMD simulations were performed at 500--1200 K in 100 K increments using the relaxed 2\(\times\)2\(\times\)2 BZY cells as starting structures. The cell volume was kept fixed during AIMD, consistent with the fixed-cell relaxation and production NNP-MD protocol.

## Revision Made

- Explicitly state that AIMD sampling used fixed-cell NVT dynamics.
- Specify the thermostat at a physics-based level.
- State that the AIMD volume/cell was fixed.
- Keep the description concise and avoid excessive VASP keyword listing.

## Manuscript Text Added

```text
AIMD sampling was performed under fixed-cell NVT conditions using a thermostat to maintain the target temperature. Each trajectory used a 0.5 fs time step and a 10 ps production length, with the simulation cell kept fixed at the relaxed-cell geometry.
```

