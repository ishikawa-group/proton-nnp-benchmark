# R1-2 Energy Conservation and Thermostat Effect

## Reviewer Comment

> Energy conservation should be validated with a NVE simulation and it should be shown that the thermostat does not materially affect diffusion.

## Response Draft

We thank the reviewer for pointing out this important validation step. We agree that the stability of the neural-network potentials under energy-conserving dynamics should be verified, and that the influence of the thermostat on the extracted diffusion coefficients should be assessed.

In the revised work, we will add representative microcanonical-ensemble control simulations for the NEP production workflow, which is the primary transport workflow discussed in detail in the manuscript. The NVE controls will be initialized from equilibrated NVT configurations using the same \(4\times4\times4\) BZY production cell and the same 0.5 fs time step as the production simulations. We will monitor the total-energy drift and report it normalized by atom number and simulation time. We will also compare the proton mean-square displacement (MSD) from NVE and NVT validation trajectories at the same nominal temperature.

The purpose of this control is not to replace the NVT production protocol, but to confirm that the representative production setup gives stable dynamics without thermostatting and that the thermostat does not materially change the short-time proton mobility on the validation timescale. The NVE energy-drift results and the NVT/NVE comparison of MSD behavior will be summarized in the Supporting Information.

## Proposed Supporting Information Table

| Model | Temperature | Ensemble | Length | Energy drift | MSD comparison |
| --- | --- | --- | --- | --- | --- |
| NEP replica 1 | 1000 K | NVE | 50 ps | to be filled | to be filled |
| NEP replica 2 | 1000 K | NVE | 50 ps | to be filled | to be filled |
| NEP replica 3 | 1000 K | NVE | 50 ps | to be filled | to be filled |

## Calculation Needed

This response requires new control data. The current execution plan is three independent NEP representative NVE validation trajectories at 1000 K, each paired with a 50 ps NVT control from the same equilibrated configuration. The output should report total-energy drift and compare NVE/NVT proton MSD behavior over the same validation window.
