# Response Tracker

## Summary Table

| ID | Reviewer | Core topic | Current status | Required manuscript change | Required SI/change |
| --- | --- | --- | --- | --- | --- |
| R1-1 | 1 | Throughput and accessible time scales | Open | Add NNP versus AIMD cost motivation | Timing table if available |
| R1-2 | 1 | NVE energy conservation and thermostat effect | Open | Add validation statement | Add NVE/thermostat control data |
| R1-3 | 1 | Finite-size and dopant ordering | Drafted | Clarify 4x4x4 construction and ordering limitation | Add alternative-arrangement control if possible |
| R1-4 | 1 | Fine-tuning and OOD robustness | Drafted | Add scope and overfitting caution | Optional PT/FT and held-out validation table |
| R1-5 | 1 | Fine-grained proton structure and dynamics | Open | Add at least two local descriptors | Add AIMD comparison plots |
| R1-6 | 1 | NNP versus DFT/setup/experiment errors | Open | Reframe experiment comparison | Optional uncertainty discussion |
| R1-7 | 1 | Overstated model architecture conclusions | Open | Soften claims and revise narrative | No |
| R2-1 | 2 | Static test set count/composition | Open | Define test set clearly | Optional table |
| R2-2 | 2 | Static benchmark scope | Open | Reframe static benchmark as dataset-dependent | No |
| R2-3 | 2 | Ea and D0 uncertainty | Open | Add uncertainty to Arrhenius results | Fitting uncertainty analysis |
| R2-4 | 2 | Foundational model differences | Open | Describe model/pretraining differences | No |
| R2-5 | 2 | Fine-tuning methodology | Open | Add loss/epochs/LR/task/frozen weights details | SI settings table |
| R2-6 | 2 | Cell optimization/NPT/density | Open | Clarify fixed-cell protocol and thermal expansion limitation | Optional control |
| R2-7 | 2 | AIMD ensemble | Open | Specify ensemble and thermostat | No |
| R2-8 | 2 | DFT single-point labeling | Open | Clarify final labeling settings | No |
| R2-9 | 2 | Train/validation/test split | Open | Report split counts and reuse across models | Optional table |
| R2-10 | 2 | RDF noise/significance | Open | Soften RDF interpretation and discuss sampling noise | Optional block analysis |
| R2-11 | 2 | Initial Y/H configuration representativeness | Open | Explain configuration selection and cite prior work | No |
| R2-12 | 2 | Stress loss ambiguity | Open | State model-specific stress usage | SI settings table |
| R2-13 | 2 | Typo RDSs/RDFs | Open | Correct typo | No |
| R2-14 | 2 | Vague workflow terminology | Open | Replace unclear workflow phrasing | No |

## Draft Priority Order

1. R1-7, R1-6, R2-2, and R2-14: revise the central claim so it is defensible and not architecture-overstated.
2. R1-5 and R2-10: add local proton dynamic validation and make RDF interpretation statistically cautious.
3. R2-1, R2-5, R2-8, R2-9, and R2-12: make dataset, DFT labeling, and fine-tuning procedures reproducible.
4. R2-3: propagate uncertainty to Arrhenius activation energies and prefactors.
5. R1-2, R1-3, R2-6, and R2-7: add or discuss MD controls, fixed-cell assumptions, ensemble, thermostat, and finite-size/dopant-order effects.
6. R1-1: add throughput and time-scale motivation.
7. R1-4, R2-4, and R2-11: clarify pre-trained model differences, fine-tuning scope, and Y/H configuration representativeness.
8. R2-13: fix typo.

## Response Draft Template

For each item:

```text
Reviewer comment:
[quote or summarize comment]

Response:
We thank the reviewer for this comment. [Explain what was changed or why.]

Changes made:
- [Manuscript location]
- [Figure/SI location]
```
