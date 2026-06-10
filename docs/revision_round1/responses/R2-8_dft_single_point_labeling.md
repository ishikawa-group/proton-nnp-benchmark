# R2-8 DFT Single-Point Labeling Settings

## Reviewer Comment

> After selecting the final dataset of 500 structures, were single point calculations run? If so, please specify the settings used. If not, please reconcile the different settings used.

## Response

We thank the reviewer for requesting clarification. Yes, after selecting the final 500 configurations, separate DFT single-point calculations were performed to generate the final energy, force, and stress labels used for NNP fine-tuning and testing.

The selected structures were written as individual single-point tasks without further ionic motion. The labeling calculations used the same PBE exchange-correlation functional and PAW framework as the relaxation calculations. The plane-wave cutoff was 520 eV, the Brillouin-zone sampling used a \(\Gamma\)-centered \(2\times2\times2\) k-point mesh, and the electronic convergence criterion was \(10^{-6}\) eV. No ionic relaxation was performed during labeling. The element order in the PAW setup was kept consistent across all labeling tasks and downstream dataset export.

We have revised the dataset-construction section to distinguish three stages: geometry relaxation, AIMD sampling for configurational diversity, and final single-point labeling of the selected structures. This clarification ensures that the training labels are not mixed from different electronic-structure settings.

## Revision Made

- Explicitly state that final selected structures were re-labeled by DFT single-point calculations.
- Specify the labeling settings at a physics-based level.
- Distinguish AIMD sampling settings from final single-point labeling settings.
- State that no ionic motion/relaxation was performed during labeling.

## Manuscript Text Added

```text
After SOAP/FPS selection, the final 500 configurations were re-evaluated using DFT single-point calculations to obtain the labels used for NNP training and testing. These single-point calculations used the same PBE/PAW framework as the relaxation stage, a 520 eV plane-wave cutoff, a \(\Gamma\)-centered \(2\times2\times2\) k-point mesh, and an electronic convergence criterion of \(10^{-6}\) eV. No ionic relaxation was performed during this labeling step.
```

