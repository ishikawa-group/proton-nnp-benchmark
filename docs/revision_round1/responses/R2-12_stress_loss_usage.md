# R2-12 Stress Loss Usage

## Reviewer Comment

> In 2.3 it's noted that fine tuning occurs "with stress included when supported and remaining numerically stable". Please elaborate what this means. Which models included stress in the loss function? What sort of numerical instability is present when training to stress?

## Response

We thank the reviewer for pointing out that this wording was ambiguous. We have removed the vague phrase "when supported and remaining numerically stable" and replaced it with model-specific information.

In the workflows used in this study, NEP included a virial term in the loss function with \(\lambda_V=0.05\). MACE was fine-tuned using energy and force terms only in the production workflow, with energy and force weights both set to 1.0. SevenNet included energy, force, and stress terms, with force loss weight 0.1 and stress loss weight \(10^{-6}\). We have added these details to the Supporting Information fine-tuning table.

Because stress was not the primary target property for the transport analysis, the revised manuscript avoids implying that stress handling was optimized or directly compared across the three workflows. The comparison is instead framed around energy/force consistency, local proton structure, and transport behavior. We also avoid attributing differences in transport to stress-loss choices alone.

## Revision Made

- Remove the phrase "with stress included when supported and remaining numerically stable" from the main text.
- Replace it with model-specific stress/virial usage.
- Add the details to the SI fine-tuning settings table.
- Avoid discussing unspecified numerical instability unless a specific documented issue is available.

## Stress/Virial Usage Summary

| Model | Stress/virial use in fine-tuning workflow |
| --- | --- |
| NEP | Virial term included, \(\lambda_V=0.05\) |
| MACE | Energy and force terms used; stress not included in the production fine-tuning loss |
| SevenNet | Stress term included with weight \(10^{-6}\) |

## Manuscript Text Added

```text
The treatment of stress/virial labels was workflow-specific: NEP included a virial loss term, MACE was fine-tuned using energy and force losses, and SevenNet included a weakly weighted stress term. Detailed loss weights are provided in a Supporting Information table.
```

