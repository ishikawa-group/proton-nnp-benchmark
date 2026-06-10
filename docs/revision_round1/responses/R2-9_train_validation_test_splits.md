# R2-9 Training/Validation/Test Split Distribution

## Reviewer Comment

> How were the training/validation sets distributed during training?

## Response

We thank the reviewer for requesting clarification. In the revised manuscript and Supporting Information, we have added the split counts and explained how each workflow used training, validation, and evaluation data.

The final DFT-labeled pool contained 500 configurations. A 10% held-out set containing 50 configurations was reserved for static evaluation. The remaining 450 configurations were used as the main target-domain training pool. The same 50 held-out configurations were used for the static benchmark comparison across NEP, MACE, and SevenNet.

The validation usage differed by workflow. NEP fine-tuning used the 450 training configurations in the GPUMD/NEP training workflow and evaluated the resulting potential on the 50 held-out evaluation structures. MACE used the 450 training configurations, with an internal validation split used by the MACE training interface when no explicit validation file was provided; the final model was evaluated on the same 50 held-out evaluation structures. SevenNet used the 450/50 split generated from the same labeled pool, with the 50 held-out structures supplied as the validation set for best-checkpoint selection and evaluation. We have made this workflow-specific split usage explicit to avoid implying that all packages used identical validation mechanics.

Because the native training workflows differ in their validation/checkpoint-selection conventions, the held-out set should be interpreted as a common target-domain static evaluation set rather than a package-independent blind test in all workflows.

## Split Summary to Add to SI

| Model | Training pool | Validation use | Evaluation set |
| --- | ---: | --- | ---: |
| NEP | 450 configurations | no separate validation file in GPUMD/NEP fine-tuning; training monitored by loss outputs | 50 held-out configurations |
| MACE | 450 configurations | internal validation split from training pool when explicit `valid.xyz` was absent | 50 held-out configurations |
| SevenNet | 450 configurations | 50 held-out configurations supplied as validation/checkpoint-selection set | 50 held-out configurations |

## Revision Made

- Report the 450/50 split from the 500-configuration pool.
- State that the same held-out structures were used for static evaluation across models.
- Clarify workflow-specific validation behavior.
- Avoid implying identical validation mechanics across NEP, MACE, and SevenNet.
- Clarify that the held-out set functions as a common target-domain static evaluation set given workflow-specific validation conventions.

## Manuscript Text Added

```text
From the 500 labeled configurations, 50 configurations were reserved as a held-out evaluation set for static benchmarking, and the remaining 450 configurations formed the target-domain training pool. The same held-out structures were used for the static benchmark across all three models. Validation usage was workflow-specific: NEP was trained with the GPUMD/NEP workflow and evaluated on the held-out set; MACE used an internal validation split when no explicit validation file was supplied; and SevenNet used the held-out split as a validation/checkpoint-selection set. These workflow-specific details are summarized in a Supporting Information table. Because the native training workflows differ in their validation/checkpoint-selection conventions, the held-out set should be interpreted as a common target-domain static evaluation set rather than a package-independent blind test in all workflows.
```

