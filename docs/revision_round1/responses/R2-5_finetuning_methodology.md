# R2-5 Fine-Tuning Methodology

## Reviewer Comment

> Please provide a more complete description of the fine tuning methodology, including loss function, number of epochs trained, learning rate, what weights were trained during fine tuning, etc. Additionally, for the multi task models - what task was used for inference and fine tuning?

## Response

We thank the reviewer for requesting these details. We agree that the fine-tuning settings must be reported explicitly because differences in training protocol can influence the resulting transport behavior. In the revised manuscript and Supporting Information, we have added a model-specific fine-tuning table summarizing the initialization, supervision targets, loss weights, training length, learning rate, batch size, validation/checkpoint selection, and task/head choices where applicable.

Briefly, NEP was fine-tuned from a pre-trained NEP89 initialization using the GPUMD/NEP training workflow. The NEP loss included energy, force, and virial terms with weights \(\lambda_E=1\), \(\lambda_F=5\), and \(\lambda_V=0.05\), with \(\lambda_1=0.1\), population 50, and 60000 generations. The descriptor architecture was inherited from NEP89 and all trainable parameters in the NEP fine-tuning workflow were updated.

MACE was fine-tuned from the MACE-MPA-0 medium foundation model using the official MACE training interface. The MACE loss used energy and force terms with weights 1.0 and 1.0, respectively, with learning rate 0.001, batch size 64, maximum 350 epochs, EMA enabled with decay 0.99, AMSGrad, and double precision. Multi-head fine-tuning was disabled in the production workflow, so a single target-domain head was used for both fine-tuning and inference.

SevenNet was trained/fine-tuned using the SevenNet workflow with the input settings reported in the Supporting Information. The training used energy, force, and stress targets when supported by the SevenNet configuration, with force loss weight 0.1, stress loss weight \(10^{-6}\), Adam optimizer, learning rate 0.005, exponential learning-rate scheduler, batch size 8, and 100 epochs. The best checkpoint was selected using the validation set. Where the SevenNet-Omni initialization was used, the same task/checkpoint was used for fine-tuning and inference.

We have also clarified that these settings are workflow-specific rather than identical across models. Therefore, the revised manuscript avoids interpreting the comparison as an architecture-only result and instead treats fine-tuning protocol as part of each practical workflow.

## Fine-Tuning Settings to Add to SI

| Model | Initialization | Targets/loss terms | Key weights | Learning rate | Training length | Batch size | Validation/checkpoint | Task/head |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NEP | pre-trained NEP89 | energy, force, virial | \(\lambda_E=1\), \(\lambda_F=5\), \(\lambda_V=0.05\), \(\lambda_1=0.1\) | evolutionary NEP optimizer | 60000 generations | 5000 | held-out test used for evaluation; training output monitored | single NEP potential |
| MACE | MACE-MPA-0 medium | energy, force | energy 1.0, force 1.0 | 0.001 | 350 epochs | 64 | validation file or workflow validation split; best model evaluated on test set | multi-head disabled; single target-domain head |
| SevenNet | SevenNet workflow / SevenNet-Omni where used | energy, force, stress | force 0.1, stress \(10^{-6}\) | 0.005 | 100 epochs | 8 | best checkpoint from validation set | same checkpoint/task for fine-tuning and inference |

## Revision Made

- Add a short main-text statement that detailed fine-tuning settings are provided in the Supporting Information.
- Add an SI table with model-specific settings.
- Clarify whether multi-head fine-tuning was used for MACE.
- Clarify the SevenNet checkpoint/task used for fine-tuning and inference.
- State that fine-tuning protocol differences are part of the workflow comparison.

## Manuscript Text Added

```text
The fine-tuning settings were model-specific and are summarized in a Supporting Information table. NEP was fine-tuned from a pre-trained NEP89 initialization with energy, force, and virial terms in the GPUMD/NEP workflow. MACE was fine-tuned from the MACE-MPA-0 medium foundation model using energy and force losses with multi-head fine-tuning disabled. SevenNet was trained/fine-tuned using the SevenNet workflow with energy, force, and stress targets where supported. Because the training interfaces and fine-tuning settings differ across models, the comparison is interpreted as a practical workflow-level benchmark rather than an architecture-only controlled experiment.
```

