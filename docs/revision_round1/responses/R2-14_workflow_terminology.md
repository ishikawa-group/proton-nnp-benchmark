# R2-14 Workflow Terminology

## Reviewer Comment

> Please elaborate what is meant by distinct workflow-level routes for transport simulation, and what a "deployed equivariant workflow" refers to.

## Response

We thank the reviewer for pointing out that these phrases were unclear. In the revised manuscript, we have removed vague terminology such as "workflow-level routes" and "deployed equivariant workflow" and replaced it with explicit descriptions of the simulation pathways used in this study.

Specifically, NEP was propagated using the GPUMD implementation, whereas MACE and SevenNet were propagated using their LAMMPS deployment interfaces. These choices reflect practical production workflows for each potential rather than a controlled architecture-only comparison. We have clarified that MD engine, deployment interface, fine-tuning protocol, and numerical settings can all contribute to the observed transport behavior.

The revised manuscript therefore describes the benchmark as a comparison of practical end-to-end fine-tuning and MD workflows for BZY proton transport. We avoid language suggesting that differences can be attributed solely to the underlying neural-network architecture.

## Revision Made

- Remove vague phrases such as "workflow-level routes" and "deployed equivariant workflow".
- Replace them with explicit labels: NEP/GPUMD, MACE/LAMMPS, and SevenNet/LAMMPS.
- Clarify that deployment pathway and MD engine are possible confounders.
- Use this terminology consistently with the workflow-level benchmark framing in R1-7 and R2-4.

## Manuscript Text Added

```text
In the transport simulations, NEP was evaluated with GPUMD, whereas MACE and SevenNet were evaluated through their LAMMPS deployment interfaces. These pathways differ in model architecture, pretraining history, fine-tuning interface, MD engine, and deployment implementation. The comparison is therefore interpreted as a practical end-to-end benchmark of fine-tuned potentials for BZY proton transport, not as an architecture-only controlled experiment.
```

