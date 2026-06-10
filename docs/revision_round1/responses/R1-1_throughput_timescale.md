# R1-1 Throughput and Accessible Time Scale

## Reviewer Comment

> A discussion and comparison of throughput on fixed hardware, and of the time and length scales needed to access the transport properties of interest, would help motivate the need to use a NNP over traditional AIMD and should be included.

## Response

We thank the reviewer for this valuable suggestion.

In the revised manuscript, we have added a discussion comparing the accessible simulation scales of AIMD and NNP-MD. The AIMD data used for dataset generation were obtained from \(2\times2\times2\) BZY cells containing 41 atoms and trajectories of approximately 10 ps. In contrast, the transport calculations employed \(4\times4\times4\) cells containing 328 atoms and production trajectories of 1 ns at four temperatures. Thus, the transport analysis required simulations approximately eight times larger in system size and two orders of magnitude longer in simulation time than those used in the AIMD dataset-generation stage.

We have clarified that AIMD was used to provide DFT-quality local proton environments and reference data, whereas NNP-MD enabled the larger cells, longer trajectories, multiple temperatures, and independent-trajectory sampling required for diffusion-coefficient and Arrhenius analyses. We have also clarified that the 1 ns production trajectories were used to compute MSD lag-time correlation functions up to 100 ps; the simulations were not limited to 100 ps, and the longer trajectories provide multiple time origins for the 100 ps lag-time window.

To address the reviewer's request for a hardware-based comparison, we have added a Supporting Information table summarizing representative throughput values measured on the production hardware used in this work. For a representative 1000 K case, the measured throughput was approximately 0.025 ns/day for AIMD, 37.1 ns/day for NEP/GPUMD, 1.37 ns/day for MACE/LAMMPS, and 3.51 ns/day for SevenNet/LAMMPS. These values demonstrate that NNP-MD extends accessible simulation time scales by more than one to three orders of magnitude relative to AIMD, enabling the nanosecond-scale sampling required for transport analysis.

The throughput values are provided as representative production-scale measurements and should not be interpreted as a controlled benchmark of software implementations or model architectures.

## Supporting Information Addition

Representative 1000 K values extracted from available production logs:

| Workflow | Engine | Cell | Production length | Hardware | Throughput |
| --- | --- | --- | --- | --- | --- |
| AIMD dataset generation | VASP | \(2\times2\times2\), 41 atoms | 10 ps/task | TSUBAME4.0 | 0.025 ns/day |
| NEP-MD | GPUMD | \(4\times4\times4\), 328 atoms | 1 ns/run | TSUBAME4.0, 1 H100 GPU | 37.1 ns/day |
| MACE-MD | LAMMPS/ML-MACE | \(4\times4\times4\), 328 atoms | 1 ns/run | TSUBAME4.0, 1 GPU | 1.37 ns/day |
| SevenNet-MD | LAMMPS/SevenNet | \(4\times4\times4\), 328 atoms | 1 ns/run | TSUBAME4.0, 1 GPU | 3.51 ns/day |
