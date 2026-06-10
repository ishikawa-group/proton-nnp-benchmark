\begin{center}
\textbf{Response to Reviewers}\\
Manuscript ID: ao-2026-04355x\\
Title: Benchmarking the Neural-Network Potentials for Proton Diffusion in Y-Doped BaZrO$_3$\\
Authors: Long Yang and Atsushi Ishikawa
\end{center}

## Reviewer 1

### Reviewer 1 General comments

> Yang and Ishikawa study proton diffusion behavior in Y-doped BaZrO$_3$ with a number of foundation-model NNPs. The study is well motivated, the chosen BZY system and general computational setup is appropriate, and the conclusion that static accuracy does not guarantee good dynamics is salient, supported by the presented results, and broadly significant. However, additional characterization--particularly of the local proton structural and dynamic behavior--is needed to validate better against ground DFT and ensure that the favorable bulk-diffusion behavior is emerging from correct local chemistry. Additionally, the conclusions about model differences are not justified, as the differences are within sampling error and may be explained by setup differences. I recommend the manuscript for publication once the following major revisions are made.

### Reply

We sincerely thank the reviewer for the careful evaluation of our manuscript and for the constructive comments. We have revised the manuscript and Supporting Information accordingly. In particular, we added throughput comparisons, NVE/NVT validation, dopant/proton-arrangement controls, local proton-dynamics descriptors benchmarked against AIMD, propagated Arrhenius uncertainties, and a more cautious workflow-level interpretation of the model comparison. Our point-by-point responses are provided below.

### Comment #1

> A discussion and comparison of throughput on fixed hardware, and of the time and length scales needed to access the transport properties of interest, would help motivate the need to use a NNP over traditional AIMD and should be included.

### Reply
We thank the reviewer for this valuable suggestion.

In the revised manuscript, we have added a discussion comparing the accessible simulation scales of AIMD and NNP-MD. The AIMD data used for dataset generation were obtained from $2\times2\times2$ BZY cells containing 41 atoms and trajectories of approximately 10 ps. In contrast, the transport calculations employed $4\times4\times4$ cells containing 328 atoms and production trajectories of 1 ns at four temperatures. Thus, the transport analysis required simulations approximately eight times larger in system size and two orders of magnitude longer in simulation time than those used in the AIMD dataset-generation stage.

We have clarified that AIMD was used to provide DFT-quality local proton environments and reference data, whereas NNP-MD enabled the larger cells, longer trajectories, multiple temperatures, and independent-trajectory sampling required for diffusion-coefficient and Arrhenius analyses. We have also clarified that the 1 ns production trajectories were used to compute MSD lag-time correlation functions up to 100 ps; the simulations were not limited to 100 ps, and the longer trajectories provide multiple time origins for the 100 ps lag-time window.

To address the reviewer's request for a hardware-based comparison, we have added a Supporting Information table summarizing representative throughput values measured on the production hardware used in this work. For a representative 1000 K case, the measured throughput was approximately 0.025 ns/day for AIMD, 37.1 ns/day for NEP/GPUMD, 1.37 ns/day for MACE/LAMMPS, and 3.51 ns/day for SevenNet/LAMMPS. These values demonstrate that NNP-MD extends accessible simulation time scales by more than one to three orders of magnitude relative to AIMD, enabling the nanosecond-scale sampling required for transport analysis.

The throughput values are provided as representative production-scale measurements and should not be interpreted as a controlled benchmark of software implementations or model architectures.

**Throughput summary included in the Supporting Information:**

| Workflow | Cell | Length | Throughput |
| --- | --- | --- | ---: |
| AIMD/VASP | $2\times2\times2$, 41 atoms | 10 ps/task | 0.025 ns/day |
| NEP/GPUMD | $4\times4\times4$, 328 atoms | 1 ns/run | 37.1 ns/day |
| MACE/LAMMPS | $4\times4\times4$, 328 atoms | 1 ns/run | 1.37 ns/day |
| SevenNet/LAMMPS | $4\times4\times4$, 328 atoms | 1 ns/run | 3.51 ns/day |


To address this point in the revised manuscript and Supporting Information, we have made the following changes:

- Added a throughput and accessible-time-scale comparison between AIMD and NNP-MD.
- Added representative production throughput values in the Supporting Information.
- Clarified that 1 ns production trajectories were used to generate 100 ps MSD lag-time correlation windows.

\medskip

<!-- revised-text-start -->
**Revised text added or modified:**

\noindent\textcolor{red}{``MD simulations were conducted at temperatures of 700, 850, 1000, and 1150 K using a common time step of 0.5 fs. All production runs used 2,000,000 steps, corresponding to 1 ns.''} (revised manuscript, p. 6, Methods, Long-Time MD Benchmark Conditions)

\noindent\textcolor{red}{``The fitting procedure for the diffusion constant was performed on the processed mean-squared displacement (MSD) analysis series used consistently across all model workflows. The 1 ns production trajectories were analyzed using a maximum MSD lag-time window of 100 ps at the common 0.5 fs integration step, providing multiple time origins for each diffusion estimate.''} (revised manuscript, p. 7, Methods, Diffusion Extraction and Statistical Controls)

\noindent\textcolor{red}{``Representative production throughputs were 0.025 ns/day for AIMD, 37.1 ns/day for NEP/GPUMD, 1.37 ns/day for MACE/LAMMPS, and 3.51 ns/day for SevenNet/LAMMPS.''} (Supporting Information, Table S1, p. S-6)

<!-- revised-text-end -->






\newpage

### Comment #2

> Energy conservation should be validated with a NVE simulation and it should be shown that the thermostat does not materially affect diffusion.

### Reply
We thank the reviewer for pointing out this important validation step. To test numerical stability and the possible influence of thermostatting, we performed additional paired NVT/NVE validation trajectories at 1000 K using the same $4\times4\times4$ BZY cell and the same 0.5 fs time step as in the production simulations. These validation calculations were performed for all three production workflows: NEP/GPUMD, MACE/LAMMPS, and SevenNet/LAMMPS. For each workflow, three independent validation trajectories were generated, resulting in a total of nine paired NVT/NVE trajectories.

The NVE trajectories were initialized from equilibrated NVT configurations and propagated for 1 ns. Across the nine paired validation trajectories, the mean NVE total-energy drift was $0.0076 \pm 0.0012$ meV atom$^{-1}$ ps$^{-1}$, and the NVE total-energy range was $8.2 \pm 1.3$ meV atom$^{-1}$. These values indicate that the total-energy drift remains small on the validation timescale.

We also compared proton mean-square displacement (MSD) curves from paired NVT and NVE trajectories using the same 100 ps maximum MSD lag-time window as in the production diffusion analysis. The fitted proton MSD slopes were $1.59 \pm 0.22$ $\text{\AA}^2$ ps$^{-1}$ for NVT and $1.82 \pm 0.24$ $\text{\AA}^2$ ps$^{-1}$ for NVE, corresponding to an average NVE/NVT slope difference of $16 \pm 23$\% across the paired runs. The ensemble spread is comparable to the trajectory-to-trajectory uncertainty, indicating that thermostatting does not materially alter the short-time proton MSD behavior within uncertainty on this validation timescale.

We have added the NVE total-energy drift and NVT/NVE MSD comparison to the Supporting Information and added a short discussion in the revised manuscript. We emphasize that these validation trajectories are used as numerical controls; the production diffusion coefficients and Arrhenius analysis remain based on the production NVT protocol.

**Numerical summary:**

\begin{center}
\begin{tabular}{@{}lll@{}}
\toprule
Quantity & Mean $\pm$ SD & $n$ \\
\midrule
NVE energy drift & $0.0076 \pm 0.0012$ meV atom$^{-1}$ ps$^{-1}$ & 9 \\
NVE energy range & $8.2 \pm 1.3$ meV atom$^{-1}$ & 9 \\
NVT MSD slope & $1.59 \pm 0.22$ $\text{\AA}^2$ ps$^{-1}$ & 9 \\
NVE MSD slope & $1.82 \pm 0.24$ $\text{\AA}^2$ ps$^{-1}$ & 9 \\
NVE minus NVT slope change & $16 \pm 23$\% & 9 \\
\bottomrule
\end{tabular}
\end{center}


**Supporting Information additions:**

\noindent\textcolor{red}{``Figure S5. NVE total-energy change over 1 ns validation trajectories.''} (Supporting Information, p. S-6)

\noindent\textcolor{red}{``Figure S6. NVT/NVE proton MSD comparison at 1000 K.''} (Supporting Information, p. S-7)

![NVE total-energy change over 1 ns validation trajectories.](../../figures/R1-2/fig_R1-2_three_model_1ns_nve_energy_drift.png){ width=78% }

![NVT/NVE proton MSD comparison at 1000 K.](../../figures/R1-2/fig_R1-2_three_model_1ns_nvt_nve_msd.png){ width=92% }


To address this point in the revised manuscript and Supporting Information, we have made the following changes:

- Added NVE total-energy drift validation.
- Added paired NVT/NVE proton MSD comparison.
- Added a short manuscript discussion clarifying that the thermostat does not materially alter proton mobility on the validation timescale.

\medskip

<!-- revised-text-start -->
**Revised text added or modified:**

\noindent\textcolor{red}{``NVE validation trajectories were performed to evaluate total-energy conservation, and paired NVT/NVE trajectories were analyzed to assess whether thermostatting materially alters the short-time proton MSD behavior within trajectory-to-trajectory uncertainty on the validation time scale.''} (Supporting Information, Section S6, p. S-6--S-7; Figures S5 and S6)

<!-- revised-text-end -->






\newpage

### Comment #3

> Finite size and dopant ordering effects should be analyzed. In particular, it is unclear whether the 4x4x4 production cell is simply a replication of the smaller 2x2x2. If so, Y and H atoms will be artificially ordered, which could distort results.

### Reply
We thank the reviewer for raising this important point. We agree that artificial dopant/proton ordering can bias proton transport in acceptor-doped BaZrO$_3$, and that the construction of the production cell should be made explicit.

In the revised manuscript, we have clarified that the $4\times4\times4$ production cell was not generated by direct replication of the $2\times2\times2$ AIMD cell. The AIMD structures used $2\times2\times2$ cells containing one Y dopant and one protonic defect for DFT-based sampling and labeling. The production NNP-MD cell was generated as a $4\times4\times4$ BZY cell containing 64 B sites, of which 8 Zr sites were replaced by Y, together with 8 protonic defects. The dopant and proton placements were generated with distance constraints rather than by periodic replication of a smaller doped/protonated cell. For the current production structure, the minimum Y--Y separation is 5.93 $\text{\AA}$ and the minimum H--H separation is 2.11 $\text{\AA}$.

To address the remaining dopant/proton-arrangement concern, we added a NEP-MD control calculation using an alternative $4\times4\times4$ Y/H arrangement with the same composition, cell size, temperature, and diffusion-analysis protocol as the production calculation. At 1000 K, the production arrangement gives $D_\mathrm{H}=2.34\times10^{-5}\pm1.38\times10^{-6}$ cm$^2$ s$^{-1}$, while the alternative control gives $D_\mathrm{H}=2.46\times10^{-5}\pm3.35\times10^{-6}$ cm$^2$ s$^{-1}$ from three trajectories. The mean values differ by approximately 5%, and the two values remain within the same order of magnitude and within the trajectory-to-trajectory uncertainty of the control calculation.

This control supports that the 1000 K proton mobility is not dominated by a single dopant/proton ordering. At the same time, we now state explicitly that this control addresses dopant/proton arrangement effects within the $4\times4\times4$ production-cell protocol. A systematic finite-size convergence study over multiple cell sizes was not performed and remains a limitation of the present benchmark.


**Arrangement-control summary:**

| Arrangement | Construction | Min Y--Y | Min H--H | $D_\mathrm{H}$ at 1000 K |
| --- | --- | ---: | ---: | ---: |
| Production | independent $4\times4\times4$ | 5.93 $\text{\AA}$ | 2.11 $\text{\AA}$ | $(2.34 \pm 0.14)\times10^{-5}$ cm$^2$ s$^{-1}$ |
| Alternative | independent $4\times4\times4$ | 5.93 $\text{\AA}$ | 2.47 $\text{\AA}$ | $(2.46 \pm 0.34)\times10^{-5}$ cm$^2$ s$^{-1}$ |


**Supporting Information additions:**

\noindent\textcolor{red}{``Table S2. Production and alternative dopant/proton arrangement control at 1000 K.''} (Supporting Information, p. S-7)

\noindent\textcolor{red}{``Figure S7. Production and alternative dopant/proton arrangement control at 1000 K.''} (Supporting Information, p. S-8)

![Production and alternative dopant/proton arrangement control at 1000 K.](../../figures/R1-3/fig_R1-3_dopant_ordering_1000K_diffusion_control.png){ width=58% }

To address this point in the revised manuscript and Supporting Information, we have made the following changes:

- State explicitly that the $4\times4\times4$ cell was independently generated and was not a periodic replication of a $2\times2\times2$ doped/protonated AIMD cell.
- Add construction details: 64 B sites, 8 Y dopants, 8 protons, 328 atoms, 12.5% Y on the B sublattice.
- Add a limitation sentence that finite dopant/proton configurational sampling remains a source of uncertainty.
- Report that the alternative arrangement gives transport behavior within the statistical spread of the production result.

\medskip

<!-- revised-text-start -->
**Revised text added or modified:**

\noindent\textcolor{red}{``The production NNP-MD cell was generated as an independent $4\times4\times4$ BZY cell containing 64 B sites, of which 8 Zr sites were replaced by Y, together with 8 protonic defects; it was not constructed by direct replication of a smaller doped/protonated AIMD cell.''} (revised manuscript, p. 4, Methods, Computational Model of BZY; Supporting Information, Table S2 and Figure S7)

<!-- revised-text-end -->



\newpage




\newpage

### Comment #4

> I have some concerns with the NNP fine-tuning procedure. In particular, it appears a naive fine-tuning scheme was used. Naive fine-tuning tends to overfit on the finetuning data, which can catastrophically degrade performance on even marginally out-of-distribution configurations, with the severity somewhat dependent on NNP architecture. In this case, it is clear that the finetuning improves accuracy across all cases. However, care should be taken in using the fine-tuned NNP in even marginally different chemical conditions.

### Reply
We thank the reviewer for this important caution. We agree that fine-tuning a pre-trained neural-network potential on a focused dataset should not be interpreted as producing a broadly transferable potential. In the revised manuscript, we have clarified that the fine-tuned models are target-domain potentials for the sampled Y-doped BaZrO$_3$ proton-diffusion environments, not general-purpose models for arbitrary compositions, hydration states, defect concentrations, interfaces, or substantially different local chemistries.

We have revised the fine-tuning description to make the workflow and scope more explicit. NEP was fine-tuned from a pre-trained NEP89 initialization, MACE from the MACE-MPA-0 medium foundation model, and SevenNet from SevenNet-Omni. All three models were adapted using the same DFT-labeled BZY source pool and evaluated on held-out configurations from the same target domain. Thus, the comparison tests target-domain adaptation for BZY proton diffusion rather than out-of-distribution transferability.

To address the risk of overfitting, the revised manuscript now emphasizes the validation layers used in the benchmark: held-out static evaluation structures for energy and force errors, local structural diagnostics against AIMD, pre-trained versus fine-tuned transport comparisons, and diffusion-regime checks for the trajectories used to extract transport coefficients. These checks do not prove transferability outside the sampled domain, but they reduce the risk that the reported behavior is only a memorization of the training configurations used for parameter updates.

We have therefore softened the claims about model generality and added a scope statement noting that applications to different dopant concentrations, hydration levels, interfacial structures, strain states, grain boundaries, or other defect chemistries would require additional validation or further data augmentation.

To address this point in the revised manuscript and Supporting Information, we have made the following changes:

- Clarify that the fine-tuned models are target-domain BZY potentials, not broadly transferable universal potentials.
- Add a sentence that the benchmark evaluates interpolation/generalization within the sampled BZY proton-diffusion domain, not extrapolation to different chemistry.
- Mention held-out static evaluation, AIMD structural diagnostics, pre-trained versus fine-tuned transport comparison, and diffusion-regime checks as safeguards against pure training-set memorization.
- Add a limitation statement that different dopant concentrations, hydration states, interfaces, grain boundaries, or strain states require additional validation.

\medskip

<!-- revised-text-start -->
**Revised text added or modified:**

\noindent\textcolor{red}{``NEP was fine-tuned using the GPUMD/NEP workflow with pre-trained NEP89 initialization, MACE was fine-tuned through the official MACE training interface from the MACE-MPA-0 medium foundation model, and SevenNet was fine-tuned via the SevenNet training interface from SevenNet-Omni.''} (revised manuscript, p. 6, Methods, Fine-Tuning Procedure; Supporting Information, Table S5, p. S-10)

\noindent\textcolor{red}{``The current benchmark specifically targets one compound, Y-doped BaZrO$_3$, and should not be seen as a general ranking for all ionic materials.''} (revised manuscript, p. 19, Results and Discussion)

<!-- revised-text-end -->



\newpage




\newpage

### Comment #5

> Some characterization of the fine-grained proton structure and transport properties must be included; the structural validation provided is insufficient. This will help motivate that the favorable bulk diffusion observed is emerging from the right local dynamics. At least two of the following should be included and compared to short AIMD trajectories: proton residence times near Y versus Zr-rich regions; O-H reorientation correlation times; O-H bond-switching statistics; proton transfer coordinate distributions; O-O distances at successful transfer events; local Y-H trapping/de-trapping rates; fraction of time spent in associated versus non-associated proton configurations.

### Reply
We thank the reviewer for this important suggestion. We agree that radial distribution functions alone do not fully validate the local proton dynamics underlying the bulk diffusion coefficients.

In the revised work, we added three local proton-dynamics analyses at 1000 K and compared the NNP-MD trajectories with short AIMD reference trajectories: (i) O-H bond-switching statistics, (ii) proton-transfer coordinate distributions, and (iii) Y-associated versus non-associated proton fractions based on the nearest Y-H distance. The O-H bond switching was evaluated by assigning each proton to its nearest oxygen and counting persistent changes in the nearest-O identity; a reassignment was counted only when the new nearest-O identity persisted for at least 1 ps. This filters transient nearest-neighbor flickering and focuses on chemically sustained O-H reassignment events. The proton-transfer coordinate was defined as the difference between the second-nearest and nearest O-H distances, which measures whether the proton is localized on one oxygen or approaches a shared-transfer geometry. The Y-associated fraction was evaluated using a nearest Y-H distance cutoff of 3.0 $\text{\AA}$, chosen to represent the Y--H association region identified from the Y--H radial distribution behavior. The 1 ps persistence threshold for O--H switching was used to remove transient nearest-neighbor flickering; shorter thresholds increase absolute switching counts but do not change the qualitative comparison.

These additional analyses show that the fine-tuned models retain key features of the local proton environments sampled by AIMD, including short O-H bonding distances and finite persistent O-H bond-switching events. They also reveal model-dependent differences in local proton trapping and transfer-coordinate statistics. We have therefore revised the discussion to avoid relying only on bulk diffusion agreement and to state more explicitly that the transport comparison is supported by local structural and dynamic validation, but should not be interpreted as a universal architecture ranking.

The new results are included in the Supporting Information as a local proton-dynamics validation figure and summary table.


**Local descriptor summary:**

| Ref./model | O-H switch rate (H$^{-1}$ ps$^{-1}$) | Y-associated fraction | Mean O-H ($\text{\AA}$) | Transfer coordinate ($\text{\AA}$) |
| --- | ---: | ---: | ---: | ---: |
| AIMD | $0.289 \pm 0.053$ | $0.724 \pm 0.103$ | $1.016 \pm 0.006$ $\text{\AA}$ | $0.810 \pm 0.035$ $\text{\AA}$ |
| NEP | $0.227 \pm 0.014$ | $0.636 \pm 0.023$ | $0.997 \pm 0.003$ $\text{\AA}$ | $0.980 \pm 0.011$ $\text{\AA}$ |
| MACE | $0.232 \pm 0.002$ | $0.518 \pm 0.026$ | $1.003 \pm{<}0.001$ $\text{\AA}$ | $0.941 \pm 0.003$ $\text{\AA}$ |
| SevenNet | $0.240 \pm 0.008$ | $0.589 \pm 0.039$ | $0.998 \pm 0.002$ $\text{\AA}$ | $0.983 \pm 0.003$ $\text{\AA}$ |


**Supporting Information additions:**

\noindent\textcolor{red}{``Table S3. Local proton-dynamics descriptor summary at 1000 K.''} (Supporting Information, p. S-8)

\noindent\textcolor{red}{``Figure S8. Local proton-dynamics descriptors at 1000 K compared with AIMD.''} (Supporting Information, p. S-9)

![Local proton-dynamics descriptors at 1000 K compared with AIMD.](../../figures/R1-5/fig_R1-5_local_proton_dynamics_1000K.png){ width=92% }

To address this point in the revised manuscript and Supporting Information, we have made the following changes:

- Add a short paragraph in Results and Discussion stating that local proton dynamics were benchmarked against AIMD using O-H bond switching, proton-transfer coordinate distributions, and Y-associated fractions.
- Avoid claiming that exact AIMD and NNP switching rates must match quantitatively, because AIMD and NNP-MD differ in cell size and accessible trajectory length.
- Use these analyses to support local-chemistry validation and to moderate claims about model architecture differences.

\medskip

<!-- revised-text-start -->
**Revised text added or modified:**

\noindent\textcolor{red}{``Local proton dynamics were analyzed using persistent O-H bond switching, proton-transfer coordinate distributions, and Y-associated versus non-associated proton fractions. These descriptors were compared with short AIMD reference trajectories at 1000 K.''} (Supporting Information, Section S8, Table S3 and Figure S8, p. S-8--S-9)

<!-- revised-text-end -->



\newpage




\newpage

### Comment #6

> More effort should be taken to disentangle error/deviation from experiment attributable to the NNP versus the underlying DFT training data and other setup artifacts. In particular, there is a logical error comparing NNP results directly to experiment without DFT as an intermediate. If, for instance, MACE has lower DFT force and energy errors but gives a diffusion trend slightly farther from experiment, that may reflect DFT error, finite-size error, missing nuclear quantum effects, dopant-ordering artifacts, or experimental-comparison issues, not a failure of MACE. Comparing the fine-tuned data to the unrefined NNP helps provide a picture here, but these competing effects should be enumerated and explored in more detail.

### Reply
We thank the reviewer for pointing out this important interpretational issue. We agree that agreement or disagreement with experiment cannot be assigned solely to the NNP architecture. The NNPs are trained to reproduce the underlying DFT reference data, and transport deviations from experiment may also arise from the DFT functional, finite cell size, dopant/proton ordering, classical treatment of the nuclei, absence of nuclear quantum effects, differences between the simulated and experimental compositions or hydration states, and details of the MD workflow.

In the revised manuscript, we have reframed the experimental comparison as an external transport-level reference rather than as a direct measure of NNP correctness. We now avoid statements implying that a model is intrinsically superior or inferior only because its Arrhenius parameters are closer to experiment. Instead, we describe the comparison as a workflow-level benchmark in which static DFT consistency, AIMD-level local structural and proton-dynamics checks, diffusion-regime diagnostics, pre-trained to fine-tuned changes, and experimental transport trends are considered together.

To provide a DFT-level intermediate, we have added and emphasized AIMD-based local proton descriptors before making the comparison to experiment. These include persistent O-H bond-switching statistics, proton-transfer coordinate distributions, and Y-associated versus non-associated proton fractions at 1000 K. This additional comparison tests whether the NNP trajectories reproduce the local proton chemistry sampled by AIMD, rather than relying only on bulk diffusion coefficients.

We have also added or clarified several setup controls that address non-NNP sources of deviation. First, additional NVE and paired NVT/NVE control simulations were analyzed to check energy conservation and thermostat influence. Second, an alternative dopant/proton arrangement control was added to assess whether the 1000 K diffusion coefficient remains in the same range under a different local arrangement. Third, the discussion now explicitly enumerates remaining sources of discrepancy, including DFT functional error, finite-size effects, dopant/proton ordering, missing nuclear quantum effects, experimental-composition differences, and MD-engine differences.

Therefore, the revised interpretation is that static accuracy alone does not determine transport reliability, while the apparent transport behavior should be understood within DFT, setup, workflow, and sampling uncertainties. The comparison with experiment is retained as a useful external transport reference, but it is no longer presented as a direct decomposition of NNP error or as an architecture-only ranking.

**Related evidence:**

- R1-2 energy conservation and thermostat control: Figures S5 and S6.
- R1-3 dopant/proton arrangement control: Table S2 and Figure S7.
- R1-5 local proton dynamics against AIMD: Table S3 and Figure S8.

To address this point in the revised manuscript and Supporting Information, we have made the following changes:

- The experiment comparison is now described as an external transport-level reference, not as a direct proof of NNP correctness.
- The manuscript now uses AIMD-based local proton descriptors as an intermediate validation layer between DFT-labeled training data and experimental transport comparison.
- The discussion now enumerates competing non-NNP error sources, including DFT functional error, finite-size effects, dopant/proton ordering, classical nuclei and missing nuclear quantum effects, experimental-composition differences, thermostat choices, and MD-engine differences.
- Model-failure and architecture-ranking language has been replaced with workflow-level and uncertainty-aware language.
- This response is coordinated with the added controls in R1-2, R1-3, R1-5, and the softened architecture interpretation in R1-7.

\medskip

<!-- revised-text-start -->
**Revised text added or modified:**

\noindent\textcolor{red}{``The comparison focuses on bulk-like activation trends, so factors such as grain boundaries, dopant ordering, and hydration-state variability are outside the scope of this work.''} (revised manuscript, p. 19, Results and Discussion)

\noindent\textcolor{red}{``The comparison with experiment is used as an external transport-level reference rather than as a direct decomposition of NNP error from DFT, finite-size, nuclear-quantum, or experimental-composition effects.''} (revised manuscript, p. 18, Results and Discussion, Temperature-Dependent Diffusion and Arrhenius Analysis)

<!-- revised-text-end -->






\newpage

### Comment #7

> The differences between the three NNPs on diffusion are all within sampling error of each other, and the NNP comparison is potentially confounded by MD engine differences and differences in the fine tuning setup. As such, conclusions about diffusion behavior differences motivated by NNP model architecture are not justified by the provided data.

### Reply
We thank the reviewer for this important clarification. We agree that the diffusion results should not be interpreted as a clean architecture-only comparison. The three models were evaluated through practical production workflows, and the comparison can be influenced by finite sampling, fine-tuning details, MD engines, thermostat implementations, and numerical settings. Therefore, we have revised the manuscript to avoid attributing the observed diffusion differences solely to NNP architecture.

In the revised manuscript, we now describe the study as a workflow-level benchmark of fine-tuned neural-network potentials for BZY proton transport. We have softened model-ranking language and removed statements implying that one architecture is intrinsically superior based only on the Arrhenius comparison. Where the diffusion coefficients overlap within uncertainty, we now state this explicitly and interpret the differences cautiously.

The central conclusion has been reframed as follows: comparable static energy/force accuracy does not by itself guarantee equally reliable transport behavior, and transport-focused benchmarks require additional validation layers, including local proton-structure checks, diffusion-regime diagnostics, pre-trained versus fine-tuned comparisons, and uncertainty-aware Arrhenius analysis. This revised framing preserves the main contribution of the work while avoiding unsupported architecture-level claims.

To address this point in the revised manuscript and Supporting Information, we have made the following changes:

- Replace architecture-ranking language with workflow-level benchmark language.
- State that diffusion differences are interpreted with sampling uncertainty and MD-engine differences in mind.
- Avoid claims that NEP, MACE, or SevenNet is intrinsically better solely from the diffusion comparison.
- Emphasize robust conclusions:
  - Static RMSE ranking does not map directly onto transport behavior.
  - Local proton dynamics and diffusion-regime validation are required.
  - PT-to-FT comparisons are informative for target-domain adaptation.
  - Experimental comparison is an external reference, not a direct architecture ranking.

\medskip

<!-- revised-text-start -->
**Revised text added or modified:**

\noindent\textcolor{red}{``The model ordering depends on the benchmark layer considered. MACE gives the lowest static RMSE on the held-out static evaluation set, whereas the transport-level Arrhenius parameters from the three workflows are similar within propagated uncertainty and do not follow the static-RMSE ordering. Under the present fixed-cell protocol, the NEP/GPUMD activation-energy estimate lies closest to the available experimental reference, but this should be interpreted as a workflow-level observation rather than a universal architecture ranking.''} (revised manuscript, p. 19, Conclusions)

<!-- revised-text-end -->






\newpage

## Reviewer 2

### Reviewer 2 General comments

> The manuscript titled "Benchmarking the Neural-Network Potentials for Proton Diffusion in Y-doped BaZrO$_3$" includes a relevant case study on using machine learned interatomic potentials (MLIPs) for proton diffusion in a common proton conducting ceramic. The authors benchmark and fine tune a series of three pre trained foundational MLIPs on a curated dataset, contrasting single point errors on a test set with deviations in diffusion coefficients and extrapolated barrier heights versus experiment, concluding that errors in single point tests are insufficient to predict errors in transport properties. While the exercise of fine tuning and comparing foundational MLIPs on this system is of interest, there are numerous major details that need to be addressed in order to support the main conclusion of this work and render it acceptable for publication.

### Reply
We sincerely thank the reviewer for the careful assessment of our manuscript and for recognizing the relevance of benchmarking fine-tuned MLIPs for proton diffusion in Y-doped BaZrO$_3$. We agree that the original manuscript required additional methodological detail, uncertainty analysis, and stronger support for the central conclusion. In the revised manuscript and Supporting Information, we have expanded the description of the static evaluation set, clarified dataset construction and split usage, added propagated Arrhenius uncertainties for both $E_a$ and $D_0$, provided detailed fine-tuning settings for all three workflows, clarified the AIMD and NNP-MD ensembles and fixed-cell protocol, added additional local proton-dynamics descriptors benchmarked against AIMD, and revised the discussion to avoid overinterpreting model differences as architecture-only effects. Our point-by-point responses to the individual comments are provided below.

\newpage

### Comment #1

> The manuscript does not contain an adequate description of this test set. How many structures were included in the test set? How were they selected?

### Reply
We thank the reviewer for pointing out that the static evaluation set was not described sufficiently. In the revised manuscript, we have added the number of structures and the selection protocol for the held-out static benchmark.

The final DFT-labeled dataset contains 500 configurations selected from the merged AIMD-derived pool using SOAP/FPS diversity selection. From this common source pool, 50 configurations were reserved as a held-out static evaluation set and were not used for parameter updates. The remaining configurations were used for model training and, where required by a specific training workflow, internal validation/model selection. The same held-out evaluation configurations were used to evaluate the fine-tuned NEP, MACE, and SevenNet models in the static benchmark.

The held-out configurations are independent at the configuration level from the training configurations used for parameter updates. They were selected from the same AIMD-derived BZY proton-containing configuration pool and therefore test interpolation/generalization within the sampled target domain rather than extrapolation to unrelated chemistries. We have clarified this point in the dataset-construction section and in the caption/discussion of the static benchmark figure.

Because the native training workflows differ in their validation/checkpoint-selection conventions, the held-out set should be interpreted as a common target-domain static evaluation set rather than a package-independent blind test in all workflows.

To address this point in the revised manuscript and Supporting Information, we have made the following changes:

- State that the final labeled dataset contains 500 configurations.
- State that 50 configurations were reserved as a common held-out static evaluation set.
- Clarify that these structures were not used for parameter updates.
- Clarify that the held-out set samples the same AIMD-derived BZY proton-diffusion domain and is therefore a target-domain held-out evaluation set, not a broad out-of-distribution test.
- Add a clarification that the held-out set functions as a common target-domain static evaluation set given workflow-specific validation conventions.

\medskip

<!-- revised-text-start -->
**Revised text added or modified:**

\noindent\textcolor{red}{``The final labeled set contains 500 configurations and was used as the common source pool for all NNP fine-tuning tasks. Held-out data were used for model selection and evaluation according to the conventions of each training workflow.''} (revised manuscript, p. 5, Methods, DFT Dataset Construction and Labeling)

<!-- revised-text-end -->



\newpage


\newpage

### Comment #2

> Making the claim that "static" benchmarks are incomplete when compared to transport properties such as diffusion coefficients depends significantly on the specific structures used in the static benchmark.

### Reply
We thank the reviewer for this clarification. We agree that the meaning of a static benchmark depends on the configurations included in the held-out static evaluation set. In the revised manuscript, we have clarified that our static benchmark is an energy/force consistency test on held-out DFT-labeled configurations from the sampled BZY proton-containing dataset. It should not be interpreted as a complete kinetic validation of all possible proton-transfer pathways or transition states.

The held-out static evaluation set contains AIMD-derived and thermally perturbed BZY configurations selected from the same target-domain data pool used for fine-tuning. It therefore probes model consistency for local environments represented in the sampled dataset. However, it does not constitute an explicit minimum-energy-path or transition-state benchmark for proton transfer and hydroxide reorientation. We have added this distinction to avoid overgeneralizing the static RMSE results.

Accordingly, the revised manuscript frames the static benchmark as a necessary first validation layer rather than a sufficient test of transport reliability. The main conclusion is not that every possible static benchmark must fail to predict diffusion, but that conventional held-out energy/force errors on sampled configurations do not by themselves establish reliable long-time proton transport. Targeted kinetic tests, such as proton-transfer barriers or transition-path benchmarks, would provide complementary information and are now noted as a useful extension.

To address this point in the revised manuscript and Supporting Information, we have made the following changes:

- Clarify that the static benchmark uses held-out DFT-labeled configurations from the sampled BZY data pool.
- State that the held-out static evaluation set is not an explicit transition-state or minimum-energy-path benchmark.
- Reframe static RMSE as a necessary but insufficient validation layer.
- Avoid implying that all possible static benchmarks are inadequate.
- Mention explicit barrier/pathway tests as complementary kinetic validation.

\medskip

<!-- revised-text-start -->
**Revised text added or modified:**

\noindent\textcolor{red}{``These results establish the static benchmark for the workflow-level comparison; the three models do not perform identically, but all provide a workable local description of the DFT reference surface.''} (revised manuscript, p. 9, Results and Discussion, Static Prediction Accuracy)

\noindent\textcolor{red}{``The implications of this static ranking for transport are evaluated in the following sections.''} (revised manuscript, p. 9, Results and Discussion, Static Prediction Accuracy)

<!-- revised-text-end -->



\newpage


\newpage

### Comment #3

> Please include error bars for the fit activation energy and D0 to support the claim that the ranking between models is precise enough to be statistically meaningful.

### Reply
We thank the reviewer for this important point. We agree that the diffusion-coefficient uncertainties should be propagated to the Arrhenius parameters and that model rankings should not be overinterpreted when the resulting confidence intervals overlap.

In the revision, we have propagated the uncertainty in the diffusion coefficients to the fitted activation energy and prefactor using a Monte Carlo resampling procedure. For each model and state, diffusion coefficients were sampled from the reported mean and standard deviation at each temperature using a positive log-normal approximation, and the Arrhenius relation was refitted for each resampled dataset. The resulting distributions were used to estimate uncertainties and 95% confidence intervals for both $E_a$ and $D_0$.

The resulting fine-tuned activation energies are NEP: $0.428 \pm 0.027$ eV, MACE: $0.416 \pm 0.034$ eV, and SevenNet: $0.408 \pm 0.043$ eV, where the uncertainty denotes one standard deviation from the Monte Carlo propagation. The corresponding 95% confidence intervals overlap substantially. We have therefore revised the text to avoid claiming a statistically precise ranking among the three fine-tuned models based solely on $E_a$. Instead, the revised manuscript emphasizes that all three fine-tuned models produce transport parameters in a similar range, while the broader conclusion remains that static accuracy alone is not sufficient for validating transport behavior.

We have added the propagated Arrhenius uncertainties to the Supporting Information as both a summary table and an uncertainty bar plot, and modified the main-text discussion accordingly.


**Arrhenius uncertainty summary:**

| Model | State | $E_a \pm$ SD (eV) | 95% CI for $E_a$ (eV) | $D_0$ 95% CI (cm$^2$ s$^{-1}$) |
| --- | --- | ---: | ---: | ---: |
| NEP | FT | $0.428 \pm 0.027$ | 0.377--0.484 | $1.84\times10^{-3}$--$6.59\times10^{-3}$ |
| MACE | FT | $0.416 \pm 0.034$ | 0.352--0.487 | $1.38\times10^{-3}$--$6.31\times10^{-3}$ |
| SevenNet | FT | $0.408 \pm 0.043$ | 0.328--0.497 | $1.09\times10^{-3}$--$7.76\times10^{-3}$ |
| NEP | PT | $0.321 \pm 0.026$ | 0.270--0.372 | $7.04\times10^{-4}$--$2.57\times10^{-3}$ |
| MACE | PT | $0.352 \pm 0.017$ | 0.318--0.387 | $1.17\times10^{-3}$--$2.68\times10^{-3}$ |
| SevenNet | PT | $0.348 \pm 0.030$ | 0.288--0.404 | $8.15\times10^{-4}$--$4.18\times10^{-3}$ |


**Supporting Information additions:**

\noindent\textcolor{red}{``Table S4. Uncertainty propagation for fitted Arrhenius parameters.''} (Supporting Information, p. S-9)

\noindent\textcolor{red}{``Figure S9. Uncertainty propagation for activation energy and diffusion prefactor.''} (Supporting Information, p. S-10)

![Uncertainty propagation for activation energy and diffusion prefactor.](../../figures/R2-3/fig_R2-3_arrhenius_parameter_uncertainty.png){ width=86% }

To address this point in the revised manuscript and Supporting Information, we have made the following changes:

- Add Arrhenius parameter uncertainties to the Supporting Information.
- State in the main text that the fine-tuned $E_a$ confidence intervals overlap.
- Remove or soften any language implying statistically precise ranking among fine-tuned models.
- Retain the broader conclusion that static accuracy does not by itself guarantee transport validation.

\medskip

<!-- revised-text-start -->
**Revised text added or modified:**

\noindent\textcolor{red}{``Arrhenius parameter uncertainties were estimated by resampling the temperature-dependent diffusion coefficients and refitting the Arrhenius relation.''} (Supporting Information, Table S4 and Figure S9, p. S-9--S-10)

<!-- revised-text-end -->



\newpage


\newpage

### Comment #4

> Three foundational models are fine tuned in this work, all of which have significant differences in both architecture and datasets trained to.

### Reply
We thank the reviewer for this comment. We agree that the pre-trained models differ not only in architecture but also in pretraining data, intended scope, and deployment pathway. In the revised manuscript, we have added a concise description of the three starting models and have clarified that the comparison should not be interpreted as an architecture-only comparison.

The three fine-tuning workflows start from different pre-trained models: NEP from a pre-trained NEP89 initialization, MACE from the MACE-MPA-0 medium foundation model, and SevenNet from SevenNet-Omni. NEP is a descriptor-based neural-network potential using local atomic environment descriptors, whereas MACE and SevenNet are equivariant graph-neural-network models. In addition, the pretraining datasets and model objectives differ across these models. Therefore, the benchmark compares practical target-domain adaptation workflows for BZY proton transport rather than isolating architecture as the only variable.

We have revised the manuscript to state this distinction explicitly and to avoid attributing transport differences solely to model architecture. The revised discussion now treats architecture, pretraining data, fine-tuning protocol, and MD deployment pathway as coupled components of each workflow.

To address this point in the revised manuscript and Supporting Information, we have made the following changes:

- Add a concise description of NEP89, MACE-MPA-0 medium, and SevenNet-Omni.
- State that the starting models differ in architecture, pretraining data, and intended scope.
- Clarify that the benchmark is a practical workflow comparison after target-domain fine-tuning.
- Avoid architecture-only ranking language.

\medskip

<!-- revised-text-start -->
**Revised text added or modified:**

\noindent\textcolor{red}{``These three models were selected because they represent distinct practical routes for transport simulation: NEP/GPUMD, MACE/LAMMPS, and SevenNet/LAMMPS.''} (revised manuscript, p. 2, Introduction)

<!-- revised-text-end -->



\newpage


\newpage

### Comment #5

> Please provide a more complete description of the fine tuning methodology, including loss function, number of epochs trained, learning rate, what weights were trained during fine tuning, etc. Additionally, for the multi task models - what task was used for inference and fine tuning?

### Reply
We thank the reviewer for requesting these details. We agree that the fine-tuning settings must be reported explicitly because differences in training protocol can influence the resulting transport behavior. In the revised manuscript and Supporting Information, we have added a model-specific fine-tuning table summarizing the initialization, supervision targets, loss weights, training length, learning rate, batch size, validation/checkpoint selection, and task/head choices where applicable.

Briefly, NEP was fine-tuned from a pre-trained NEP89 initialization using the GPUMD/NEP training workflow. The NEP loss included energy, force, and virial terms with weights $\lambda_E=1$, $\lambda_F=5$, and $\lambda_V=0.05$, with $\lambda_1=0.1$, population 50, and 60000 generations. The descriptor architecture was inherited from NEP89 and all trainable parameters in the NEP fine-tuning workflow were updated.

MACE was fine-tuned from the MACE-MPA-0 medium foundation model using the official MACE training interface. The MACE loss used energy and force terms with weights 1.0 and 1.0, respectively, with learning rate 0.001, batch size 64, maximum 350 epochs, EMA enabled with decay 0.99, AMSGrad, and double precision. Multi-head fine-tuning was disabled in the production workflow, so a single target-domain head was used for both fine-tuning and inference.

SevenNet was trained/fine-tuned using the SevenNet workflow with the input settings reported in the Supporting Information. The training used energy, force, and stress targets when supported by the SevenNet configuration, with force loss weight 0.1, stress loss weight $10^{-6}$, Adam optimizer, learning rate 0.005, exponential learning-rate scheduler, batch size 8, and 100 epochs. The best checkpoint was selected using the validation set. Where the SevenNet-Omni initialization was used, the same task/checkpoint was used for fine-tuning and inference.

We have also clarified that these settings are workflow-specific rather than identical across models. Therefore, the revised manuscript avoids interpreting the comparison as an architecture-only result and instead treats fine-tuning protocol as part of each practical workflow.

To address this point in the revised manuscript and Supporting Information, we have made the following changes:

- Add a short main-text statement that detailed fine-tuning settings are provided in the Supporting Information.
- Add an SI table with model-specific settings.
- Clarify whether multi-head fine-tuning was used for MACE.
- Clarify the SevenNet checkpoint/task used for fine-tuning and inference.
- State that fine-tuning protocol differences are part of the workflow comparison.

\medskip

<!-- revised-text-start -->
**Revised text added or modified:**

\noindent\textcolor{red}{``Table S5. Summary of fine-tuning settings for the three NNP workflows.''} (Supporting Information, Table S5, p. S-10)

<!-- revised-text-end -->



\newpage


\newpage

### Comment #6

> Did this optimization include the lattice parameters? Diffusion coefficients can be sensitive to the density and I would expect at least an initial NPT equilibration of the box at each temperature to account for thermal expansion.

### Reply
We thank the reviewer for raising this important point. The structural optimizations used in the DFT dataset-generation stage relaxed the atomic positions while keeping the simulation cell fixed. The AIMD sampling and the long-time NNP-MD production simulations were also performed at fixed cell volume. We have clarified this point in the revised manuscript.

The fixed-volume protocol was chosen to keep the reference DFT data, training configurations, and production NNP-MD simulations on a common structural scale and to avoid introducing model-dependent equilibrium volumes into the comparison. The production $4\times4\times4$ cell corresponds to a primitive-cell-equivalent lattice parameter of 4.192 $\text{\AA}$, or a 16.768 $\text{\AA}$ cubic production cell. This choice improves consistency across NEP, MACE, and SevenNet, but it also means that thermal expansion and density sensitivity are not explicitly sampled in the present work.

We agree with the reviewer that proton diffusion can be sensitive to volume and that NPT equilibration or temperature-dependent lattice parameters would be valuable for a more complete treatment. We have therefore added this as a limitation of the present benchmark and have softened the interpretation of quantitative agreement with experiment. The revised manuscript now states that the reported transport comparison should be interpreted under the fixed-cell protocol used here, and that future work should assess temperature-dependent cell volumes and finite-pressure equilibration.

To address this point in the revised manuscript and Supporting Information, we have made the following changes:

- State that DFT relaxation relaxed atomic positions at fixed cell volume.
- State that AIMD and NNP-MD were run at fixed volume.
- Explain that fixed volume was used to keep model comparisons consistent.
- Add thermal expansion/density sensitivity as a limitation.
- Avoid overclaiming quantitative agreement with experiment because NPT/thermal expansion was not included.

\medskip

<!-- revised-text-start -->
**Revised text added or modified:**

\noindent\textcolor{red}{``Structural relaxations, AIMD sampling, and production NNP-MD simulations were performed under a fixed-cell protocol to keep the comparison internally consistent across model workflows.''} (revised manuscript, p. 5, Methods, DFT Dataset Construction and Labeling)

<!-- revised-text-end -->



\newpage


\newpage

### Comment #7

> Similarly, what ensemble was the AIMD sampling run using?

### Reply
We thank the reviewer for noting that the AIMD ensemble was not stated explicitly. In the revised manuscript, we have clarified the AIMD sampling protocol.

The AIMD trajectories used for dataset generation were run under fixed-cell NVT conditions. The temperature was controlled with the thermostat available in VASP for molecular dynamics, using constant target temperature for each trajectory. The AIMD time step was 0.5 fs, and each AIMD task was run for 10 ps. The AIMD simulations were performed at 500--1200 K in 100 K increments using the relaxed $2\times2\times2$ BZY cells as starting structures. The cell volume was kept fixed during AIMD, consistent with the fixed-cell relaxation and production NNP-MD protocol.

To address this point in the revised manuscript and Supporting Information, we have made the following changes:

- Explicitly state that AIMD sampling used fixed-cell NVT dynamics.
- Specify the thermostat at a physics-based level.
- State that the AIMD volume/cell was fixed.
- Keep the description concise and avoid excessive VASP keyword listing.

\medskip

<!-- revised-text-start -->
**Revised text added or modified:**

\noindent\textcolor{red}{``AIMD sampling was then carried out under fixed-cell NVT conditions from these initial structures at 500--1200 K in 100 K increments using a time step of 0.5 fs, a production length of 10 ps per task, and $\Gamma$-point sampling.''} (revised manuscript, p. 5, Methods, DFT Dataset Construction and Labeling)

<!-- revised-text-end -->



\newpage


\newpage

### Comment #8

> After selecting the final dataset of 500 structures, were single point calculations run? If so, please specify the settings used. If not, please reconcile the different settings used.

### Reply
We thank the reviewer for requesting clarification. Yes, after selecting the final 500 configurations, separate DFT single-point calculations were performed to generate the final energy, force, and stress labels used for NNP fine-tuning and testing.

The selected structures were written as individual single-point tasks without further ionic motion. The labeling calculations used the same PBE exchange-correlation functional and PAW framework as the relaxation calculations. The plane-wave cutoff was 520 eV, the Brillouin-zone sampling used a $\Gamma$-centered $2\times2\times2$ k-point mesh, and the electronic convergence criterion was $10^{-6}$ eV. No ionic relaxation was performed during labeling. The element order in the PAW setup was kept consistent across all labeling tasks and downstream dataset export.

We have revised the dataset-construction section to distinguish three stages: geometry relaxation, AIMD sampling for configurational diversity, and final single-point labeling of the selected structures. This clarification ensures that the training labels are not mixed from different electronic-structure settings.

To address this point in the revised manuscript and Supporting Information, we have made the following changes:

- Explicitly state that final selected structures were re-labeled by DFT single-point calculations.
- Specify the labeling settings at a physics-based level.
- Distinguish AIMD sampling settings from final single-point labeling settings.
- State that no ionic motion/relaxation was performed during labeling.

\medskip

<!-- revised-text-start -->
**Revised text added or modified:**

\noindent\textcolor{red}{``The selected configurations were subsequently re-labeled by DFT single-point calculations without ionic motion.''} (revised manuscript, p. 5, Methods, DFT Dataset Construction and Labeling)

<!-- revised-text-end -->



\newpage



\newpage

### Comment #9

> How were the training/validation sets distributed during training?

### Reply
We thank the reviewer for requesting clarification. In the revised manuscript and Supporting Information, we have added the split counts and explained how each workflow used training, validation/checkpoint-selection, and evaluation data.

The final DFT-labeled pool contained 500 configurations. A 50-configuration held-out set was separated from the target-domain pool for static evaluation/validation, and the remaining 450 configurations were used as the main target-domain training pool. The same 50 held-out configurations were used to evaluate the static energy and force errors reported for NEP, MACE, and SevenNet.

The validation usage differed by workflow because the training packages use different native checkpoint-selection conventions. NEP fine-tuning used the 450 training configurations in the GPUMD/NEP workflow and evaluated the resulting potential on the 50 held-out structures. MACE used the 450 training configurations, with internal validation behavior handled by the MACE training interface when no explicit validation file was provided; the final model was evaluated on the same 50 held-out structures. SevenNet used the 450/50 split generated from the same labeled pool, with the 50 held-out structures supplied for validation/checkpoint selection and static evaluation. We have therefore revised the wording to describe these structures as a held-out target-domain evaluation/validation set rather than implying a package-independent blind test in all workflows.

To address this point in the revised manuscript and Supporting Information, we have made the following changes:

- Report the 450/50 split from the 500-configuration pool.
- State that the same held-out structures were used for static evaluation across models.
- Clarify workflow-specific validation behavior.
- Avoid implying identical validation mechanics across NEP, MACE, and SevenNet.

\medskip

<!-- revised-text-start -->
**Revised text added or modified:**

\noindent\textcolor{red}{``The final labeled set contains 500 configurations and was used as the common source pool for all NNP fine-tuning tasks. Held-out data were used for model selection and evaluation according to the conventions of each training workflow.''} (revised manuscript, p. 5, Methods, DFT Dataset Construction and Labeling; Supporting Information, Table S5, p. S-10)

<!-- revised-text-end -->



\newpage



\newpage

### Comment #10

> The RDFs in figures 3 and 4 seem noisy, and I wouldn't trust that RDFs from 10ps of AIMD are converged. Please comment on whether differences between models in these RDFs can be considered significant or due to noise from undersampling.

### Reply
We thank the reviewer for this comment. We agree that short AIMD trajectories do not provide fully converged RDFs and that small differences between RDF curves should not be interpreted as statistically significant without additional convergence analysis.

In the revised manuscript, we have softened the interpretation of the O--H and Y--H RDFs. The RDFs are now described as qualitative local-structure diagnostics used to check whether the main proton-associated coordination motifs are retained by the NNP trajectories. We no longer use small peak-height or weak shoulder differences to support model ranking. Instead, the discussion focuses only on robust qualitative features, such as the presence and approximate location of the O--H bonded peak and the Y--H association region.

We have also added a statement in the revised manuscript noting that RDF differences in weakly sampled regions may reflect finite-trajectory noise. Where appropriate, the RDFs are treated as an intermediate AIMD-level check rather than a quantitative proof of local kinetic equivalence.

To address this point in the revised manuscript and Supporting Information, we have made the following changes:

- State that AIMD RDFs from 10 ps trajectories are qualitative local-structure references.
- Avoid claiming statistical significance for small RDF differences.
- Interpret RDFs as checks of major local proton motifs, not as precise model-ranking metrics.
- Treat detailed RDF/noise discussion as part of the Supporting Information and use the main text only for robust qualitative structural features.


\medskip

<!-- revised-text-start -->
**Revised text added or modified:**


\noindent\textcolor{red}{``The O--H and Y--H RDFs are treated as qualitative local-structure diagnostics; small differences in weak secondary-shell features are not used for model ranking because the AIMD references are short and remain subject to finite-trajectory noise.''} (revised manuscript, p. 10, Results and Discussion, Structural Analysis)

<!-- revised-text-end -->

\newpage



\newpage

### Comment #11

> Please provide more context on how the four initial Y/H configurations were chosen, and whether they can be expected to provide a representative sampling of the experimental doped system.

### Reply
We thank the reviewer for this comment. In the revised manuscript, we have added more context on how the initial Y/H configurations were generated and have clarified the intended scope of these structures.

The four AIMD starting structures were generated from the cubic BaZrO$_3$ parent cell by replacing one Zr atom with Y in a $2\times2\times2$ supercell and adding one protonic defect, corresponding to Ba$_8$Zr$_7$YO$_{24}$H and 12.5% Y concentration on the B sub-lattice. Multiple candidate structures were generated with different random seeds and geometric constraints to avoid unphysical initial contacts. The constraints included an initial O--H distance of approximately 0.98 $\text{\AA}$ and minimum H--cation distances to avoid severe overlap. These configurations were then relaxed before AIMD sampling.

We have clarified that the four initial configurations are not intended to represent an exhaustive sampling of the experimentally disordered dopant/proton configurational ensemble. Rather, they provide several distinct local Y/H arrangements for generating a diverse AIMD-derived configuration pool. The subsequent AIMD sampling over multiple temperatures and SOAP/FPS selection were used to broaden the sampled local environments before final DFT single-point labeling.

We have also added a small Supporting Information table summarizing nearest-neighbor distances in the four starting configurations. The initial Y--H distances span 1.39--2.82 Å, while the initial O--H distances are fixed near 0.98 Å by construction. This table documents that the four starting structures sample different local Y/H arrangements before relaxation and AIMD sampling. References to prior studies on proton association and dopant-dependent local environments in BZY have also been added to place the selected configurations in context. The revised manuscript avoids claiming that the four starting structures fully represent experimental disorder.


**Initial Y/H configuration summary:**

| Structure | min Y--H | min O--H | min Zr--H | min Ba--H |
| --- | ---: | ---: | ---: | ---: |
| POSCAR_001 | 2.16 $\text{\AA}$ | 0.98 $\text{\AA}$ | 2.46 $\text{\AA}$ | 2.02 $\text{\AA}$ |
| POSCAR_002 | 1.96 $\text{\AA}$ | 0.98 $\text{\AA}$ | 2.62 $\text{\AA}$ | 2.24 $\text{\AA}$ |
| POSCAR_003 | 2.82 $\text{\AA}$ | 0.98 $\text{\AA}$ | 1.66 $\text{\AA}$ | 2.33 $\text{\AA}$ |
| POSCAR_004 | 1.39 $\text{\AA}$ | 0.98 $\text{\AA}$ | 2.96 $\text{\AA}$ | 2.69 $\text{\AA}$ |

To address this point in the revised manuscript and Supporting Information, we have made the following changes:

- Explain that four Y/H starting configurations were generated by random-seed variation with geometric constraints.
- State composition and 12.5% B-site Y concentration.
- Clarify that these are not exhaustive experimental dopant-disorder samples.
- Explain that AIMD over multiple temperatures plus SOAP/FPS selection expands local-environment coverage.
- Add relevant BZY defect-configuration references.
- Add a small SI table listing nearest Y--H, O--H, Zr--H, and Ba--H distances for the four starting structures.

\medskip

<!-- revised-text-start -->
**Revised text added or modified:**

\noindent\textcolor{red}{``These configurations were generated by varying local Y/H placements with simple geometric constraints to avoid unphysical initial contacts; they are used to seed AIMD sampling rather than to exhaustively represent experimental dopant disorder.''} (revised manuscript, p. 4, Methods, Computational Model of BZY)

<!-- revised-text-end -->



\newpage



\newpage

### Comment #12

> In 2.3 it's noted that fine tuning occurs "with stress included when supported and remaining numerically stable". Please elaborate what this means. Which models included stress in the loss function? What sort of numerical instability is present when training to stress?

### Reply
We thank the reviewer for pointing out that this wording was ambiguous. We have removed the vague phrase "when supported and remaining numerically stable" and replaced it with model-specific information.

In the workflows used in this study, NEP included a virial term in the loss function with $\lambda_V=0.05$. MACE was fine-tuned using energy and force terms only in the production workflow, with energy and force weights both set to 1.0. SevenNet included energy, force, and stress terms, with force loss weight 0.1 and stress loss weight $10^{-6}$. We have added these details to the Supporting Information fine-tuning table.

Because stress was not the primary target property for the transport analysis, the revised manuscript avoids implying that stress handling was optimized or directly compared across the three workflows. The comparison is instead framed around energy/force consistency, local proton structure, and transport behavior. We also avoid attributing differences in transport to stress-loss choices alone.


**Stress/virial usage summary:**

| Model | Stress/virial use |
| --- | --- |
| NEP | Virial term included with lambda_V = 0.05 |
| MACE | Energy and force terms used; stress not included in production fine-tuning loss |
| SevenNet | Stress term included with weight $10^{-6}$ |

To address this point in the revised manuscript and Supporting Information, we have made the following changes:

- Remove the phrase "with stress included when supported and remaining numerically stable" from the main text.
- Replace it with model-specific stress/virial usage.
- Add the details to the SI fine-tuning settings table.
- Avoid discussing unspecified numerical instability unless a specific documented issue is available.

\medskip

<!-- revised-text-start -->
**Revised text added or modified:**

\noindent\textcolor{red}{``NEP included a virial term, MACE used energy and force terms in the production fine-tuning workflow, and SevenNet included an additional stress term with a small weight; detailed settings are summarized in the Supporting Information.''} (revised manuscript, p. 6, Methods, Fine-Tuning Procedure; Supporting Information, Table S5, p. S-10)

<!-- revised-text-end -->



\newpage



\newpage

### Comment #13

> 3.2 typo RDSs -> RDFs

### Reply
We thank the reviewer for catching this typographical error. We have corrected "RDSs" to "RDFs" in the Structural Analysis section.

To address this point in the revised manuscript and Supporting Information, we have made the following changes:

- Replace "RDSs" with "RDFs".

\medskip

<!-- revised-text-start -->
**Revised text added or modified:**

\noindent\textcolor{red}{``RDFs''} (revised manuscript, p. 10, Results and Discussion, Structural Analysis)

<!-- revised-text-end -->



\newpage



\newpage

### Comment #14

> Please elaborate what is meant by distinct workflow-level routes for transport simulation, and what a "deployed equivariant workflow" refers to.

### Reply
We thank the reviewer for pointing out that these phrases were unclear. In the revised manuscript, we have removed vague terminology such as "workflow-level routes" and "deployed equivariant workflow" and replaced it with explicit descriptions of the simulation pathways used in this study.

Specifically, NEP was propagated using the GPUMD implementation, whereas MACE and SevenNet were propagated using their LAMMPS deployment interfaces. These choices reflect practical production workflows for each potential rather than a controlled architecture-only comparison. We have clarified that MD engine, deployment interface, fine-tuning protocol, and numerical settings can all contribute to the observed transport behavior.

The revised manuscript therefore describes the benchmark as a comparison of practical end-to-end fine-tuning and MD workflows for BZY proton transport. We avoid language suggesting that differences can be attributed solely to the underlying neural-network architecture.

To address this point in the revised manuscript and Supporting Information, we have made the following changes:

- Remove vague phrases such as "workflow-level routes" and "deployed equivariant workflow".
- Replace them with explicit labels: NEP/GPUMD, MACE/LAMMPS, and SevenNet/LAMMPS.
- Clarify that deployment pathway and MD engine are possible confounders.
- Use this terminology consistently with the workflow-level benchmark framing in R1-7 and R2-4.

\medskip

<!-- revised-text-start -->
**Revised text added or modified:**

\noindent\textcolor{red}{``NEP/GPUMD, MACE/LAMMPS, and SevenNet/LAMMPS''} (revised manuscript, p. 2, Introduction)

<!-- revised-text-end -->





\newpage
