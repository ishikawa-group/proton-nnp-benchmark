## ✦ Notes from May 28, 2025 – Zemi Discussion

## 1. Benchmark Task: Why Is the NNP Model Currently the Best?

- **Context**: This is a benchmark task, so it is important to explain why the neural network potential (NNP) currently outperforms other models such as M3GNet, SevenNet, or classical force fields.
- **Proposed Strategy**:

  - Wait for longer NNP-MD trajectories to be completed to allow meaningful comparisons.
  - Frame the discussion from three main perspectives:**Accuracy**,**Transferability**,**Computational Efficiency**,**architecture**,**benchmark list**.

## 2. Temperature Difference Between AIMD and NNP-MD

- **Confirmed**: AIMD simulations are run at slightly higher temperatures, which results in a broader sampling of material configurations. This behavior has been observed and verified.

## 3. Trajectory Comparison Between AIMD and NNP-MD

- **Plan**:

  - First complete and refine the current NNP-MD simulations.
  - Then select the best-performing NNP trajectory and compare it with AIMD trajectories.
  - AIMD trajectories are planned with different time lengths: 10 ps, 20 ps, and 30 ps.

- **Comparison Metrics**:

  - Structural evolution over time
  - Proton migration paths
  - Mean square displacement (MSD) and diffusion coefficients

- **Additional Consideration**:

  - Even with identical simulation lengths, the **diffusion coefficient (D)** can fluctuate due to stochastic nature of molecular dynamics.
  - Consequently, the **activation energy (Ea)** extracted from Arrhenius plots may also vary slightly across independent runs.
  - **Solution**: Perform **multiple independent simulations** to obtain statistically reliable averages and estimate confidence intervals. A certain range of fluctuation in Ea is acceptable and expected.

## 4. Proton Diffusion Analysis Code Refinement

- Ongoing improvements to the codebase for analyzing proton diffusion.

## 5. M3GNet and SevenNet Model Handling

- **Current Status**: After adding M3Gnet, the count of model is already sufficient for the paper.
- **Follow-Up**: SevenNet will be used as an additional comparison during the paper revision phase to strengthen conclusions.

## ✦ Notes from May 15, 2025, Zemi Discussion

### Y-Doping Strategy for BaZrO₃: Experimental Insight and Literature Survey Plan

#### According to sensei's Comments:

- BaZrO₃ without Y-doping is essentially meaningless (no proton diffusion).
- Experimental data for undoped systems is also very limited.
- Therefore, it is recommended to **always include Y-doping** in the simulations.
- A typical practice in experiments is **10% doping**, which means replacing one or two Zr atoms with Y in the model.
- However, to ensure scientific rigor, it's better to check the literature and understand how previous studies have implemented Y-doping.

#### Literature Survey Task

- Look for studies related to “how to implement Y-doping in BaZrO₃”

---
