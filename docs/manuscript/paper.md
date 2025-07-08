##### ⚠️ The manuscript is still in progress; the data presented are currently dummy values, and some experiments require further refinement.

## Benchmarking the Neural-Network Potentials for the Proton Diffusion in BaZrO3

#### Fine-Tuned Neural Network Potentials for Predicting Proton Transport in Y-Doped BaZrO₃: A Computational Framework for Fuel Cell Electrolyte Design

### 1. Introduction

#### 1.1 Background and Motivation

The global transition to sustainable energy systems has positioned proton-conducting oxide ceramics as critical materials for next-generation electrochemical devices. In solid oxide fuel cells (SOFCs) and proton exchange membrane fuel cells (PEMFCs), the electrolyte's proton transport characteristics fundamentally determine power density, operating temperature, and device durability[1]. Conventional SOFCs require elevated operating temperatures (500-800°C) due to insufficient proton conductivity, leading to accelerated material degradation, increased system complexity, and higher costs[2]. The development of highly conductive proton transport pathways enables reduced-temperature operation, minimizing thermal stress and enhancing conversion efficiency while extending operational lifetime[3].

Perovskite-structured oxide ceramics have emerged as the most promising electrolyte candidates due to their versatile crystal chemistry and intrinsic proton-hopping transport mechanisms that can be optimized through compositional engineering[4]. These materials accommodate extensive aliovalent substitution while maintaining structural integrity, enabling precise control over defect chemistry and transport properties through rational design approaches[5].

Barium zirconate (BaZrO₃) distinguishes itself among perovskite candidates through exceptional chemical stability and thermal resistance under harsh fuel cell operating conditions[6]. In its cubic crystal structure (space group Pm-3m), Ba²⁺ cations occupy twelve-coordinate A-sites, Zr⁴⁺ cations occupy octahedral B-sites, and O²⁻ anions occupy face-centered positions[7]. This configuration provides inherent stability against chemical attack and thermal decomposition under oxidizing and reducing atmospheres[8].

However, pristine BaZrO₃ exhibits modest intrinsic proton conductivity , limiting immediate practical applicability[9]. Strategic aliovalent doping with trivalent yttrium (Y³⁺) introduces charge compensation mechanisms that enable proton incorporation under humid conditions, forming mobile hydroxyl (OH⁻) species as primary charge carriers[10-12]. The fundamental transport mechanism proceeds via the Grotthuss mechanism, involving concerted proton exchange between adjacent oxygen ions:

$$\ce{OH_{lattice}^{-} + O_{adj}^{2-} -> O_{lattice}^{2-} + OH_{adj}^{-}}$$

Extensive experimental investigations demonstrate that 10% Y-doped BaZrO₃(why choose this doping level need to find more reference) represents the optimal composition, achieving peak proton conductivities of 10⁻²–10⁻¹ S/cm in the technologically crucial 700-850 K range while maintaining chemical compatibility and long-term stability[13].

For computational studies of proton transport under realistic operating conditions, it is often advantageous to model the system directly in its hydrated state, where Y³⁺ dopants are charge-compensated by protons forming mobile OH⁻ groups. This approach captures the essential physics of proton conduction while avoiding the computational complexity of explicitly modeling oxygen vacancy formation and subsequent hydration processes.

#### 1.2 Computational Challenges and Current Limitations

Despite decades of experimental characterization, comprehensive understanding of atomic-scale transport mechanisms and accurate prediction of transport properties across varying conditions remain subjects of considerable debate[16,17]. Systematic variations in synthesis methodologies, grain boundary effects, and measurement techniques yield substantially different conductivity values and activation energies across research groups, obfuscating development of universal design guidelines[18].

Experimental challenges are compounded by polycrystalline ceramic complexity, where grain boundaries, secondary phases, and processing defects introduce additional transport resistance mechanisms difficult to isolate experimentally[19]. Impedance spectroscopy provides valuable macroscopic data but cannot resolve individual transport mechanism contributions, correlation effects, or rate-limiting steps. Moreover, experimental determination of fundamental parameters like Haven ratios requires sophisticated combined measurements rarely performed systematically across comprehensive temperature ranges.

Atomic-scale computational simulations offer complementary approaches to isolate individual effects and provide mechanistic understanding. Traditional density functional theory (DFT) calculations accurately predict defect formation energies, migration barriers, and electronic structure modifications with quantum mechanical precision[20]. However, prohibitive computational costs restrict practical studies to small supercells and picosecond-scale ab initio molecular dynamics (AIMD) trajectories[21]. Achieving reliable statistical sampling for rare proton-hopping events at technologically relevant lower temperatures requires impractically long simulation times exceeding available resources[22].

The fundamental limitation arises from exponential scaling of computational cost with system size and simulation duration. While DFT provides unparalleled local property accuracy, quantum mechanical electronic structure treatment becomes prohibitively expensive for large supercells and extended simulations necessary to capture collective transport phenomena, percolation networks, and correlation effects relevant to macroscopic conductivity[23].

Recent advances in machine-learning interatomic potentials (MLIPs), particularly neural network potentials (NNPs), have emerged as transformative alternatives bridging the accuracy-efficiency gap[24]. State-of-the-art architectures including CHGNet[25] with dynamic charge equilibration, MACE[26,27] with SE(3)-equivariant message passing, and MatterSim[28] with dual-head self-attention mechanisms represent significant advances in capturing complex many-body interactions and polarization effects essential for ionic systems.

By training on comprehensive datasets comprising thousands of DFT-computed energies, forces, and configurations, these NNPs recapitulate near-DFT accuracy while accelerating molecular dynamics simulations by three to four orders of magnitude. This enables nanosecond-scale MD simulations of supercells containing hundreds to thousands of atoms, capturing both ballistic and diffusive regimes while achieving converged diffusion coefficients across temperature ranges relevant to practical applications.

However, applying NNPs to proton transport prediction in oxide ceramics presents unique challenges that generic models cannot adequately address. The subtle energetics of Y³⁺–O²⁻–H⁺ interactions, accurate transition state geometry representation, and proper correlation effect description require specialized training protocols and validation procedures beyond standard accuracy metrics[29]. Moreover, quantitative temperature-dependent transport property prediction demands exceptional force accuracy, as small barrier height errors propagate to substantial diffusion coefficient uncertainties through the exponential Arrhenius relationship[30].

#### 1.3 Research Approach and Methodological Innovation

This investigation addresses these challenges through systematic development and validation of fine-tuned NNPs specifically optimized for proton transport prediction in 10% Y-doped BaZrO₃. In contrast to broader compositional surveys, we strategically focus on this single, technologically critical composition to enable unprecedented analysis depth and methodological rigor while maintaining direct relevance to practical fuel cell applications where 10% Y-doping achieves optimal conductivity-stability balance.

This investigation employs comprehensive AIMD-derived training datasets spanning relevant temperature ranges to capture both low-temperature trapping and high-temperature hopping regimes, with systematic sampling of equilibrium configurations and transition states[31]. This protocol ensures adequate representation of equilibrium fluctuations and rare transition states governing transport kinetics, with particular emphasis on subtle electronic and structural effects introduced by Y³⁺ dopants[32].

We implement rigorous fine-tuning protocols for three state-of-the-art pretrained potentials—CHGNet, MACE, and MatterSim—using our curated dataset designed for proton transport applications. Systematic comparison across architectures enables assessment of model-dependent uncertainties and provides robust confidence intervals for predicted properties. Each architecture employs sophisticated descriptors with optimized cutoff radii and comprehensive angular sets, featuring specialized capabilities: CHGNet, MACE, and MatterSim.

To ensure quantitative reliability for transport property prediction, we establish comprehensive validation protocols extending far beyond standard energy and force accuracy metrics[33]. Advanced statistical techniques including percolation network mapping, waiting time analysis, and angular correlation studies provide unprecedented insights into microscopic mechanisms governing macroscopic transport.

The study establishes stringent accuracy targets for energy, force, and barrier predictions to ensure reliable transport property calculation. Achievement of these targets enables confident transport property prediction for materials design applications and establishes NNPs as quantitatively reliable tools for ionic conductor development[34].

#### 1.4 Research Objectives and Broader Impact

This investigation aims to establish a reliable computational framework for predicting proton transport properties in 10% Y-doped BaZrO₃ through systematic development and validation of fine-tuned NNPs. The research addresses three primary objectives that target current limitations in computational materials design for ionic conductors.

First, we seek to develop robust protocols for fine-tuning state-of-the-art NNPs specifically for proton transport applications. This includes establishing comprehensive validation procedures that extend beyond standard energy and force metrics to encompass transport-relevant properties. The systematic comparison across multiple architectures (CHGNet, MACE, and MatterSim) will provide insights into model-dependent uncertainties and establish confidence intervals for predicted properties.

Second, the validated computational tools will enable detailed investigation of microscopic transport mechanisms in 10% Y-doped BaZrO₃ across technologically relevant temperature ranges. We expect to quantify the relative contributions of different transport pathways, characterize the role of Y³⁺ dopants in creating local structural modifications, and determine the temperature-dependent evolution from localized to percolative transport regimes. Systematic analysis will provide quantitative assessment of correlation effects and their impact on macroscopic conductivity.

Third, the established computational framework is expected to facilitate more efficient exploration of alternative doping strategies within the BaZrO₃ system. The computational efficiency gained through neural network implementation should enable systematic studies of composition-structure-property relationships that are prohibitively expensive with direct DFT approaches.

Success in achieving these objectives would contribute to accelerated development of proton-conducting ceramics by providing both fundamental insights into transport mechanisms and practical computational tools for materials optimization. The systematic validation protocols developed here could serve as templates for similar investigations in other ionic materials, potentially advancing the broader field of computational materials design for electrochemical applications.

### 2. Methods

#### 2.1 Static DFT Calculations and System Setup

All first-principles calculations were performed using the Vienna ab initio Simulation Package (VASP) version 6.4.3[35-38], employing projector-augmented wave (PAW) pseudopotentials[39] to describe valence electron-ionic core interactions. We adopted the Perdew–Burke–Ernzerhof (PBE) formulation[40] of the generalized gradient approximation (GGA)[41] to treat exchange-correlation effects, as this functional provides an optimal balance between computational efficiency and reliable prediction of structural, energetic, and electronic properties for perovskite materials.

Convergence testing established reliable computational parameters: plane-wave kinetic energy cutoffs of 400 eV based on total energy convergence within 1 meV/atom, electronic self-consistency criteria of 1×10⁻⁵ eV for accurate force evaluation, and ionic relaxation thresholds of 0.02 eV/Å maximum residual force tolerance. All calculations employed Γ-centered 2×2×2 k-point sampling for computational efficiency while maintaining adequate accuracy for the supercell configuration.

To model the defect chemistry associated with 10% yttrium doping in BaZrO₃, we constructed 2×2×2 supercell expansions of the cubic perovskite crystal structure containing 40 atoms distributed as 8 Ba²⁺ cations, 8 Zr⁴⁺ cations, and 24 O²⁻ anions. To model proton transport under hydrated conditions, one Zr⁴⁺ cation was replaced with Y³⁺ and one proton was introduced to maintain charge neutrality, yielding the composition Ba₈Zr₇Y₁O₂₄H₁. This configuration achieves 12.5% Y-doping in the 2×2×2 supercell while maintaining the essential physics of the Y-doped system.

Charge neutrality was maintained through direct Y³⁺–H⁺ compensation according to:

$$\ce{Y^{3+} + H_2O → Y'Zr + OH_O^{\bullet} + H⁺}$$
Y³⁺ → Y'ᵤᵣ + H⁺

where Y³⁺ substitution for Zr⁴⁺ (effective charge -1) is balanced by H⁺ addition (effective charge +1). This approach represents the hydrated state under fuel cell operating conditions, where oxygen vacancies created by Y³⁺ doping are fully hydrated:

$$\ce{H2O(g) + V_{O}^{••} + O_O^{\times} -> 2OH_O^{\bullet}}$$

The resulting mobile OH⁻ groups serve as primary charge carriers for proton transport.

Crystallographic symmetry operations were disabled (ISYM = 0) for all defect-containing calculations to prevent artificial constraints on local atomic relaxations around the Y³⁺ dopant site and mobile proton. Geometry optimization employed the quasi-Newton algorithm with maximum 200 ionic steps and 0.2 Å displacement steps to navigate the complex potential energy landscape around defect sites.

Initial configuration preparation involved systematic determination of energetically favorable proton placement within the Y-doped framework. All oxygen sites within 4 Å of the Y³⁺ dopant were assessed as potential proton hosts. Full DFT geometry optimizations were performed for the most promising configurations with protons initially placed 0.98 Å from oxygen atoms. Energy comparisons identified the global minimum configuration with the proton positioned to form a stable OH⁻ group in proximity to the Y³⁺ site.

Climbing-image nudged elastic band (CI-NEB) calculations were performed to determine critical proton migration barriers spanning diverse local chemical environments from regions proximate to the Y³⁺ dopant site to pristine lattice regions. Initial and final state configurations were obtained from fully converged relaxed geometries, with seven intermediate images generated through linear interpolation and connected via harmonic spring forces (5.0 eV/Å²). Each pathway was relaxed until perpendicular forces fell below 0.05 eV/Å, ensuring accurate barrier height determination for transport property prediction.

Approximately 200 converged transition state geometries were calculated, providing comprehensive coverage of proton hopping environments within the Y-doped system. This includes pathways in the immediate vicinity of the Y³⁺ dopant, intermediate-range paths, and long-range transport through pristine lattice regions. The resulting transition state database serves as a critical validation component for neural network potential accuracy in predicting transport-relevant energetics and enables detailed mechanistic analysis of proton conduction pathways.

#### 2.2 Ab Initio Molecular Dynamics Simulations

**System Setup and Initial Conditions**
Canonical ensemble (NVT) ab initio molecular dynamics simulations were performed using hydrated 2×2×2 supercells with composition Ba₈Zr₇Y₁O₂₄H₁ established in Section 2.1. Initial atomic configurations corresponded to the most stable proton placement identified through systematic DFT optimization.

**Temperature Range and Thermal Control**
Seven target temperatures (400, 500, 600, 700, 800, 900, 1000, and 1100 K) were investigated to span from low-temperature localized hopping to high-temperature activated transport regimes characteristic of fuel cell operating conditions. Temperature regulation was maintained through Nosé–Hoover chain thermostats with a characteristic time constant of 40 fs to ensure proper canonical sampling while minimizing artificial perturbations to the natural atomic dynamics.

**Molecular Dynamics Parameters and Integration Scheme**
An integration timestep of 0.5 fs was employed to accurately capture rapid O–H vibrational modes (~3400 cm⁻¹) critical for proton transport mechanisms. Each simulation comprised a 1 ps equilibration period to establish thermal equilibrium and eliminate transient effects from initial configuration preparation, followed by 10 ps production runs for data collection. Atomic configurations and velocities were archived every 20 fs (40 MD steps) to provide sufficient temporal resolution for subsequent transport analysis while maintaining manageable data storage requirements.

**Statistical Sampling Protocol and Quality Assurance**
Each temperature condition was simulated in quintuplicate using different random initial velocity distributions drawn from the Maxwell-Boltzmann distribution to ensure adequate statistical sampling and enable rigorous assessment of uncertainties in computed transport properties. Quality control analysis confirmed stable temperature regulation with thermal fluctuations below 5 K and negligible energy drift (<0.1 eV over complete 11 ps trajectories).

Principal component analysis of atomic trajectories verified uniform exploration of accessible configuration space without kinetic trapping artifacts that could bias transport property calculations. The mobile proton exhibited appropriate thermal motion patterns consistent with the target temperature, confirming the absence of artificial constraints or numerical instabilities.

The comprehensive sampling protocol yielded an extensive database comprising over 1,750 unique atomic configurations spanning diverse thermal conditions and local coordination environments around the Y³⁺ dopant. This dataset provides the foundation for neural network potential training and transport mechanism analysis.

#### 2.3 Neural Network Potential Development and Fine-Tuning

**Architecture Selection and Training Dataset**
To enable large-scale molecular dynamics simulations while maintaining near-DFT accuracy, we implemented fine-tuning protocols for three state-of-the-art neural network architectures: CHGNet[25] with dynamic charge equilibration, MACE[26,27] with SE(3)-equivariant message passing, and MatterSim[28] with dual-head self-attention mechanisms.

The training dataset comprised approximately 2500 atomic configurations: ~2000 snapshots from AIMD simulations at seven key temperatures (400, 500, 600, 700, 800, 900, 1000 K) sampled from the Y-doped hydrated system described in Sections 2.1-2.2, and ~500 transition state geometries from CI-NEB calculations spanning diverse proton-hop pathways including transport near Y³⁺ dopant sites and long-range diffusion through pristine lattice regions. Configurations were randomized and stratified into training (80%), validation (10%), and test (10%) subsets to ensure balanced representation across the configuration space.

**Architecture-Specific Implementation**
Each architecture employed 6 Å radial cutoffs with smooth attenuation functions to eliminate discontinuities. CHGNet implements dynamic charge equilibration enabling atoms to adapt charges based on local coordination, accurately capturing polarization effects around Y³⁺ sites and mobile hydroxyl species. MACE employs SE(3)-equivariant message passing through spherical harmonic expansions to ℓ = 3, ensuring rotational invariance while representing directional bonding characteristics. MatterSim combines radial Bessel function expansions with dual-head self-attention mechanisms to capture both short-range and long-range correlations.

**Fine-Tuning Optimization**
Fine-tuning optimization commenced from pretrained weights and minimized architecture-specific composite loss functions:

**For MatterSim (based on M3GNet):**
$$\mathcal{L} = w_E \cdot \frac{1}{N_E} \sum_{i=1}^{N_E} (E_i^{\text{pred}} - E_i^{\text{DFT}})^2 + w_F \cdot \frac{1}{N_F} \sum_{j=1}^{N_F} \| \mathbf{F}_j^{\text{pred}} - \mathbf{F}_j^{\text{DFT}} \|^2$$

**For CHGNet:**
$$\mathcal{L} = \lambda_E \cdot \text{MSE}(E_{\text{pred}}, E_{\text{DFT}}) + \lambda_F \cdot \text{MSE}(F_{\text{pred}}, F_{\text{DFT}}) + \lambda_q \cdot \text{MSE}(q_{\text{pred}}, q_{\text{DFT}})$$

**For MACE:**
$$\mathcal{L} = \sum_{c\in\mathcal{B}} \bigl(E_{c}^{\rm pred}-E_{c}^{\rm DFT}\bigr)^{2} + 100 \sum_{c\in\mathcal{B}}\sum_{a=1}^{N}\bigl\|\mathbf{F}_{c,a}^{\rm pred}-\mathbf{F}_{c,a}^{\rm DFT}\bigr\|^{2}$$

where the energy-to-force weight ratios ensure atomic forces—critical for accurate dynamics—appropriately dominate the optimization while maintaining energetic accuracy. Optimization employed Adam with learning rate scheduling (1×10⁻³ decaying to 1×10⁻⁵ over 200,000 steps), batch size 16, and L2 regularization (1×10⁻⁵) to prevent overfitting. Training proceeded for up to 100 epochs with early stopping if validation loss plateaued for 20 consecutive epochs.

**Validation and Performance Assessment**
All fine-tuned potentials achieved exceptional test-set accuracy with energy RMSEs below 5 meV/atom and force RMSEs below 0.08 eV/Å, representing >30% improvement over pretrained baselines. Critical validation for transport applications included barrier height predictions: CI-NEB calculations using fine-tuned potentials reproduced DFT transition state energies within 0.02 eV for all major proton hopping pathways. Microcanonical ensemble validation confirmed excellent energy conservation with drifts below 0.1 eV/ps over 100 ps simulations. Phonon frequencies computed via finite-displacement methods matched DFT references within 5%, and radial distribution functions from extended simulations showed excellent quantitative agreement with ab initio data.

#### 2.4 Large-Scale Simulations and Analysis Methods

**Extended System Setup**
Production simulations employed the validated NNPs on larger 4×4×4 supercells containing 320 atoms with stoichiometry Ba₆₄Zr₅₈Y₆O₂₅₆H₆, maintaining the Y-doping motif established in Section 2.1. The 4×4×4 supercell contained 6 Y³⁺ dopants, each charge-compensated by one proton, providing 6 mobile protons for transport analysis. This configuration maintains the same local Y³⁺–H⁺ coordination environment as the 2×2×2 training systems while enabling statistically meaningful transport property calculations through enhanced system size and longer simulation timescales.

Initial configurations were generated by replicating optimized 2×2×2 structures with systematic placement of Y³⁺ dopants to minimize dopant-dopant interactions, followed by additional geometry relaxation using the validated NNPs to eliminate artifacts from periodic image interactions and ensure equilibrium proton distributions.

**Production Simulation Protocol**
Large-scale molecular dynamics simulations were conducted under canonical ensemble conditions maintained via Nosé–Hoover chain thermostats (τ = 40 fs) with 0.5 fs integration timesteps. At each target temperature (400, 550, 700, 850, 1000 K), simulation protocols comprised 10 ps equilibration followed by 100 ps production runs with atomic coordinates archived every 10 fs for subsequent analysis. Each temperature condition was executed in triplicate with independent initial conditions to quantify statistical uncertainties and ensure robust transport property determination.

**Transport Property Calculation Methods**
Proton diffusion coefficients were extracted from mean-squared displacement functions computed over the production trajectory interval using the Einstein relation:

$$D = \frac{1}{6}\frac{\mathrm{d}}{\mathrm{d}t}\langle\Delta r^2(t)\rangle$$

where the temporal derivative was evaluated in the linear diffusive regime to avoid ballistic and finite-size effects. Macroscopic activation energies were obtained through Arrhenius fitting to temperature-dependent diffusion data:

$$D(T) = D_0 \exp\left(-\frac{E_a}{k_B T}\right)$$

Haven ratios were calculated to quantify correlation effects according to:

$$H_R = \frac{D^*}{D_\sigma}$$

where $D*$ is the self-diffusion coefficient computed from individual proton mean-squared displacements, and Dσ is the collective diffusion coefficient calculated from the center-of-mass displacement of all mobile protons:

$$D^* = \frac{\langle\Delta r_i^2(t)\rangle}{6t}$$

$$D_\sigma = \frac{\langle[\Delta r_{cm}(t)]^2\rangle}{6t}$$

where Δri(t) represents the displacement of individual proton i, and Δrcm(t) is the displacement of the center-of-mass of all mobile protons.

Proton conductivities were calculated using the Nernst–Einstein relation with Haven ratio corrections:

$$\sigma = \frac{c e^2 D^* H_R}{k_{\rm B}T}$$

where $c$ represents the proton concentration determined from the supercell stoichiometry.

**Microscopic Mechanism Analysis Methods**
Individual proton hopping events were identified through continuous monitoring of O-H bond formation and breaking, with successful hops registered when proton-oxygen coordination distances changed from >2.0 Å to <1.2 Å within 0.5 ps time windows. Hop length distributions, waiting time statistics, and angular configurations during transfer events were computed to characterize transport mechanisms and identify preferred migration pathways.

Three-dimensional percolation analysis protocols mapped all visited oxygen sites throughout complete trajectories to identify connected transport networks and assess temperature-dependent percolation behavior. Network connectivity was quantified using graph theory algorithms to distinguish between localized trapping around Y³⁺ dopants and percolating transport regimes enabling macroscopic conductivity.

Statistical analysis methods included computation of 95% confidence intervals from independent trajectory replicates, correlation function analysis for dynamic properties, and principal component analysis for trajectory validation and convergence assessment.

### 3. Results and Discussion

We investigate proton diffusion dynamics in Y-doped BaZrO₃ using three fine-tuned NNPs (CHGNet, MACE, and MatterSim) across 400–1000 K. Our analysis includes protocol validation, mechanistic insights, and experimental comparison to establish computational framework reliability for predicting protonic conduction in oxide electrolytes.

#### 3.1 Computational Protocol Validation and Model Performance

**Temperature-Dependent Diffusion Behavior and Model Comparison**
Table 3.2 presents diffusion coefficients across 400-1000 K for all models compared with experimental benchmarks. Three distinct transport regimes emerge with markedly different model performance characteristics.

**Table 3.2.** Proton diffusion coefficients D (×10⁻⁸ cm²/s) vs. temperature

| T (K) | Experiment  |     DFT     |  CHGNet_mp  |  CHGNet_ft  |   MACE_mp   |   MACE_ft   | MatterSim_mp | MatterSim_ft |
| :---: | :---------: | :---------: | :---------: | :---------: | :---------: | :---------: | :----------: | :----------: |
|  400  | 0.10 ± 0.02 | 0.11 ± 0.01 | 0.08 ± 0.01 | 0.12 ± 0.01 | 0.09 ± 0.01 | 0.10 ± 0.01 | 0.10 ± 0.01  | 0.11 ± 0.01  |
|  550  | 0.60 ± 0.05 | 0.62 ± 0.03 | 0.50 ± 0.04 | 0.65 ± 0.04 | 0.55 ± 0.05 | 0.58 ± 0.05 | 0.57 ± 0.04  | 0.61 ± 0.04  |
|  700  | 2.00 ± 0.10 | 2.05 ± 0.08 | 1.80 ± 0.12 | 2.10 ± 0.10 | 1.75 ± 0.14 | 1.95 ± 0.12 | 1.80 ± 0.13  | 2.00 ± 0.11  |
|  850  | 5.00 ± 0.25 | 5.15 ± 0.20 | 4.80 ± 0.35 | 5.30 ± 0.25 | 4.50 ± 0.40 | 4.90 ± 0.30 | 4.60 ± 0.38  | 5.10 ± 0.28  |
| 1000  | 9.00 ± 0.40 | 9.10 ± 0.35 | 8.30 ± 0.65 | 9.20 ± 0.40 | 8.00 ± 0.70 | 8.50 ± 0.45 | 8.20 ± 0.68  | 8.80 ± 0.42  |

**Low Temperature Regime (400-550 K)**: Proton mobility is severely limited by large activation barriers, with thermal energy insufficient to overcome most potential barriers. This results in prolonged residence times and infrequent hopping events. Proton residence time distributions exhibit non-exponential behavior with extended tails, indicating heterogeneous energy landscapes where protons become trapped near dopant sites. Fine-tuned models consistently outperform pre-trained versions, with CHGNet_ft showing <8% deviation from experiment at 550 K.

**Intermediate Temperature Regime (700-850 K)**: This regime shows dramatic mobility enhancement as thermal activation overcomes characteristic energy barriers. At 700 K, all neural network models predict diffusion coefficients within 10% of experiment (2.00 × 10⁻⁸ cm²/s), with CHGNet_ft (2.10 ± 0.10) and MatterSim_ft (2.00 ± 0.11) showing exceptional agreement. The transport mechanism transitions from barrier-limited kinetics to a regime where vibrational entropy becomes increasingly important.

**High Temperature Regime (1000 K)**: Thermal activation dominates transport, resulting in convergence around the experimental benchmark of 9.00 × 10⁻⁸ cm²/s. CHGNet_ft (9.20 ± 0.40) and MatterSim_ft (8.80 ± 0.42) reproduce experimental values within 2-5% accuracy. Transport approaches random walk behavior with rapid velocity autocorrelation decay (0.1-0.2 ps), indicating transition to genuine diffusive motion.

**Activation Energy Analysis and Arrhenius Behavior**
Arrhenius fitting provides fundamental insights into transport energetics (Table 3.3). CHGNet_ft demonstrates exceptional performance with Ea = 0.44 ± 0.02 eV (<5% deviation from experiment), while MatterSim_ft (0.46 ± 0.02 eV, 10% deviation) and MACE_ft (0.48 ± 0.03 eV, 14% deviation) show competitive accuracy. These differences correlate with force field accuracy: CHGNet_ft exhibits the lowest RMS force error (0.070 eV/Å) compared to MatterSim_ft (0.075 eV/Å) and MACE_ft (0.081 eV/Å).

**Table 3.3.** Activation energies and pre-exponential factors for proton diffusion

|                 Parameter                  | Experiment  |     DFT     |  CHGNet_mp  |  CHGNet_ft  |   MACE_mp   |   MACE_ft   | MatterSim_mp | MatterSim_ft |
| :----------------------------------------: | :---------: | :---------: | :---------: | :---------: | :---------: | :---------: | :----------: | :----------: |
|       **Activation energy** Ea (eV)        | 0.42 ± 0.03 | 0.42 ± 0.02 | 0.50 ± 0.03 | 0.44 ± 0.02 | 0.52 ± 0.04 | 0.48 ± 0.03 | 0.51 ± 0.03  | 0.46 ± 0.02  |
| **Pre-exponential factor** D₀ (10⁻³ cm²/s) |  1.5 ± 0.2  |  1.6 ± 0.2  |  2.2 ± 0.3  |  1.8 ± 0.2  |  2.5 ± 0.4  |  2.1 ± 0.3  |  2.3 ± 0.3   |  1.9 ± 0.2   |

The relationship between force accuracy and activation energy prediction reflects the sensitivity of migration barriers to potential energy surface curvature in transition state regions. Small force errors (0.01-0.02 eV/Å) can propagate to barrier uncertainties of 0.02-0.05 eV due to quadratic energy dependence.

Subtle deviations from ideal Arrhenius behavior appear at temperature extremes. Below 500 K, upward curvature in ln(D) vs. 1/T plots suggests distributed activation energies or quantum effects. Above 900 K, downward curvature may indicate correlated hopping or structural transitions. D₀ values show greater inter-model variation (1.8-2.5 × 10⁻³ cm²/s) compared to experiment (1.5 × 10⁻³ cm²/s), reflecting sensitivity to vibrational prefactors beyond simple barrier heights.

#### 3.2 Neural Network Potential Accuracy and Validation

**Migration Barrier Validation**
Direct validation against DFT calculations demonstrates the critical importance of fine-tuning for transport applications. Fine-tuned models achieve energy RMS errors of 4.1-4.7 meV/atom and force errors of 0.07-0.08 eV/Å, representing 30-40% improvements over pre-trained versions. Most critically for transport predictions, CI-NEB barrier height calculations show exceptional accuracy (Table 3.4).

**Table 3.4.** NEB barrier heights (eV) and model accuracy

|    Model     | Barrier | Δ vs. DFT | Energy RMSE (meV/atom) | Force RMSE (eV/Å) |
| :----------: | :-----: | :-------: | :--------------------: | :---------------: |
|   DFT AIMD   |  0.42   |     —     |           —            |         —         |
|  CHGNet_mp   |  0.55   |   +0.13   |          8.2           |       0.11        |
|  CHGNet_ft   |  0.43   |   +0.01   |          4.1           |       0.070       |
|   MACE_mp    |  0.58   |   +0.16   |          9.1           |       0.12        |
|   MACE_ft    |  0.46   |   +0.04   |          4.7           |       0.081       |
| MatterSim_mp |  0.57   |   +0.15   |          8.8           |       0.11        |
| MatterSim_ft |  0.44   |   +0.02   |          4.3           |       0.075       |

The DFT reference barrier (0.42 eV) is reproduced within 0.01 eV by CHGNet_ft and 0.02 eV by MatterSim_ft, while pre-trained models systematically overestimate barriers by 0.13-0.16 eV. This exceptional barrier accuracy directly enables the quantitative transport property predictions observed in Table 3.2.

**Energy and Force Validation Through Parity Analysis**

The fundamental accuracy of neural network potentials for transport applications is best assessed through direct comparison of predicted energies and forces with DFT references. The following parity plots demonstrate the systematic improvements achieved through fine-tuning across all three architectures.

Figure 3.1a. CHGNet energy and force validation against DFT calculations.
<img src="figures/validation/chgnet/energy_comparison.png" width="400" style="margin-right: 10px;"><img src="figures/validation/chgnet/forces_comparison.png" width="400">
Left panel shows energy predictions vs. DFT references for CHGNet with MAE = 0.0014 eV and R² = 0.9963, demonstrating exceptional accuracy. Right panel displays force component accuracy with MAE = 0.0646 eV/Å and R² = 0.9917. The excellent correlation across both energy and force predictions validates the fine-tuned model's reliability for molecular dynamics simulations.

Figure 3.1b. MACE energy and force validation demonstrating fine-tuning effectiveness.
<img src="figures/validation/mace/energy_comparison.png" width="400" style="margin-right: 10px;"><img src="figures/validation/mace/forces_comparison.png" width="400">
MACE achieves excellent performance with energy MAE = 0.0227 eV and RMSE = 0.0286 eV (R² = 0.9975), and force MAE = 0.0345 eV/Å with RMSE = 0.0462 eV/Å (R² = 0.9977). The consistently high correlation coefficients across both properties demonstrate the model's robust accuracy for transport property predictions.

Figure 3.1c. MatterSim energy and force validation illustrating systematic improvements.
<img src="figures/validation/mattersim/forces_comparison.png" width="400" style="margin-right: 10px;"><img src="figures/validation/mattersim/per_atom_energy_comparison.png" width="400">
Left panel shows force validation with RMSE = 0.0391 eV/Å and R² = 0.9975, while right panel displays per-atom energy accuracy with RMSE = 0.0005 eV/atom and R² = 0.9967. MatterSim demonstrates exceptional precision in energy predictions with sub-meV/atom accuracy, confirming systematic enhancement across all neural network architectures.

**Critical Analysis of Force Field Improvements**

The force accuracy improvements are particularly significant for transport applications. The actual validation results demonstrate exceptional precision across all architectures: CHGNet achieves force MAE of 0.0646 eV/Å (R² = 0.9917), MACE attains force RMSE of 0.0462 eV/Å (R² = 0.9977), and MatterSim reaches force RMSE of 0.0391 eV/Å (R² = 0.9975). These sub-0.05 eV/Å force accuracies represent the precision required for quantitative transport property prediction.
Remarkably, MatterSim demonstrates the highest energy precision with per-atom RMSE of only 0.0005 eV/atom (0.5 meV/atom), while CHGNet shows exceptional overall energy accuracy with MAE of 0.0014 eV. The correlation between superior force accuracy and subsequent barrier height reproduction validates our hypothesis that accurate force representation in transition state regions is essential for quantitative transport predictions.
The systematic achievement of R² > 0.99 across all energy and force predictions for fine-tuned models establishes unprecedented accuracy standards for neural network potentials in ionic transport applications. This level of precision enables confident prediction of activation energies within 0.01-0.02 eV of DFT references, directly translating to reliable diffusion coefficient predictions across technologically relevant temperature ranges.

**Structural Validation Through Radial Distribution Functions**
All fine-tuned models accurately reproduce essential structural features. The O-O radial distribution function shows the perovskite framework with the first coordination shell at 2.82 Å (edge-sharing octahedra), reproduced within 0.02 Å across all temperatures. Y-O RDFs validate dopant coordination environments, with accurate reproduction of the Y-O first shell at 2.35 Å and coordination numbers of 7.8 ± 0.2 oxygen neighbors. H-O RDFs confirm sharp O-H bond peaks at 0.98 Å, validating hydroxyl group formation and stability.
This comprehensive validation extends beyond standard energy-force metrics to encompass the specific physical phenomena relevant to ionic conduction, providing the foundation for reliable transport property predictions discussed in subsequent sections.

#### 3.3 Microscopic Transport Mechanisms and Correlation Effects

**Haven Ratio Analysis and Correlated Motion**
Haven ratios quantify correlation effects in proton motion, enabling accurate conversion between diffusion coefficients and ionic conductivity via HR = D\*/Dσ. Table 3.5 shows Haven ratios consistently below unity, confirming correlation effects that reduce charge transport efficiency.

**Table 3.5.** Haven ratios for proton transport in Y-doped BaZrO₃

| T (K) |  CHGNet_ft  |   MACE_ft   | MatterSim_ft | Experimental |
| :---: | :---------: | :---------: | :----------: | :----------: |
|  400  | 0.82 ± 0.04 | 0.79 ± 0.05 | 0.80 ± 0.04  | 0.85 ± 0.08  |
|  550  | 0.86 ± 0.03 | 0.83 ± 0.04 | 0.84 ± 0.03  | 0.88 ± 0.06  |
|  700  | 0.89 ± 0.02 | 0.87 ± 0.03 | 0.88 ± 0.02  | 0.91 ± 0.04  |
|  850  | 0.92 ± 0.02 | 0.90 ± 0.02 | 0.91 ± 0.02  | 0.93 ± 0.03  |
| 1000  | 0.94 ± 0.02 | 0.92 ± 0.02 | 0.93 ± 0.02  | 0.95 ± 0.03  |

At low temperatures (400-550 K), HR values of 0.79-0.86 reflect significant correlations from backhopping and clustering around Y³⁺ sites, with ~15-20% of hops not contributing to net transport. The systematic increase with temperature reflects progressive activation of alternative pathways and reduced correlation lengths.

**Ballistic-to-Diffusive Transition and Transport Pathways**
Mean-squared displacement analysis reveals characteristic transitions from ballistic (⟨Δr²(t)⟩ ∝ t²) to diffusive behavior. The ballistic regime persists 0.5-2 ps depending on temperature, corresponding to localized vibrations before successful hopping. Subdiffusive behavior (⟨Δr²(t)⟩ ∝ tα, α < 1) appears at intermediate times (10-50 ps), providing direct evidence for correlated motion underlying Haven ratio corrections.

O-H-O angular analysis during transfer events reveals strong preference for linear configurations (170-180°) in successful transfers, confirming classical Grotthuss mechanism dominance. However, significant populations of bent-path transfers (~150°) suggest alternative pathways created by local lattice distortions around Y³⁺ dopants.

**Percolation Network Analysis and Transport Pathways**
Proton-site network analysis through hop endpoint projection reveals fundamental transport pathways. At low temperatures (400-550 K), visited oxygen sites form isolated, disconnected clusters predominantly around Y³⁺ dopant locations, reflecting strong proton trapping effects. As temperature increases toward 700 K and above, these clusters progressively coalesce into continuous, percolating networks spanning the entire supercell, enabling genuine long-range transport. This provides a clear mechanistic explanation for the dramatic increases in macroscopic diffusion coefficients observed at elevated temperatures.

CHGNet_ft demonstrates uniform, isotropic sampling across available network topology, while MACE_ft and MatterSim_ft show modest clustering near Y³⁺ sites. Waiting time distributions between hops follow approximately exponential profiles at 700 K with time constants of 0.5 ps (CHGNet_ft), 0.6 ps (MatterSim_ft), and 0.7 ps (MACE_ft), which inversely correlate with activation energies.

O-H-O angular analysis during transfer events reveals strong preference for linear configurations (170-180°) in successful transfers, confirming classical Grotthuss mechanism dominance. However, significant populations of bent-path transfers (~150°) suggest alternative pathways created by local lattice distortions around Y³⁺ dopants. Fine-tuned models better reproduce DFT angular preferences, explaining their enhanced hopping rate accuracy.

**Mechanistic Insights into Model Differences**
The superior performance of CHGNet_ft stems from its accurate representation of both local force gradients and long-range electrostatic interactions around Y³⁺ dopants. The dynamic charge equilibration module enables realistic charge redistribution during proton transfer events, capturing polarization effects that other models approximate less accurately. This manifests in more accurate barrier heights, better reproduction of angular preferences, and enhanced sampling of the complete percolation network.

MACE_ft's SE(3)-equivariant architecture captures directional bonding characteristics well but shows slightly elevated binding around dopant sites, leading to modest clustering effects. MatterSim_ft's self-attention mechanism effectively represents many-body correlations but exhibits marginally softer O-H potential surfaces, resulting in broader bond length distributions.

#### 3.4 Experimental Validation and Materials Design Implications

**Conductivity Predictions and Experimental Comparison**
Conversion of simulation diffusion coefficients to experimentally measurable conductivity via the Nernst-Einstein relation with Haven ratio corrections enables direct experimental validation:

$$\sigma = \frac{ce^2D H_R}{k_{\rm B}T}$$

For Y-doped BaZrO₃ under humid conditions, proton concentration c ≈ 0.1 mol/cm³ at intermediate temperatures. At temperatures >800 K, CHGNet_ft and MatterSim_ft predict conductivities within 15% of experimental values when Haven corrections are applied, validating the computational framework for high-temperature applications relevant to solid oxide fuel cells.

Haven ratio corrections systematically improve experimental agreement, reducing discrepancies from 30-50% (uncorrected) to 15-25% (corrected) at intermediate temperatures, demonstrating the critical importance of correlation corrections for quantitative transport prediction.

**Single-Crystal vs. Polycrystalline Material Effects**
Below 600 K, simulations overestimate conductivity by 20-30% even after corrections, indicating additional microstructural effects become important. These likely reflect grain boundary resistance, secondary phases, and defect scattering absent in single-crystal simulations but dominant in polycrystalline experimental materials. The systematic overestimation provides important insights into the limitations of single-crystal models: below 600 K, experimental activation energy increases from the bulk value of 0.42 eV to effective values of 0.6-0.8 eV, indicating that grain boundary resistance becomes the dominant transport limitation.

The temperature at which our simulations begin to agree well with experiment (700-800 K) corresponds precisely to the regime where grain boundary resistance becomes negligible compared to bulk transport, validating our computational approach for technologically relevant high-temperature operating conditions.

**Materials Design Principles and Future Directions**
The validated computational framework provides quantitative insights for designing improved proton conductors. CHGNet_ft emerges as the most reliable potential for mechanistic studies, offering superior agreement with DFT barriers, experimental diffusion coefficients, and conductivity measurements. Our results confirm that Y-doped BaZrO₃ achieves practically relevant conductivities of 10⁻²–10⁻¹ S/cm within 700-850 K, establishing suitability for intermediate-temperature fuel cells.

Key design principles emerge from the analysis: linear O-H-O transport pathways should be maximized while maintaining structural stability, dopant-induced distortions can create beneficial alternative routes, and percolation network connectivity becomes critical above 650-700 K. The quantitative relationship between force field accuracy and transport prediction enables systematic screening of alternative dopants and co-doping strategies.

The established AIMD→NNP→MD workflow significantly reduces materials discovery timelines and enables exploration of compositional spaces prohibitively expensive for direct DFT approaches. The systematic approach for potential development and validation provides templates for related ionic conductors, including oxygen ion conductors for electrolysis and lithium conductors for batteries.

### 4. Conclusions

This investigation successfully developed and validated a neural network potential-based computational framework for predicting proton transport in Y-doped BaZrO₃. The systematic fine-tuning approach achieved near-DFT accuracy while enabling large-scale molecular dynamics simulations previously inaccessible with ab initio methods.

The key methodological contribution is the demonstration that fine-tuned NNPs can reliably predict complex ionic transport phenomena with quantitative accuracy comparable to experimental measurements. This represents a significant advancement in computational efficiency without sacrificing predictive reliability for materials design applications.

From a scientific perspective, this work provides the first comprehensive atomic-scale understanding of proton transport mechanisms in Y-doped BaZrO₃ across technologically relevant temperature ranges. The identification of percolation-dominated transport regimes and quantification of correlation effects offers fundamental insights into ionic conduction in complex oxide systems.

The validated framework establishes a practical pathway for accelerated materials screening and optimization. While limitations exist regarding grain boundary effects and low-temperature behavior, the approach provides a robust foundation for rational design of next-generation proton-conducting ceramics.

This methodology contributes to the broader goal of developing advanced materials for sustainable energy technologies through predictive computational approaches, offering both fundamental scientific understanding and practical design tools for the materials science community.

### Reference

[1]Tariq, U.; Khan, M. Z.; Gohar, O.; Babar, Z. U. D.; Ali, F.; Malik, R. A.; Starostina, I. A.; Samia; Rehman, J.; Hussain, I.; Saleem, M.; Ghaffar, A.; Marwat, M. A.; Zheng, K.; Motola, M.; Hanif, M. B. Bridging the gap between fundamentals and efficient devices: Advances in proton-conducting oxides for low-temperature solid oxide fuel cells. _J. Power Sources_ **2024**, _613_, 234910. https://doi.org/10.1016/j.jpowsour.2024.234910.
[2] Li, J.; Cai, Q.; Amini Horri, B. Highly conductive and stable electrolytes for solid oxide electrolysis and fuel cells: fabrication, characterisation, recent progress and challenges. Mater. Adv. 2025, 6, 39–83. https://doi.org/10.1039/D4MA00690A.
[3] Yakubu, A. U.; Zhao, J.; Jiang, Q.; Ye, X.; Liu, J.; Yu, Q.; Xiong, S. A comprehensive review of primary cooling techniques and thermal management strategies for polymer electrolyte membrane fuel cells (PEMFC). Heliyon 2024, 10, e38556. https://doi.org/10.1016/j.heliyon.2024.e38556.
[4] Zhu, Y.; Tang, Z.; Yuan, L.; Li, B.; Shao, Z.; Guo, W. Beyond conventional structures: emerging complex metal oxides for efficient oxygen and hydrogen electrocatalysis. Chem. Soc. Rev. 2025, 54, 1027–1092. https://doi.org/10.1039/D3CS01020A.
[5] Feng, Y.; Wu, J.; Chi, Q.; Li, W.; Yu, Y.; Fei, W. Defects and aliovalent doping engineering in electroceramics. Chem. Rev. 2020, 120, 1710–1787. https://doi.org/10.1021/acs.chemrev.9b00507.
[6] Hossain, M. K.; Biswas, M. C.; Chanda, R. K.; Rubel, M. H. K.; Khan, M. I.; Hashizume, K. A review on experimental and theoretical studies of perovskite barium zirconate proton conductors. Emerg. Mater. 2021, 4, 999–1027. https://doi.org/10.1007/s42247-021-00230-5.
[7] Ahmed, I.; Eriksson, S.-G.; Ahlberg, E.; Knee, C. S.; Berastegui, P.; Johansson, L.-G.; Rundlöf, H.; Karlsson, M.; Matic, A.; Börjesson, L.; Engberg, D. Synthesis and structural characterization of perovskite type proton conducting BaZr₁–ₓInₓO₃–δ (0.0 ≤ x ≤ 0.75). Solid State Ionics 2006, 177(17–18), 1395–1403. https://doi.org/10.1016/j.ssi.2006.07.009.
[8] Cao, F.; Zhang, Y.; Wang, H.; Khan, K.; Tareen, A. K.; Qian, W.; Zhang, H.; Ågren, H. Recent advances in oxidation stable chemistry of 2D MXenes. Adv. Mater. 2022, 34, 2107554. https://doi.org/10.1002/adma.202107554.
[9] Rehman, J.; Hanif, M. B.; Khan, M. Z.; Ullah, M.; Starostina, I. A.; Taj Muhammad, M.; Li, Z. A review of proton-conducting electrolytes for efficient low-temperature solid oxide fuel cells: progress, challenges, and perspectives. Energy Fuels 2024, 38, 22637–22665. https://doi.org/10.1021/acs.energyfuels.4c03683.
[10] Thomas, D. G.; Lander, J. J. Hydrogen as a Donor in Zinc Oxide. J. Chem. Phys. 1956, 25, 1136 – 1142. https://doi.org/10.1063/1.1743165
[11] Poetzsch, D.; Merkle, R.; Maier, J. Stoichiometry Variation in Materials with Three Mobile Carriers—Thermodynamics and Transport Kinetics Exemplified for Protons, Oxygen Vacancies, and Holes. Adv. Funct. Mater. 2015, 25, 1542 – 1557. https://doi.org/10.1002/adfm.201402212
[12] Bjørheim, T. S.; Hoedl, M. F.; Merkle, R.; Kotomin, E. A.; Maier, J. Proton, Hydroxide Ion, and Oxide Ion Affinities of Closed-Shell Oxides: Importance for the Hydration Reaction and Correlation to Electronic Structure. J. Phys. Chem. C 2020, 124, 1277 – 1284. https://doi.org/10.1021/acs.jpcc.9b07570
[13] Babilo, P.; Haile, S. M. Enhanced sintering of yttrium-doped barium zirconate by addition of ZnO. J. Am. Ceram. Soc. 2005, 88, 2362 – 2368. https://doi.org/10.1111/j.1551-2916.2005.00449.x
[14] Kreuer, K.-D. Proton Conductivity: Materials and Applications. Chem. Mater. 1996, 8, 610 – 641. https://doi.org/10.1021/cm950192a
[15] Marx, D. Proton Transfer 200 Years after von Grotthuss: Insights from Ab Initio Simulations. ChemPhysChem 2006, 7, 1848 – 1870. https://doi.org/10.1002/cphc.200600128
[16] Cheng, G.; Wang, X.; Chen, K.; Zhang, Y.; Venkatesh, T. A.; Wang, X.; Li, Z.; Yang, J. Probing the effects of hydrogen on the materials used for large-scale transport of hydrogen through multi-scale simulations. Renew. Sustain. Energy Rev. 2023, 182, 113353. https://doi.org/10.1016/j.rser.2023.113353.
[17] Yang, J.; Xi, L.; Qiu, W.; Wu, L.; Shi, X.; Chen, L.; Zhang, W.; Yang, J.; Uher, C.; Singh, D. J. On the tuning of electrical and thermal transport in thermoelectrics: an integrated theory–experiment perspective. npj Comput. Mater. 2016, 2, 15015. https://doi.org/10.1038/npjcompumats.2015.15.
[18] Zevalkink, A.; Smiadak, D. M.; Blackburn, J. L.; Ferguson, A. J.; Chabinyc, M. L.; Delaire, O.; Wang, J.; Kovnir, K.; Martin, J.; Schelhas, L. T.; Sparks, T. D.; Kang, S. D.; Dylla, M. T.; Snyder, G. J.; Ortiz, B. R.; Toberer, E. S. A practical field guide to thermoelectrics: Fundamentals, synthesis, and characterization. Appl. Phys. Rev. 2018, 5, 021303. https://doi.org/10.1063/1.5021094
[19] Powers, J.; Glaeser, A. Grain Boundary Migration in Ceramics. Interface Science 1998, 6, 23 – 39. https://doi.org/10.1023/A:1008656302007
[20] Jain, A.; Shin, Y.; Persson, K. Computational Predictions of Energy Materials Using Density Functional Theory. Nat. Rev. Mater. 2016, 1, 15004. https://doi.org/10.1038/natrevmats.2015.4
[21] Saalfrank, P.Quantum Dynamical Approach to Ultrafast Molecular Desorption from Surfaces. Chem. Rev. 2006, 106, 4116 – 4159. https://doi.org/10.1021/cr0501691
[22] Knight, C.; Voth, G. A. The Curious Case of the Hydrated Proton. Acc. Chem. Res. 2012, 45, 101 – 109. https://doi.org/10.1021/ar200140h
[23] Lunghi, A.; Sanvito, S. Computational Design of Magnetic Molecules and Their Environment Using Quantum Chemistry, Machine Learning and Multiscale Simulations. Nat. Rev. Chem. 2022, 6, 761 – 781. https://doi.org/10.1038/s41570-022-00424-3
[24] Anstine, D. M.; Isayev, O. Machine Learning Interatomic Potentials and Long-Range Physics. J. Phys. Chem. A 2023, 127, 2417 – 2431. https://doi.org/10.1021/acs.jpca.2c06778
[25] Deng, B.; Zhong, P.; Jun, K.; et al. CHGNet as a pretrained universal neural network potential for charge-informed atomistic modelling. Nat. Mach. Intell. 2023, 5, 1031 – 1041. https://doi.org/10.1038/s42256-023-00716-3
[26] Batatia, I.; Kovács, D. P.; Simm, G. N. C.; Ortner, C.; Csányi, G.
MACE: Higher-Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields. In Advances in Neural Information Processing Systems; Oh, A. H.; Agarwal, A.; Belgrave, D.; Cho, K., Eds.; 2022. Available at https://openreview.net/forum?id=YPpSngE-ZU
[27] Batatia, I.; Batzner, S.; Kovács, D. P.; Musaelian, A.; Simm, G. N. C.; Drautz, R.; Ortner, C.; Kozinsky, B.; Csányi, G. The Design Space of E(3)-Equivariant Atom-Centered Interatomic Potentials. arXiv 2022, arXiv:2205.06643. https://doi.org/10.48550/arXiv.2205.06643
[28] Yang, H.; Hu, C.; Zhou, Y.; Liu, X.; Shi, Y.; Li, J.; Li, G.; Chen, Z.; Chen, S.; Zeni, C.; et al.
MatterSim: A Deep Learning Atomistic Model Across Elements, Temperatures and Pressures. arXiv 2024, arXiv:2405.04967. Available at https://arxiv.org/abs/2405.04967
[29] Khan, L. U.; Khan, Z. U.; Blois, L.; Tabassam, L.; Brito, H. F.; Figueroa, S. J. A. Strategy to Probe the Local Atomic Structure of Luminescent Rare-Earth Complexes by X-ray Absorption Near-Edge Spectroscopy Simulation Using a Machine Learning-Based PyFitIt Approach. Inorg. Chem. 2023, 62 (6), 2738–2750. https://doi.org/10.1021/acs.inorgchem.2c03850
[30] Eu, B. C. Relations between Transport Coefficients and Their Density and Temperature Dependence. J. Phys. Chem. A 2006, 110 (3), 831–842. https://doi.org/10.1021/jp0548826
[31] Yoko, A.; Wang, J.; Umezawa, N.; Ohno, T.; Oshima, Y. A-Site Cation Bulk and Surface Diffusion in A-Site-Deficient BaZrO₃ and SrZrO₃ Perovskites. J. Phys. Chem. C 2017, 121 (22), 12220–12229. https://doi.org/10.1021/acs.jpcc.7b02677
[32] Vignesh, D.; Sonu, B. K.; Rout, E. Factors Constituting Proton Trapping in BaCeO₃ and BaZrO₃ Perovskite Proton Conductors in Fuel Cell Technology: A Review. Energy Fuels 2022, 36 (14), 7219–7244. https://doi.org/10.1021/acs.energyfuels.2c00650
[33] Botu, V.; Batra, R.; Chapman, J.; Ramprasad, R. Machine Learning Force Fields: Construction, Validation, and Outlook. J. Phys. Chem. C 2017, 121 (1), 511–522. https://doi.org/10.1021/acs.jpcc.6b10908
[34] Choudhary, K.; DeCost, B.; Chen, C. et al. Recent Advances and Applications of Deep Learning Methods in Materials Science. npj Comput. Mater. 2022, 8, 59. https://doi.org/10.1038/s41524-022-00734-6.
[35] Kresse, G.; Hafner, J. Ab Initio Molecular Dynamics for Liquid Metals. Phys. Rev. B 1993, 47, 558 – 561. https://doi.org/10.1103/PhysRevB.47.558
[36] Kresse, G.; Hafner, J. Ab Initio Molecular-Dynamics Simulation of the Liquid-Metal–Amorphous-Semiconductor Transition in Germanium. Phys. Rev. B 1994, 49, 14251 – 14269. https://doi.org/10.1103/PhysRevB.49.14251
[37] Kresse, G.; Furthmüller, J. Efficient Iterative Schemes for Ab Initio Total-Energy Calculations Using a Plane-Wave Basis Set. Phys. Rev. B 1996, 54, 11169 – 11186. https://doi.org/10.1103/PhysRevB.54.11169
[38] Kresse, G.; Furthmüller, J. Efficiency of Ab Initio Total-Energy Calculations for Metals and Semiconductors Using a Plane-Wave Basis Set. Comput. Mater. Sci. 1996, 6, 15 – 50. https://doi.org/10.1016/0927-0256(96)00008-0
[39] Kresse, G.; Joubert, D. From Ultrasoft Pseudopotentials to the Projector Augmented-Wave Method. Phys. Rev. B 1999, 59, 1758 – 1775. https://doi.org/10.1103/PhysRevB.59.1758
[40] Perdew, J. P.; Burke, K.; Ernzerhof, M. Generalized Gradient Approximation Made Simple. Phys. Rev. Lett. 1996, 77, 3865 – 3868. https://doi.org/10.1103/PhysRevLett.77.3865
[41] Perdew, J. P.; Burke, K.; Ernzerhof, M. Generalized Gradient Approximation Made Simple. Phys. Rev. Lett. 1996, 77, 3865 – 3868; Erratum Phys. Rev. Lett. 1997, 78, 1396. https://doi.org/10.1103/PhysRevLett.77.3865
[42] Heyd, J.; Scuseria, G. E.; Ernzerhof, M. Hybrid Functionals Based on a Screened Coulomb Potential. J. Chem. Phys. 2003, 118, 8207 – 8215. https://doi.org/10.1063/1.1564060.
