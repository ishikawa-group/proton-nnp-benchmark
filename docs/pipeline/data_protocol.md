# Data Protocol (BYZ/BZY Proton Diffusion Benchmark)

This document defines the data generation and selection protocol for 12.5% Y-doped BaZrO3 (2x2x2 supercell) with protons. The key rule is:

- H count equals Y count in the supercell.

For a 2x2x2 BaZrO3 supercell (8 B-sites), 12.5% Y doping means 1 Zr->Y, and thus 1 H.

---

## 1. Structure Definition

- Base structure: BaZrO3 2x2x2 supercell
- Doping: 1 Zr -> Y (12.5% on B-site)
- Protonation: 1 H per Y (H count equals Y count)
- Element order (consistent with VASP and downstream models): Ba Zr Y O H

Recommended to prepare 2-3 initial H positions/orientations to reduce bias.

---

## 2. AIMD Settings

- Temperatures: 500, 600, 700, 800, 900, 1000, 1100, 1200 K
- Time step: 0.5 fs
- Duration: 10 ps per temperature
- Ensemble: NVT
- Trajectory save interval: every 5 fs (every 10 steps)

Output per temperature:

- `traj.extxyz` (or equivalent), with cell and atomic species

---

## 3. Event Detection (Proton Transfer / Reorientation)

Purpose: ensure training data includes diffusion-relevant transition states.

Definitions:

- Owner O: for each H, assign the closest O at each frame (min O-H distance).
- Transfer event: owner O changes between consecutive frames.
- Reorientation event: owner unchanged but O-H vector changes beyond a threshold (default 60 degrees) or hydrogen bond partner changes.

Event window sampling:

- For each transfer event, sample frames in a window of t_event +/- 100 fs
- Store event pool as extxyz

Output:

- `events.csv` (event index, time, owner O, etc.)
- `event_pool.extxyz`

---

## 4. Selection Strategy (Total <= 500 frames)

Total target: 480 frames.

Per temperature (60 frames each):

- 40 frames: FPS + SOAP (diversity coverage)
- 20 frames: from event_pool (transition coverage)

If a temperature has insufficient events:

- Fill remaining quota from FPS pool

Optional pre-FPS stratification:

- Simple binning by O-H bond length or a low-dimensional SOAP-PCA
- Goal: avoid FPS selecting only dominant equilibrium structures

Final output:

- `selected.extxyz` (480 frames total)

Selection tools:

- `src/model/01_vasp/3_fps_soap.py`

---

## 5. DFT Single-Point Labels

- Label all selected frames with DFT energies and forces
- Stress optional (needed only if NPT or stress benchmarks are required)

Final labeled dataset:

- `labeled.extxyz`

---

## 6. Notes on Low-Temperature AIMD

If transfer events at 500-700 K are too few:

- Use these temperatures primarily for structural comparison (RDF, local geometry)
- For diffusion coefficients and Arrhenius fits, prioritize 900-1200 K

This avoids unstable D(T) fits caused by rare events at low T.
