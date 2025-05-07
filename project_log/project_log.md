# Project Log

## 2025-05-05 to 2025-05-11

### Progress

_to be continue..._

- **Resolved the MACE_FT MD Structure Disintegration Issue**.Now MD simulations run stably and support further model fine-tuning and energy comparison.

- Completed small-scale MD for the poster.

## 2025-04-28 to 2025-05-04

### Progress

- **Resolved the MACE_FT MD Structure Disintegration Issue**.Now MD simulations run stably and support further model fine-tuning and energy comparison.

- Completed small-scale MD for the poster.

## 2025-04-21 to 2025-04-27

### Progress

- **Redesigned the ChgNet dataset collection method** to achieve high-accuracy DFT vs NNP comparison.
- **Tested various versions of the MACE model** (small, mid, large, and mpa, etc.), all achieving high-accuracy DFT vs NNP results.
- **Issue during material optimization:**  
  During the pre-MACE_FT MD optimization phase, material energy kept increasing, preventing proper MD simulations.

### Troubleshooting and Experiments

- **Simplified parameter settings** and tried multi-head fine-tuning strategies to improve model stability.
- **Tested orb v3 model:**
  - Encountered configuration conflicts during backpropagation in the official repo.
  - Docker deployment failed.
  - Plan to submit issues to the official repo when time permits.

### Next Steps

- Further simplify and optimize parameter settings(MACE).
- Continue experimenting with multi-head fine-tuning and other optimization methods.
- Submit bug reports to the orb v3 repository when possible.

---

## 2025-04-14 to 2025-04-20

### Progress

- **Completed the coding stage:**
  - Finalized data preparation, training scripts, and configuration setup.
- **Began fine-tuning the MACE model** with adjusted parameters to find the best model.

### Issues

- **Unstable and fluctuating energy loss** during fine-tuning, likely related to parameterization.

### Next Steps

- Save model checkpoints regularly.
- Compare and evaluate checkpoints to select the best model.
