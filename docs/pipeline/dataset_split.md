# Dataset Split Protocol

Goal: 9:1 split while avoiding temporal leakage and ensuring all temperatures are represented in both train/val.

---

## 1. Split Rule

- Split per temperature
- Within each temperature, use block-based split (time-ordered blocks)
- Allocate 9 blocks to train, 1 block to val

This preserves temporal locality and prevents leakage.

---

## 2. Example Procedure

For each temperature subset (60 frames):

1. Sort by time index
2. Divide into 10 sequential blocks (6 frames per block)
3. Choose 1 block as validation
4. Remaining 9 blocks as training

Repeat for each temperature and merge.

---

## 3. Outputs

- `train.extxyz` (~432 frames)
- `val.extxyz` (~48 frames)
- `splits/` directory with explicit frame IDs for reproducibility

---

## 4. Seed Handling

If multiple AIMD seeds are used:

- Apply the same block-based rule per seed and per temperature
- Merge after splitting to keep distribution balanced
