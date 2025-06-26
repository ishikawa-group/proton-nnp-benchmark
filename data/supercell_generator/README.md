## Y-doped BaZrO₃ Supercell Generator(supercell_generator.py)

A Python tool for generating Y-doped BaZrO₃ perovskite structures with proton incorporation for computational studies of proton transport in solid oxide fuel cells.

### What it does

- Generates Y-doped BaZrO₃ supercells with charge-neutral Y³⁺-H⁺ compensation
- Implements distance constraints: Y-Y ≥5.0Å, H-H ≥2.0Å, Y³⁺ screening radius 4.0Å
- Produces structures compatible with DFT calculations and neural network potential training
- Supports both training configurations (2×2×2) and production simulations (4×4×4)

### Basic Usage

#### Command Line

```bash
# All available options
python supercell_generator.py \
  --input inital_structure/BaZrO3.cif \
  --supercell 2 2 2 \
  --dopant Y \
  --host Zr \
  --ratio 0.1 \
  --n_protons 1 \
  --n_candidates 2 \
  --format cif \
  --seed 42 \
  --output_dir structures
```

## Output

- **Structure files**: CIF/POSCAR/XYZ formats
- **Metadata**: JSON file with composition and parameters
- **Validation**: Automatic charge neutrality and distance constraint checks

Generated structures are ready for use in DFT calculations, neural network potential training, and molecular dynamics simulations.
