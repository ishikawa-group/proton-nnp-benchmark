# proton-nnp-benchmark

[![DOI](https://img.shields.io/badge/DOI-10.1021%2Facsomega.6c04355-blue)](https://doi.org/10.1021/acsomega.6c04355)
[![tests](https://github.com/ishikawa-group/proton-nnp-benchmark/actions/workflows/tests.yml/badge.svg)](https://github.com/ishikawa-group/proton-nnp-benchmark/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code for benchmarking proton diffusion in Y-doped BaZrO3 with fine-tuned
neural-network potentials (NEP, MACE, SevenNet) against DFT and experiment.

> L. Yang and A. Ishikawa, "Comparing Neural-Network Potential Workflows for Proton
> Diffusion in Y-Doped BaZrO3", *ACS Omega* (2026).
> DOI: [10.1021/acsomega.6c04355](https://doi.org/10.1021/acsomega.6c04355)

## Structures

The model cells are built with [AtoMosaic](https://github.com/ishikawa-group/atomosaic), which `pip install -r requirements.txt` installs.

```bash
python src/01_structures/01_build_structures.py                  # the structures of the article
python src/01_structures/01_build_structures.py --new --seed 1   # other Y/H arrangements with the same composition
```

The Y and H positions of the article are in `src/00_common/parameters.py`. They were first drawn with the script in
[v1.0.0](https://github.com/ishikawa-group/proton-nnp-benchmark/tree/v1.0.0), the code as published with the article.

## Citation

```bibtex
@article{Yang2026BZYNNP,
  author  = {Yang, Long and Ishikawa, Atsushi},
  title   = {Comparing Neural-Network Potential Workflows for Proton Diffusion in Y-Doped {BaZrO$_3$}},
  journal = {ACS Omega},
  year    = {2026},
  doi     = {10.1021/acsomega.6c04355}
}
```

## License

MIT, see [LICENSE](LICENSE).

## Contact

- Maintainer: Long Yang
- Supervisor: Prof. Atsushi Ishikawa
