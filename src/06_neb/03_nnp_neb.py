"""NEB / climbing-image NEB with an NNP in ASE.

The two endpoints are relaxed with the NNP at fixed cell and then held fixed.
The band (path-dependent number of intermediate images, 5-15) is interpolated
with IDPP, optimized with ordinary NEB to 0.01 eV/A and then with climbing-image
NEB to 0.02 eV/A. Image energies are written relative to the initial state, and
the forward/reverse heights are referenced to the path's own endpoints:
    dE_forward = E_max - E_initial,   dE_reverse = E_max - E_final

Usage:
    python src/06_neb/03_nnp_neb.py --calc nep_ft --path near_Y_transfer \
        --initial ini.vasp --final fin.vasp
The model file is taken from CHECKPOINTS in parameters.py unless --model is given.
Output: runs/06_neb/<calc>/<path>/{band.extxyz, heights.json}
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import json

import numpy as np
from ase.io import read, write
from ase.mep import NEB as Band
from ase.optimize import FIRE

from calculators import calculator
from parameters import CHECKPOINTS, FILES, NEB


def main(argv=None):
    cfg = NEB["nnp"]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calc", required=True, choices=[c for c in CHECKPOINTS if "_s" not in c])
    ap.add_argument("--model", help="model file (default: CHECKPOINTS[calc])")
    ap.add_argument("--initial", required=True)
    ap.add_argument("--final", required=True)
    ap.add_argument("--n-images", type=int, help="intermediate images (default: NEB['nnp'] in parameters.py)")
    ap.add_argument("--endpoint-fmax", type=float, default=cfg["endpoint_fmax"])
    ap.add_argument("--neb-fmax", type=float, default=cfg["neb_fmax"])
    ap.add_argument("--cineb-fmax", type=float, default=cfg["cineb_fmax"])
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--path", required=True, choices=NEB["paths"])
    args = ap.parse_args(argv)

    if args.n_images is None:
        args.n_images = cfg["n_images_by_case"].get(f"{args.calc}/{args.path}", cfg["n_images"])
    out = FILES["neb"] / args.calc / args.path
    out.mkdir(parents=True, exist_ok=True)
    calc = calculator(args.calc, args.model or CHECKPOINTS[args.calc])

    ends = []
    for name, path in (("initial", args.initial), ("final", args.final)):
        atoms = read(path)
        atoms.calc = calc
        FIRE(atoms, logfile=str(out / f"{name}_relax.log")).run(fmax=args.endpoint_fmax, steps=args.max_steps)
        ends.append(atoms)

    images = [ends[0]] + [ends[0].copy() for _ in range(args.n_images)] + [ends[1]]
    for im in images[1:-1]:
        im.calc = calc
    band = Band(images, climb=False)
    band.interpolate(method="idpp", mic=True)
    FIRE(band, logfile=str(out / "neb.log")).run(fmax=args.neb_fmax, steps=args.max_steps)
    band.climb = True
    FIRE(band, logfile=str(out / "cineb.log")).run(fmax=args.cineb_fmax, steps=args.max_steps)

    E = np.array([im.get_potential_energy() for im in images])
    write(out / "band.extxyz", images)
    result = dict(calc=args.calc, n_images=args.n_images,
                  energies_rel_eV=(E - E[0]).tolist(),
                  forward_eV=float(E.max() - E[0]), reverse_eV=float(E.max() - E[-1]))
    (out / "heights.json").write_text(json.dumps(result, indent=2))
    print(f"forward {result['forward_eV']:.3f} eV, reverse {result['reverse_eV']:.3f} eV")


if __name__ == "__main__":
    main()
