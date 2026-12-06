"""Build the BZY model cells.

* parent cell: cubic BaZrO3, a = 4.192 A (written as BaZrO3.cif);
* four 2x2x2 cells (Ba8Zr7YO24H, 41 atoms) for relaxation and AIMD sampling;
* the 4x4x4 production cell (Ba64Zr56Y8O192H8, 328 atoms) for NNP-MD and an
  independently generated cell with a different Y/H arrangement.
Y and H are placed with the geometric constraints of STRUCTURES in parameters.py.
Output: runs/01_structures/{BaZrO3.cif, aimd_initial/, md_production/, md_alt_arrangement/}.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import json

from ase.io import write
from ase.spacegroup import crystal

from doping import generate_doped_structure
from parameters import STRUCTURES
from trajectory_io import write_gpumd_xyz


def parent_cell(cfg):
    p = cfg["parent"]
    return crystal(list(p["sites"]), basis=list(p["sites"].values()), spacegroup=p["spacegroup"],
                   cellpar=[p["a"], p["a"], p["a"], 90, 90, 90])


def _doped(cfg, parent_file: Path, supercell, seed):
    c = cfg["constraints"]
    return generate_doped_structure(
        input_file=str(parent_file), supercell_matrix=supercell,
        doping_fraction=cfg["doping_fraction"], dopant=cfg["dopant"], host=cfg["host"],
        random_seed=seed, add_proton_flag=True, use_distance_constraints=True,
        min_yy_distance=c["min_yy_distance"], screening_radius=c["screening_radius"],
        min_hh_distance=c["min_hh_distance"])


def build(cfg, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    parent_file = out / "BaZrO3.cif"
    write(parent_file, parent_cell(cfg))

    a = cfg["aimd_cells"]
    (out / "aimd_initial").mkdir(exist_ok=True)
    for i in range(a["n_configurations"]):
        atoms, meta = _doped(cfg, parent_file, a["supercell"], a["seed"] + i)
        write(out / "aimd_initial" / f"POSCAR_{i + 1:03d}", atoms, format="vasp")
        (out / "aimd_initial" / f"POSCAR_{i + 1:03d}.json").write_text(json.dumps(meta, indent=2))

    m = cfg["md_cells"]
    for which in ("production", "alt_arrangement"):
        d = out / f"md_{which}"
        d.mkdir(exist_ok=True)
        atoms, meta = _doped(cfg, parent_file, m["supercell"], m[which]["seed"])
        write(d / "model_H", atoms, format="vasp")
        (d / "model_H.json").write_text(json.dumps(meta, indent=2))
        write_gpumd_xyz(atoms, d / "model.xyz")


def main(argv=None):
    cfg = STRUCTURES
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/01_structures")
    args = ap.parse_args(argv)
    build(cfg, Path(args.out))
    print(f"structures written to {args.out}")


if __name__ == "__main__":
    main()
