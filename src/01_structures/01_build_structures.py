"""Build the BZY model cells with AtoMosaic (https://github.com/ishikawa-group/atomosaic).

* parent cell: cubic BaZrO3, a = 4.192 A (written as BaZrO3.cif);
* four 2x2x2 cells (Ba8Zr7YO24H, 41 atoms) for relaxation and AIMD sampling;
* the 4x4x4 production cell (Ba64Zr56Y8O192H8, 328 atoms) for NNP-MD and an
  independently generated cell with a different Y/H arrangement.

By default the Y/H arrangements of the article (in parameters.py) are rebuilt.
With --new, other arrangements are drawn with the rules of STRUCTURES in parameters.py;
they are not the structures of the article.
Output: runs/01_structures/{BaZrO3.cif, aimd_initial/, md_production/, md_alt_arrangement/}.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import json
from importlib.metadata import version

import numpy as np
from ase import Atoms
from ase.io import write
from ase.spacegroup import crystal
from atomosaic import Builder
from atomosaic.environments import identify

from parameters import STRUCTURES
from trajectory_io import write_gpumd_xyz


def parent_cell(cfg):
    p = cfg["parent"]
    return crystal(list(p["sites"]), basis=list(p["sites"].values()), spacegroup=p["spacegroup"],
                   cellpar=[p["a"], p["a"], p["a"], 90, 90, 90])


def host_cell(cfg, supercell):
    """The undoped supercell."""
    return Builder(parent_cell(cfg)).repeat(supercell)


def article_structure(cfg, name, supercell):
    """The arrangement of the article: Y and H put on the host, then checked by AtoMosaic."""
    host, given = host_cell(cfg, supercell), cfg["article"][name]
    atoms = host.parent.atoms.copy()
    atoms.symbols[given["Y"]] = cfg["dopant"]
    atoms += Atoms(["H"] * len(given["H"]), positions=given["H"])
    configuration = identify(atoms, host).configuration
    return _finish(configuration.atoms(), cfg), configuration


def new_structures(cfg, supercell, n, seed):
    """``n`` different charge-neutral arrangements: Y apart from each other and every H on an O next to Y."""
    c, host, dopant = cfg["constraints"], cfg["host"], cfg["dopant"]
    builder = host_cell(cfg, supercell)
    n_dopants = round(cfg["doping_fraction"] * int(np.prod(supercell)))
    builder.substitute(host, dopant, count=n_dopants).compensate(hydration=1)  # one H per Y, no O vacancy
    builder.neighbors_per_atom("H", dopant, min=1)
    if n_dopants > 1:
        builder.min_distance(dopant, dopant, c["min_yy_distance"])
        candidates = builder.generate(20 * n, seed=seed)
    else:  # one Y and one H: all sites are equivalent, only the O-H direction differs
        candidates = builder.generate(1, seed=seed).orientations(20 * n, seed=seed)
    chosen = {}
    for configuration in candidates:
        atoms = configuration.atoms()
        if _min_hh(atoms) >= c["min_hh_distance"]:
            chosen.setdefault(_surroundings_of_h(atoms), (_finish(atoms, cfg), configuration))
    if len(chosen) < n:
        raise RuntimeError(f"Only {len(chosen)} of {n} different structures were found; try another seed.")
    return list(chosen.values())[:n]


def _min_hh(atoms):
    h = np.flatnonzero(atoms.symbols == "H")
    return min((atoms.get_distance(i, j, mic=True) for i in h for j in h if i < j), default=np.inf)


def _surroundings_of_h(atoms):
    """Distances from each H to all atoms; equal for two copies of the same structure."""
    return tuple(sorted(tuple(sorted((str(s), round(float(d), 2)) for s, d in
                                     zip(atoms.symbols, atoms.get_distances(i, range(len(atoms)), mic=True))))
                        for i in np.flatnonzero(atoms.symbols == "H")))


def _finish(atoms, cfg):
    """Wrap the atoms into the cell and sort them by element, then by z, y and x."""
    for name in ("site_id", "host_id"):
        del atoms.arrays[name]
    atoms.wrap()
    return atoms[sorted(range(len(atoms)), key=lambda i: (cfg["element_order"].index(atoms[i].symbol),
                                                          *atoms.positions[i][::-1].round(6)))]


def _record(path, atoms, configuration, source):
    path.write_text(json.dumps({"source": source, "formula": atoms.get_chemical_formula(), "n_atoms": len(atoms),
                                "formal_charge": configuration.charge, "atomosaic": version("atomosaic")}, indent=2))


def build(cfg, out: Path, new: bool = False, seed: int = 0):
    out.mkdir(parents=True, exist_ok=True)
    write(out / "BaZrO3.cif", parent_cell(cfg))
    small, large = cfg["aimd_cells"], cfg["md_cells"]
    names = [f"aimd_initial_{i + 1:03d}" for i in range(small["n_configurations"])]
    cells = ["md_production", "md_alt_arrangement"]
    if new:
        source = f"new arrangement, seed {seed}"
        built = dict(zip(names, new_structures(cfg, small["supercell"], len(names), seed)))
        built |= zip(cells, new_structures(cfg, large["supercell"], len(cells), seed))
    else:
        source = "arrangement of the article"
        built = {name: article_structure(cfg, name, small["supercell"]) for name in names}
        built |= {name: article_structure(cfg, name, large["supercell"]) for name in cells}

    (out / "aimd_initial").mkdir(exist_ok=True)
    for name in names:
        file = out / "aimd_initial" / name.replace("aimd_initial", "POSCAR")
        atoms, configuration = built[name]
        write(file, atoms, format="vasp")
        _record(file.with_name(file.name + ".json"), atoms, configuration, source)
    for name in cells:
        (out / name).mkdir(exist_ok=True)
        atoms, configuration = built[name]
        write(out / name / "model_H", atoms, format="vasp")
        write_gpumd_xyz(atoms, out / name / "model.xyz")
        _record(out / name / "model_H.json", atoms, configuration, source)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="default: runs/01_structures, or runs/01_structures_new with --new")
    ap.add_argument("--new", action="store_true", help="draw new Y/H arrangements instead of those of the article")
    ap.add_argument("--seed", type=int, default=0, help="seed for --new")
    args = ap.parse_args(argv)
    out = args.out or ("runs/01_structures_new" if args.new else "runs/01_structures")
    build(STRUCTURES, Path(out), args.new, args.seed)
    print(f"structures written to {out}")


if __name__ == "__main__":
    main()
