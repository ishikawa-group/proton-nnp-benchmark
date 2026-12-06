"""DFT energies and geometries of the relaxed starting configurations.

Small cells (four 41-atom AIMD starting configurations):
    E(sigma->0) of the final relaxation step, energies relative to the lowest;
    minimum periodic Y-H, O-H, Zr-H and Ba-H distances, initial vs relaxed.
Large cells (two 328-atom arrangements):
    E(sigma->0), Delta E = E_alternative - E_production (eV and meV/atom),
    final maximum force.

Input:  runs/02_dft_dataset/relax/cfg_*/{POSCAR, OUTCAR}
        runs/02_dft_dataset/large_cell_relax/{production,alt_arrangement}/OUTCAR
Output: runs/05_analysis/dft_energies/{small_cells.csv, large_cells.csv}
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import csv

import numpy as np
from ase.io import read

PAIRS = [("Y", "H"), ("O", "H"), ("Zr", "H"), ("Ba", "H")]


def min_pair_distance(atoms, a, b):
    sym = np.array(atoms.get_chemical_symbols())
    d = atoms.get_all_distances(mic=True)[np.ix_(sym == a, sym == b)]
    return d.min()


def final_state(task):
    """Last ionic step of a VASP relaxation: Atoms with energy(sigma->0) and forces."""
    return read(Path(task) / "OUTCAR", format="vasp-out", index=-1)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--small", default="runs/02_dft_dataset/relax")
    ap.add_argument("--large", default="runs/02_dft_dataset/large_cell_relax")
    ap.add_argument("--out", default="runs/05_analysis/dft_energies")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tasks = sorted(Path(args.small).glob("cfg_*"))
    if tasks:
        rows = []
        for task in tasks:
            initial, final = read(task / "POSCAR", format="vasp"), final_state(task)
            row = dict(configuration=task.name, energy_eV=final.get_potential_energy())
            for a, b in PAIRS:
                row[f"{a}-{b}_initial_A"] = min_pair_distance(initial, a, b)
                row[f"{a}-{b}_relaxed_A"] = min_pair_distance(final, a, b)
            rows.append(row)
        e_min = min(r["energy_eV"] for r in rows)
        for r in rows:
            r["relative_meV"] = 1000 * (r["energy_eV"] - e_min)
        write_csv(out / "small_cells.csv", rows)

    large = {w: Path(args.large) / w for w in ("production", "alt_arrangement")}
    if all((p / "OUTCAR").exists() for p in large.values()):
        states = {w: final_state(p) for w, p in large.items()}
        e_ref = states["production"].get_potential_energy()
        rows = []
        for w, atoms in states.items():
            dE = atoms.get_potential_energy() - e_ref
            rows.append(dict(arrangement=w, energy_eV=atoms.get_potential_energy(), relative_eV=dE,
                             relative_meV_atom=1000 * dE / len(atoms),
                             max_force_eV_A=np.linalg.norm(atoms.get_forces(), axis=1).max()))
        write_csv(out / "large_cells.csv", rows)
    print(f"results in {out}")


if __name__ == "__main__":
    main()
