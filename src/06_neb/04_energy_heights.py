"""Forward/reverse energy heights and deviations from PBE.

Each height is referenced to the endpoints of its own path or segment:
    dE_forward = E_max - E_initial,   dE_reverse = E_max - E_final
PBE from the converged CI-NEB band, r2SCAN//PBE from the single points at the
PBE geometries, and the NNPs from runs/06_neb/<calc>/<path>/heights.json.
Writes runs/06_neb/heights.csv and runs/06_neb/mean_abs_dev.csv
(mean and maximum absolute deviation from PBE over the ten heights).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import csv
import json

import numpy as np
from ase.io import read

from parameters import NEB
from vasp_files import band_energies

ROOT = Path("runs/06_neb")
NNP_COLUMNS = [f"{m}_{s}" for m in ("nep", "mace", "sevennet") for s in ("pt", "ft")]


def forward_reverse(energies):
    e = np.asarray(energies, float)
    return e.max() - e[0], e.max() - e[-1]


def r2scan_energies(folder: Path):
    dirs = sorted(d for d in folder.iterdir() if d.is_dir() and d.name.isdigit())
    return [read(d / "OUTCAR", format="vasp-out").get_potential_energy() for d in dirs]


def collect(root: Path = ROOT):
    rows = []
    for p in NEB["paths"]:
        h = {"PBE": forward_reverse(band_energies(root / "pbe" / p / "stage2_cineb")[1]),
             "r2SCAN//PBE": forward_reverse(r2scan_energies(root / "r2scan" / p))}
        for c in NNP_COLUMNS:
            js = root / c / p / "heights.json"
            if js.exists():
                d = json.loads(js.read_text())
                h[c] = (d["forward_eV"], d["reverse_eV"])
        for k, direction in enumerate("FR"):
            rows.append({"path": p, "direction": direction, **{c: v[k] for c, v in h.items()}})
    return rows


def deviations(rows):
    pbe = np.array([r["PBE"] for r in rows])
    out = []
    for col in [c for c in rows[0] if c not in ("path", "direction", "PBE")]:
        d = np.abs(np.array([r[col] for r in rows]) - pbe)
        out.append({"method": col, "mean_abs_dev": d.mean(), "max_abs_dev": d.max()})
    return out


def write_csv(rows, file):
    with open(file, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args(argv)
    rows = collect(Path(args.root))
    dev = deviations(rows)
    write_csv(rows, Path(args.root) / "heights.csv")
    write_csv(dev, Path(args.root) / "mean_abs_dev.csv")
    for d in dev:
        print(f"{d['method']:12s} mean {d['mean_abs_dev']:.3f} eV  max {d['max_abs_dev']:.3f} eV")


if __name__ == "__main__":
    main()
