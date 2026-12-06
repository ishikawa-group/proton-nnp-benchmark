"""r2SCAN//PBE single-point inputs on a converged PBE CI-NEB band.

Single points at the PBE initial, highest-energy and final geometries
(METAGGA = R2SCAN, LASPH, LMAXTAU = 6) with the cutoff and k-mesh of the DFT dataset.
Input:  runs/06_neb/pbe/<path>/stage2_cineb/
Output: runs/06_neb/r2scan/<path>/NN/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse

from ase.io import read, write

from parameters import DATASET, FILES, NEB
from vasp_files import band_energies, format_incar, format_kpoints


def r2scan_inputs(band: Path, out: Path):
    dft, cfg = DATASET, NEB["r2scan"]
    dirs, energies = band_energies(band)
    inner = sorted(range(1, len(dirs) - 1), key=lambda i: energies[i], reverse=True)[: cfg["n_top_images"]]
    for i in [0, *sorted(inner), len(dirs) - 1]:
        geom = dirs[i] / ("CONTCAR" if 0 < i < len(dirs) - 1 else "POSCAR")
        d = out / dirs[i].name
        d.mkdir(parents=True, exist_ok=True)
        write(d / "POSCAR", read(geom), format="vasp", direct=True)
        incar = {**dft["common"], **dft["single_point"], **cfg["incar"]}
        (d / "INCAR").write_text(format_incar(incar, "r2SCAN//PBE single point"))
        (d / "KPOINTS").write_text(format_kpoints(dft["kpoints"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--path", required=True, choices=NEB["paths"])
    args = ap.parse_args(argv)
    root = FILES["neb"]
    r2scan_inputs(root / "pbe" / args.path / "stage2_cineb", root / "r2scan" / args.path)
    print(f"r2SCAN//PBE inputs written to {root / 'r2scan' / args.path}")


if __name__ == "__main__":
    main()
