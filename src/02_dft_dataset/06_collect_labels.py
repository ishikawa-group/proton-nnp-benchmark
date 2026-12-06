"""Collect PBE energies, forces, stress and virial of the single points.

Input:  runs/02_dft_dataset/single_point/*/OUTCAR
Every OUTCAR must contain the VASP message "EDIFF is reached" (electronic
convergence); tasks without it are listed and no labels are written.
Output: runs/02_dft_dataset/dft_labels.extxyz (virial = -stress x volume)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse

from ase.io import read, write

from parameters import FILES


def electronically_converged(outcar: Path) -> bool:
    with open(outcar) as f:
        return any("EDIFF is reached" in line for line in f)


def collect_labels(sp_dir: Path, out: Path):
    outcars = sorted(sp_dir.glob("*/OUTCAR"))
    unconverged = [o.parent.name for o in outcars if not electronically_converged(o)]
    if unconverged:
        raise SystemExit(f"{len(unconverged)} of {len(outcars)} single points not converged: "
                         + ", ".join(unconverged))
    print(f"all {len(outcars)} single points electronically converged")
    frames = []
    for outcar in outcars:
        atoms = read(outcar, format="vasp-out", index=-1)
        e, f, s = atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress(voigt=False)
        atoms.calc = None
        atoms.info.update(energy=e, stress=s, virial=-s * atoms.get_volume(), task=outcar.parent.name)
        atoms.arrays["forces"] = f
        frames.append(atoms)
    write(out, frames, format="extxyz")
    return len(frames)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sp-dir", default="runs/02_dft_dataset/single_point")
    ap.add_argument("--out", default=str(FILES["dft_labels"]))
    args = ap.parse_args(argv)
    print(f"{collect_labels(Path(args.sp_dir), Path(args.out))} labelled structures -> {args.out}")


if __name__ == "__main__":
    main()
