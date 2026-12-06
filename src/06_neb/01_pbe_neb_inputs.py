"""VASP inputs for the PBE NEB -> CI-NEB of one pathway (VTST).

41-atom cell, fixed cell, IDPP-interpolated band with five intermediate images
and the DFT settings of the dataset. stage1_neb is an ordinary NEB; after it
converges, copy its image CONTCARs to stage2_cineb/NN/POSCAR (with the
endpoints) and run the climbing-image stage (LCLIMB), both to 0.02 eV/A.
Output: runs/06_neb/pbe/<path>/{stage1_neb, stage2_cineb}/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse

from ase.io import read, write
from ase.mep import NEB as Band

from parameters import DATASET, FILES, NEB
from vasp_files import format_incar, format_kpoints


def pbe_inputs(initial, final, out: Path):
    dft, neb = DATASET, NEB["pbe"]
    n = neb["n_images"]
    images = [read(initial)] + [read(initial) for _ in range(n)] + [read(final)]
    Band(images).interpolate(method="idpp", mic=True)
    for stage, climb in (("stage1_neb", False), ("stage2_cineb", True)):
        d = out / stage
        d.mkdir(parents=True, exist_ok=True)
        incar = {**dft["common"], **neb["incar"], "EDIFFG": -neb["fmax"], "IMAGES": n,
                 "LCLIMB": ".TRUE." if climb else ".FALSE."}
        (d / "INCAR").write_text(format_incar(incar, f"PBE {'CI-NEB' if climb else 'NEB'}"))
        (d / "KPOINTS").write_text(format_kpoints(dft["kpoints"]))
        if not climb:
            for i, atoms in enumerate(images):
                (d / f"{i:02d}").mkdir(exist_ok=True)
                write(d / f"{i:02d}" / "POSCAR", atoms, format="vasp", direct=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--path", required=True, choices=NEB["paths"])
    ap.add_argument("--initial", required=True)
    ap.add_argument("--final", required=True)
    args = ap.parse_args(argv)
    out = FILES["neb"] / "pbe" / args.path
    pbe_inputs(args.initial, args.final, out)
    print(f"PBE NEB inputs written to {out}")


if __name__ == "__main__":
    main()
