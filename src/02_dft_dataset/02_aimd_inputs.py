"""VASP inputs for NVT AIMD of the relaxed cells at 550-1150 K.

Nose-Hoover thermostat, 0.5 fs, 10 ps, Gamma point; a frame every 5 fs gives
4 cells x 5 temperatures x 2000 frames = 40000 candidate structures.
Input:  runs/02_dft_dataset/relax/cfg_*/CONTCAR
Output: runs/02_dft_dataset/aimd/cfg_00x_<T>K/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse

from ase.io import read

from parameters import DATASET
from vasp_files import write_task


def aimd_incar(T):
    a = DATASET["aimd"]
    return {**a["incar"], "TEBEG": T, "TEEND": T, "POTIM": a["timestep_fs"],
            "NSW": round(a["length_ps"] * 1000 / a["timestep_fs"]),
            "NBLOCK": round(a["save_every_fs"] / a["timestep_fs"])}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--relax-dir", default="runs/02_dft_dataset/relax")
    ap.add_argument("--out", default="runs/02_dft_dataset/aimd")
    args = ap.parse_args(argv)
    for contcar in sorted(Path(args.relax_dir).glob("cfg_*/CONTCAR")):
        for T in DATASET["aimd"]["temperatures"]:
            write_task(Path(args.out) / f"{contcar.parent.name}_{T}K", read(contcar), aimd_incar(T),
                       DATASET["aimd"]["kpoints"], f"NVT Nose-Hoover AIMD at {T} K")
    print(f"AIMD inputs written to {args.out}")


if __name__ == "__main__":
    main()
