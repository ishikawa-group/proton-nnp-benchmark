"""VASP inputs for the controlled electronic-accuracy and time-step comparison.

Four 2 ps NVT restarts at 1000 K per condition, all started from the same
states (the CONTCAR of the 1000 K AIMD trajectories, copied verbatim so that
positions and velocities are identical across conditions):
    A  POTIM 0.5 fs,  EDIFF 1e-5, NELM 40   (production settings)
    B  POTIM 0.5 fs,  EDIFF 1e-7, NELM 120
    C  POTIM 0.25 fs, EDIFF 1e-7, NELM 120
Input:  runs/02_dft_dataset/aimd/cfg_*_1000K/CONTCAR
Output: runs/02_dft_dataset/aimd_control/<A|B|C>/cfg_00x/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import shutil

from parameters import DATASET
from vasp_files import format_incar, format_kpoints


def control_incar(cond):
    a, c = DATASET["aimd"], DATASET["aimd_control"]
    T, potim = c["temperature"], c["conditions"][cond]["POTIM"]
    return {**a["incar"], **c["conditions"][cond], "TEBEG": T, "TEEND": T,
            "NSW": round(c["length_ps"] * 1000 / potim), "NBLOCK": round(a["save_every_fs"] / potim)}


def main(argv=None):
    c = DATASET["aimd_control"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aimd-dir", default="runs/02_dft_dataset/aimd")
    ap.add_argument("--out", default="runs/02_dft_dataset/aimd_control")
    args = ap.parse_args(argv)
    starts = sorted(Path(args.aimd_dir).glob(f"cfg_*_{c['temperature']}K/CONTCAR"))
    for cond in c["conditions"]:
        for contcar in starts:
            task = Path(args.out) / cond / contcar.parent.name.rsplit("_", 1)[0]
            task.mkdir(parents=True, exist_ok=True)
            shutil.copy(contcar, task / "POSCAR")
            (task / "INCAR").write_text(format_incar(control_incar(cond), f"AIMD control {cond}"))
            (task / "KPOINTS").write_text(format_kpoints(DATASET["aimd"]["kpoints"]))
    print(f"{len(starts)} starting states x {len(c['conditions'])} conditions written to {args.out}")


if __name__ == "__main__":
    main()
