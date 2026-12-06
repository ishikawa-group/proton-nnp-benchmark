"""VASP input writing and output reading shared by the DFT dataset, fine-tuning and NEB scripts.

POTCAR files are not written (licensed); DATASET["potcar"] in parameters.py
lists the PAW datasets to place in every task directory.
"""
from __future__ import annotations

from pathlib import Path

from ase.io import read, write


def format_incar(params: dict, comment: str = "") -> str:
    lines = [f"# {comment}"] if comment else []
    for k, v in params.items():
        if isinstance(v, float) and abs(v) < 1e-3:
            v = f"{v:.0E}".replace("E-0", "E-")
        lines.append(f"{k} = {v}")
    return "\n".join(lines) + "\n"


def format_kpoints(mesh) -> str:
    return "Gamma-centred mesh\n0\nGamma\n{} {} {}\n0 0 0\n".format(*mesh)


def write_task(task: Path, atoms, incar: dict, kpoints, comment=""):
    """One VASP task directory with POSCAR, INCAR and KPOINTS."""
    task.mkdir(parents=True, exist_ok=True)
    write(task / "POSCAR", atoms, format="vasp", direct=False, sort=False)
    (task / "INCAR").write_text(format_incar(incar, comment))
    (task / "KPOINTS").write_text(format_kpoints(kpoints))


def band_energies(band: Path):
    """Image directories 00, 01, ... of a NEB band and their final energies (eV)."""
    dirs = sorted(d for d in band.iterdir() if d.is_dir() and d.name.isdigit())
    energies = [read(d / "OUTCAR", format="vasp-out").get_potential_energy() for d in dirs]
    return dirs, energies
