"""LAMMPS input for MACE and SevenNet (and NEP in the engine control).

FIRE pre-optimization, velocities at T with zero net momentum, then NVT with a
Nose-Hoover chain (chain length 3, damping 0.05 ps) or NVE. Unwrapped proton
positions are dumped every 50 fs for the MSD and all atoms for the RDFs.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from ase.io import read

from trajectory_io import write_lammps_data

TEMPLATES = Path(__file__).resolve().parent / "templates"
EXE = {"mace": "LMP_MACE", "sevennet": "LMP_SEVENNET", "nep": "LMP_NEP"}   # environment variables, default `lmp`


def variables(job, cfg, model_file):
    dt = job.timestep_fs
    out = cfg["output"]
    pre = cfg["preoptimization"]
    return {
        "pair": f"pair_{job.model}.lmp", "model": str(model_file), "T": job.T,
        "seed": job.seed, "dt": dt / 1000.0, "steps": round(job.length_ns * 1e6 / dt),
        "ensemble": job.ensemble, "tchain": job.chain_length,
        "tdamp": cfg["thermostat"]["coupling_ps"],
        "fmax": pre["fmax"], "maxiter": pre["max_steps"],
        "every50fs": round(out["proton_positions_fs"] / dt),
        "everythermo": round(out["thermo_fs"] / dt),
        "everyfull": round(job.all_atoms_fs / dt),
    }


def write_lammps_inputs(job, d: Path, model_file: Path, cfg):
    write_lammps_data(read(job.structure), d / "structure.data")
    for name in ("in.lammps", f"pair_{job.model}.lmp"):
        shutil.copy(TEMPLATES / name, d / name)
    var = " ".join(f"-var {k} {v}" for k, v in variables(job, cfg, model_file).items())
    accel = "-k on g 1 -sf kk -pk kokkos neigh half newton on " if job.model == "mace" else ""
    exe = EXE[job.model]
    (d / "run.sh").write_text(
        "#!/bin/bash\nset -euo pipefail\ncd \"$(dirname \"$0\")\"\n"
        f"\"${{{exe}:-lmp}}\" {accel}-in in.lammps {var} -log lammps.log > lammps.out\n")
