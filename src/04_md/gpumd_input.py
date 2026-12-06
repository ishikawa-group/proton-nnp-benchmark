"""GPUMD input for NEP molecular dynamics.

FIRE pre-optimization, velocities at T, then NVT with a Nose-Hoover chain
(chain length 4, coupling 0.05 ps) or NVE. The proton MSD is computed by GPUMD
(multiple time origins, maximum lag 100 ps); proton positions are dumped every
50 fs and all atoms at the configured interval.
"""
from __future__ import annotations

import shutil
from pathlib import Path


def steps(fs: float, dt: float) -> int:
    return round(fs / dt)


def run_in(job, cfg) -> str:
    dt = job.timestep_fs
    out = cfg["output"]
    pre = cfg["preoptimization"]
    msd = cfg["gpumd_msd"]
    n_steps = round(job.length_ns * 1e6 / dt)
    if job.ensemble == "nvt":
        tau = steps(cfg["thermostat"]["coupling_ps"] * 1000, dt)   # in units of the time step
        ensemble = f"ensemble nvt_nhc {job.T} {job.T} {tau}"
    else:
        ensemble = "ensemble nve"
    return "\n".join([
        "potential nep.txt",
        f"minimize fire {pre['fmax']} {pre['max_steps']}",
        f"velocity {job.T}",
        f"time_step {dt}",
        ensemble,
        f"compute_msd {steps(msd['sample_fs'], dt)} {round(msd['max_lag_ps'] * 1000 / msd['sample_fs'])} group 0 4",
        f"dump_thermo {steps(out['thermo_fs'], dt)}",
        f"dump_position {steps(out['proton_positions_fs'], dt)} group 0 4",
        f"dump_exyz {steps(job.all_atoms_fs, dt)}",
        f"run {n_steps}",
    ]) + "\n"


def write_gpumd_inputs(job, d: Path, model_file: Path, cfg):
    if job.chain_length != 4:
        raise ValueError("GPUMD nvt_nhc uses a chain length of 4")
    shutil.copy(job.structure, d / "model.xyz")
    (d / "run.in").write_text(run_in(job, cfg))
    (d / "MODEL").write_text(str(model_file) + "\n")
    (d / "run.sh").write_text(
        "#!/bin/bash\nset -euo pipefail\ncd \"$(dirname \"$0\")\"\n"
        f"cp \"{model_file}\" nep.txt\n"
        "\"${GPUMD:-gpumd}\" > gpumd.log 2>&1\n")
