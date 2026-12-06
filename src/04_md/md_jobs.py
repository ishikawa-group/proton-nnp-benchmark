"""Every MD run of the paper and its input directory.

Run sets (MD["controls"] in parameters.py):
  production       3 NNPs x {pt, ft} x 4 temperatures x 3 runs = 72 NVT trajectories
  nve              fine-tuned NNPs, 1000 K, 50 ps and 1 ns, 0.5 and 0.25 fs, 3 runs
  timestep         fine-tuned production repeated with a 0.25 fs time step
  alt_arrangement  fine-tuned NEP, alternative Y/H cell, 1000 K
  engine           fine-tuned NEP in LAMMPS, 1000 K, chain length 4
  training_seeds   the two additional fine-tuning seeds per NNP, 4 temperatures x 3 runs

Layout: runs/04_md/<set>/<case>/T<T>K/run<n>/; NVE: runs/04_md/nve/<length>ns_dt<dt>fs_<case>/T1000K/run<n>/
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from gpumd_input import write_gpumd_inputs
from lammps_input import write_lammps_inputs
from parameters import MD, MD_MODELS


@dataclass
class Job:
    set: str
    case: str                 # e.g. mace_ft
    T: int
    run: int
    engine: str               # gpumd | lammps
    ensemble: str = "nvt"
    timestep_fs: float = 0.5
    length_ns: float = 1.0
    structure: str = ""
    chain_length: int = 3
    all_atoms_fs: float = 500.0

    @property
    def model(self):
        return self.case.split("_")[0]

    @property
    def directory(self) -> Path:
        tag = f"{self.length_ns:g}ns_dt{self.timestep_fs:g}fs_" if self.set == "nve" else ""
        return Path("runs/04_md") / self.set / f"{tag}{self.case}" / f"T{self.T}K" / f"run{self.run}"

    @property
    def seed(self) -> int:
        return 1000 * self.run + self.T + {"production": 0, "nve": 7, "timestep": 13,
                                           "alt_arrangement": 17, "engine": 19, "training_seeds": 23}[self.set]


def jobs(cfg=None):
    cfg = cfg or MD
    out = []
    engine = cfg["engines"]
    chain = cfg["thermostat"]["chain_length"]
    out_cfg = cfg["output"]
    base = dict(timestep_fs=cfg["timestep_fs"], length_ns=cfg["length_ns"], structure=cfg["structure"])

    def job(set_, case, T, r, **kw):
        eng = kw.pop("engine", engine[case.split("_")[0]])
        params = {**base, "chain_length": chain[eng], **kw}
        return Job(set_, case, T, r, eng, **params)

    for state in ("pt", "ft"):
        for model in ("nep", "mace", "sevennet"):
            for T in cfg["temperatures"]:
                fine = state == "ft" and T == cfg["controls"]["nve"]["temperature"]
                for r in range(1, cfg["n_runs"] + 1):
                    out.append(job("production", f"{model}_{state}", T, r,
                                   all_atoms_fs=out_cfg["all_atoms_fs_descriptors"] if fine else out_cfg["all_atoms_fs"]))
    c = cfg["controls"]
    for length in c["nve"]["lengths_ns"]:
        for dt in c["nve"]["timesteps_fs"]:         # the seed (initial velocities) does not depend on dt
            for case in c["nve"]["models"]:
                for r in range(1, cfg["n_runs"] + 1):
                    out.append(job("nve", case, c["nve"]["temperature"], r, ensemble="nve",
                                   length_ns=length, timestep_fs=dt))
    for case in c["timestep"]["models"]:
        for T in cfg["temperatures"]:
            for r in range(1, cfg["n_runs"] + 1):
                out.append(job("timestep", case, T, r, timestep_fs=c["timestep"]["timestep_fs"]))
    for case in c["alt_arrangement"]["models"]:
        for r in range(1, cfg["n_runs"] + 1):
            out.append(job("alt_arrangement", case, c["alt_arrangement"]["temperature"], r,
                           structure=c["alt_arrangement"]["structure"]))
    for case in c["engine"]["models"]:
        for r in range(1, cfg["n_runs"] + 1):
            out.append(job("engine", case, c["engine"]["temperature"], r, engine=c["engine"]["engine"],
                           chain_length=c["engine"]["chain_length"]))
    for case in c["training_seeds"]["models"]:
        for T in cfg["temperatures"]:
            for r in range(1, cfg["n_runs"] + 1):
                out.append(job("training_seeds", case, T, r, all_atoms_fs=out_cfg["all_atoms_fs"]))
    return out


def prepare(job: Job, cfg=None):
    cfg = cfg or MD
    d = job.directory
    d.mkdir(parents=True, exist_ok=True)
    model_file = Path(MD_MODELS[job.case]).resolve()
    if job.engine == "gpumd":
        write_gpumd_inputs(job, d, model_file, cfg)
    else:
        write_lammps_inputs(job, d, model_file, cfg)
    return d
