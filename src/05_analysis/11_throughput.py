"""Simulation throughput in ns/day.

    AIMD/VASP:    simulated time (steps x POTIM) / OUTCAR "Elapsed time"
    NEP/GPUMD:    simulated time / "Time used for this run" in gpumd.log
    MACE, SevenNet/LAMMPS:  "Performance: ... ns/day" in lammps.log
Throughput depends on the hardware and software used and is reported as
observed, not as a property of the potentials.

Usage:
    python src/05_analysis/11_throughput.py --label NEP/GPUMD --runs runs/04_md/production/nep_ft/T*K/run*
    python src/05_analysis/11_throughput.py --label AIMD/VASP --runs runs/02_dft_dataset/aimd/cfg_*
Output: runs/05_analysis/throughput.csv (one row per label, appended)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import csv
import re

import numpy as np

from parameters import MD


def vasp_ns_day(run):
    text = (run / "OUTCAR").read_text()
    seconds = float(re.search(r"Elapsed time \(sec\):\s*(\S+)", text).group(1))
    potim = float(re.search(r"POTIM\s*=\s*(\S+)", text).group(1))
    steps = len(re.findall(r"aborting loop", text))
    return steps * potim * 1e-6 / (seconds / 86400)


def gpumd_ns_day(run, length_ns):
    seconds = sum(float(m) for m in re.findall(r"Time used for this run = (\S+) second", (run / "gpumd.log").read_text()))
    return length_ns / (seconds / 86400)


def lammps_ns_day(run):
    return float(re.findall(r"Performance:\s*(\S+) ns/day", (run / "lammps.log").read_text())[-1])


def throughput(run, length_ns):
    run = Path(run)
    if (run / "lammps.log").exists():
        return lammps_ns_day(run)
    if (run / "gpumd.log").exists():
        return gpumd_ns_day(run, length_ns)
    return vasp_ns_day(run)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--length-ns", type=float, default=MD["length_ns"], help="simulated length of a GPUMD run")
    ap.add_argument("--out", default="runs/05_analysis/throughput.csv")
    args = ap.parse_args(argv)
    v = np.array([throughput(r, args.length_ns) for r in args.runs])
    row = dict(workflow=args.label, n_runs=len(v), ns_per_day_mean=v.mean(),
               ns_per_day_sd=v.std(ddof=1) if len(v) > 1 else 0.0)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"{args.label}: {row['ns_per_day_mean']:.2f} ns/day over {len(v)} runs")


if __name__ == "__main__":
    main()
