"""Energy, temperature and electronic-convergence records of VASP AIMD runs.

From OSZICAR (one line per MD step):
    physical energy  F + EK,   extended energy  E (includes the thermostat),   T.
For each run and analysis interval (full record, and from 2 ps to the end) the
sample SD of both energies, the fitted slope of the extended energy (eV/ps)
and its fitted change b (t_last - t_first) are computed without detrending;
the mean temperature is given for each interval and for the windows in
ANALYSIS["aimd_records"] that the record covers.
Unconverged steps: MD steps whose electronic loop has no "EDIFF is reached"
termination message in OUTCAR.

Usage:
    python src/05_analysis/09_aimd_energy_records.py --label aimd_1000K \
        --runs runs/02_dft_dataset/aimd/cfg_*_1000K
    python src/05_analysis/09_aimd_energy_records.py --label control_A --equilibration-ps 0 \
        --runs runs/02_dft_dataset/aimd_control/A/cfg_*
Output: runs/05_analysis/aimd_records/<label>_{runs,summary}.csv, <label>_traces.npz
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import csv
import re

import numpy as np

from parameters import ANALYSIS

MD_LINE = re.compile(r"^\s*(\d+)\s+T=\s*(\S+)\s+E=\s*(\S+)\s+F=\s*(\S+)\s+E0=\s*(\S+)\s+EK=\s*(\S+)")


def read_oszicar(path):
    """Columns: step, T, E (extended), F, E0, EK."""
    return np.array([[float(x) for x in m.groups()] for line in open(path) if (m := MD_LINE.match(line))])


def read_potim(run_dir):
    for line in open(Path(run_dir) / "INCAR"):
        key, _, value = line.partition("=")
        if key.strip() == "POTIM":
            return float(value.split()[0])
    raise ValueError(f"POTIM not set in {run_dir}/INCAR")


def unconverged_steps(outcar, n_steps):
    converged = sum("EDIFF is reached" in line for line in open(outcar))
    return n_steps - converged


def interval_metrics(t, E_phys, E_ext, T):
    b = np.polyfit(t, E_ext, 1)[0]
    return dict(mean_T_K=T.mean(), physical_sd_eV=E_phys.std(ddof=1), extended_sd_eV=E_ext.std(ddof=1),
                extended_slope_eV_ps=b, extended_fitted_change_eV=b * (t[-1] - t[0]))


def main(argv=None):
    cfg = ANALYSIS["aimd_records"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="VASP MD directories (OSZICAR, OUTCAR, INCAR)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--equilibration-ps", type=float, default=cfg["equilibration_ps"],
                    help="start of the restricted interval; 0 analyses the full record only")
    ap.add_argument("--out", default="runs/05_analysis/aimd_records")
    args = ap.parse_args(argv)

    rows, traces = [], {}
    for run in map(Path, args.runs):
        d = read_oszicar(run / "OSZICAR")
        t = d[:, 0] * read_potim(run) / 1000
        T, E_ext, E_phys = d[:, 1], d[:, 2], d[:, 3] + d[:, 5]
        traces[run.name] = np.column_stack([t, E_phys, E_ext, T])
        intervals = {"full": t >= 0}
        if args.equilibration_ps > 0:
            intervals[f"{args.equilibration_ps:g}-end"] = t >= args.equilibration_ps
        row = dict(run=run.name, steps=len(t), unconverged_steps=unconverged_steps(run / "OUTCAR", len(t)))
        for name, sel in intervals.items():
            row.update({f"{name}_{k}": v for k, v in interval_metrics(t[sel], E_phys[sel], E_ext[sel], T[sel]).items()})
        for a, b in cfg["windows_ps"]:
            sel = (t >= a) & (t <= b)
            if t[-1] >= b:
                row[f"mean_T_{a:g}-{b:g}ps"] = T[sel].mean()
        rows.append(row)

    keys = [k for k in rows[0] if k != "run"]
    summary = [dict(metric=k, mean=np.mean([r[k] for r in rows]),
                    sd=np.std([r[k] for r in rows], ddof=1) if len(rows) > 1 else 0.0,
                    total=np.sum([r[k] for r in rows])) for k in keys]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in ((f"{args.label}_runs.csv", rows), (f"{args.label}_summary.csv", summary)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    np.savez(out / f"{args.label}_traces.npz", **traces)   # columns: t_ps, E_phys, E_ext, T
    u = sum(r["unconverged_steps"] for r in rows)
    print(f"{args.label}: {u} / {sum(r['steps'] for r in rows)} steps without electronic convergence")


if __name__ == "__main__":
    main()
