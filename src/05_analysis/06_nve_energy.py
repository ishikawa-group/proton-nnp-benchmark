"""NVE total-energy statistics.

For each record E(t) = K(t) + U(t) of the whole 328-atom cell (no detrending):
    s_E  = sample SD of E,   R_E = max E - min E,
    E(t) = a + b t  ->  dE_fit = b (t_last - t_first).
Each NVE run directory is analysed over the full record and over the initial
window (ANALYSIS["nve"]["short_window_ps"]); each group (length, time step,
model) is summarized as the mean and sample SD of its three runs.

Reads GPUMD thermo.out (E = K + U) or the LAMMPS log (TotEng).
Input:  runs/04_md/nve/<length>ns_dt<dt>fs_<case>/T1000K/run*/
Output: runs/05_analysis/nve/{nve_runs.csv, nve_summary.csv, nve_traces.npz}
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import csv
from collections import defaultdict

import numpy as np

from parameters import ANALYSIS, MD


def read_energy(run_dir):
    """Total energy (eV) at each thermo record."""
    run_dir = Path(run_dir)
    if (run_dir / "thermo.out").exists():
        d = np.loadtxt(run_dir / "thermo.out")
        return d[:, 1] + d[:, 2]
    rows, cols, active = [], None, False
    for line in open(run_dir / "lammps.log"):
        parts = line.split()
        if parts[:1] == ["Step"]:                      # header of a thermo block
            cols, rows, active = parts, [], True
        elif parts[:1] == ["Loop"]:                    # end of the block
            active = False
        elif active and len(parts) == len(cols):
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                pass
    return np.array(rows)[:, cols.index("TotEng")]


def energy_metrics(t, E):
    """Sample SD, peak-to-peak range and fitted change of an undetrended energy record."""
    b = np.polyfit(t, E, 1)[0]
    return dict(sd_eV=E.std(ddof=1), range_eV=np.ptp(E), fitted_change_eV=b * (t[-1] - t[0]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--md-root", default="runs/04_md/nve")
    ap.add_argument("--record-ps", type=float, default=MD["output"]["thermo_fs"] / 1000,
                    help="time between energy records")
    ap.add_argument("--short-window-ps", type=float, default=ANALYSIS["nve"]["short_window_ps"])
    ap.add_argument("--out", default="runs/05_analysis/nve")
    args = ap.parse_args(argv)

    runs, traces, groups = [], {}, defaultdict(list)
    for run in sorted(Path(args.md_root).glob("*/T*K/run*")):
        group = run.parts[-3]                             # e.g. 1ns_dt0.5fs_nep_ft
        E = read_energy(run)
        t = np.arange(len(E)) * args.record_ps
        traces[f"{group}/{run.name}"] = np.column_stack([t, E])
        for window, sel in (("full", slice(None)), ("initial", t <= args.short_window_ps)):
            row = dict(group=group, run=run.name, window=window, **energy_metrics(t[sel], E[sel]))
            runs.append(row)
            groups[(group, window)].append(row)

    summary = []
    for (group, window), rows in sorted(groups.items()):
        s = dict(group=group, window=window, n=len(rows))
        for key in ("sd_eV", "range_eV", "fitted_change_eV"):
            v = np.array([r[key] for r in rows])
            s[f"{key}_mean"], s[f"{key}_sd"] = v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0
        s["range_meV_atom_mean"] = 1e3 * s["range_eV_mean"] / MD["n_atoms"]
        summary.append(s)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("nve_runs.csv", runs), ("nve_summary.csv", summary)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    np.savez(out / "nve_traces.npz", **traces)
    for s in summary:
        print(f"{s['group']:28s} {s['window']:8s} SD {s['sd_eV_mean']:.3f} range {s['range_eV_mean']:.3f} "
              f"fit {s['fitted_change_eV_mean']:+.3f} eV")


if __name__ == "__main__":
    main()
