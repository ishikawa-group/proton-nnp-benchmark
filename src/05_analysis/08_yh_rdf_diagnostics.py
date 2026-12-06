"""Y-H RDF peak characteristics, running coordination and AIMD window sensitivity.

From the Y-H RDF files written by 04_rdf.py:
    peak position and height of the principal peak, and its full width at half
    the peak height (no background subtraction);
    N_YH(r_c) = 4 pi rho_H int_0^rc r^2 g_YH(r) dr  (trapezoidal rule).
From the AIMD trajectories (default 700 K): mean number of H within 3.0 A of
each Y, averaged over Y atoms and frames, for the first and last 5 ps.

Usage:
    python src/05_analysis/08_yh_rdf_diagnostics.py \
        --rdf runs/05_analysis/rdf/{aimd,nep_ft,mace_ft,sevennet_ft}_T700K_YH.csv \
        --rho-h 0.00169 --rc 3.0 \
        --aimd runs/02_dft_dataset/aimd/cfg_*_700K/XDATCAR
Output: runs/05_analysis/yh_rdf/{yh_peaks.csv, yh_occupancy.csv}
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import csv

import numpy as np

from parameters import ANALYSIS, DATASET
from trajectory_io import read_frames


def peak_metrics(r, g):
    """Position, height and full width at half height of the highest peak."""
    i = int(np.argmax(g))
    half = g[i] / 2
    lo = i
    while lo > 0 and g[lo] > half:
        lo -= 1
    hi = i
    while hi < len(g) - 1 and g[hi] > half:
        hi += 1
    r_lo = np.interp(half, [g[lo], g[lo + 1]], [r[lo], r[lo + 1]])
    r_hi = np.interp(half, [g[hi], g[hi - 1]], [r[hi], r[hi - 1]])
    return r[i], g[i], r_hi - r_lo


def running_coordination(r, g, rho, rc):
    sel = r <= rc
    y, x = r[sel] ** 2 * g[sel], r[sel]
    return 4 * np.pi * rho * np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x))


def h_occupancy(atoms, cutoff):
    """Mean number of H within cutoff of each Y (minimum image)."""
    sym = np.array(atoms.get_chemical_symbols())
    L = atoms.cell.lengths()
    d = atoms.positions[sym == "Y"][:, None] - atoms.positions[sym == "H"][None]
    d -= L * np.round(d / L)
    return (np.linalg.norm(d, axis=2) < cutoff).sum(axis=1).mean()


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    occ = ANALYSIS["yh_occupancy"]
    dt_default = DATASET["aimd"]["save_every_fs"] / 1000
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rdf", nargs="*", default=[], help="Y-H RDF csv files (r_A,g)")
    ap.add_argument("--rho-h", type=float, help="H number density (1/A^3) for N_YH")
    ap.add_argument("--rc", type=float, default=occ["cutoff"])
    ap.add_argument("--aimd", nargs="*", default=[], help="AIMD trajectories (XDATCAR)")
    ap.add_argument("--dt-ps", type=float, default=dt_default, help="time between AIMD frames")
    ap.add_argument("--cutoff", type=float, default=occ["cutoff"])
    ap.add_argument("--out", default="runs/05_analysis/yh_rdf")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.rdf:
        rows = []
        for p in args.rdf:
            r, g = np.loadtxt(p, delimiter=",", skiprows=1, unpack=True)
            pos, height, fwhm = peak_metrics(r, g)
            row = dict(curve=Path(p).stem, peak_position_A=pos, peak_height=height, fwhm_A=fwhm)
            if args.rho_h:
                row[f"N_YH_{args.rc:g}A"] = running_coordination(r, g, args.rho_h, args.rc)
            rows.append(row)
        write_csv(out / "yh_peaks.csv", rows)

    if args.aimd:
        rows = []
        for p in args.aimd:
            frames = read_frames(p)
            t = np.arange(len(frames)) * args.dt_ps
            row = dict(traj=p)
            for a, b in occ["windows_ps"]:
                row[f"{a:g}-{b:g}ps"] = np.mean([h_occupancy(f, args.cutoff) for f, ti in zip(frames, t)
                                                 if a <= ti <= b])
            rows.append(row)
        write_csv(out / "yh_occupancy.csv", rows)
    print(f"results in {out}")


if __name__ == "__main__":
    main()
