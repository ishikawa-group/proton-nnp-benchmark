"""Proton MSD, diffusion coefficients and diffusion exponents.

For each trajectory r the proton MSD is averaged over all protons and time
origins (multiple-time-origin average) up to a maximum lag (default 100 ps).
The late-time part of the curve is fitted linearly, MSD_r = a_r t + b_r, and
D_r = a_r / 6 (Einstein relation); with MSD in A^2 and t in ps, D is
multiplied by 1e-4 to give cm^2/s. The reported D is the mean of the three
trajectory values with the sample SD (ddof = 1).
The diffusion exponent is alpha(t) = d ln MSD / d ln t.

For NEP the GPUMD MSD output (msd.out, multiple time origins, 100 ps) is used
when it exists and the maximum lag is 100 ps; otherwise the MSD is computed
from the dumped proton positions (LAMMPS, and the 300/500 ps lag analysis).

Usage:
    python src/05_analysis/02_msd_diffusion.py                                   # 100 ps, all production runs
    python src/05_analysis/02_msd_diffusion.py --temps 700 --cases nep_ft mace_ft sevennet_ft --max-lag-ps 300
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import csv

import numpy as np
from diffusion import diffusion_exponent, fit_diffusion, msd_fft

from parameters import ANALYSIS, MD
from trajectory_io import read_proton_positions


def read_gpumd_msd(path):
    data = np.loadtxt(path)
    return data[:, 0], data[:, 1:4].sum(axis=1)


def proton_msd(run_dir, max_lag_ps, source, frame_ps=0.05):
    native = Path(run_dir) / "msd.out"
    if source == "native" or (source == "auto" and native.exists() and abs(max_lag_ps - 100) < 1e-9):
        return read_gpumd_msd(native)
    pos = read_proton_positions(run_dir)
    max_lag = int(round(max_lag_ps / frame_ps))
    msd = msd_fft(pos, max_lag)
    return np.arange(max_lag + 1) * frame_ps, msd


def main(argv=None):
    cfg = ANALYSIS["msd"]
    md = MD
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--md-root", default="runs/04_md/production")
    ap.add_argument("--cases", nargs="+", default=[f"{m}_{s}" for m in ("nep", "mace", "sevennet") for s in ("pt", "ft")])
    ap.add_argument("--temps", nargs="+", type=int, default=md["temperatures"])
    ap.add_argument("--max-lag-ps", type=float, default=cfg["max_lag_ps"])
    ap.add_argument("--fit-start-frac", type=float, default=cfg["fit_start_fraction"],
                    help="start of the late-time fit window as a fraction of the maximum lag")
    ap.add_argument("--source", choices=["auto", "native", "positions"], default="auto")
    ap.add_argument("--out", default=None, help="default: runs/05_analysis/lag<max lag>")
    args = ap.parse_args(argv)

    out = Path(args.out or f"runs/05_analysis/lag{args.max_lag_ps:g}")
    out.mkdir(parents=True, exist_ok=True)
    fit_start = args.fit_start_frac * args.max_lag_ps
    runs, summary = [], []
    for case in args.cases:
        for T in args.temps:
            curves, Ds = [], []
            for run_dir in sorted(Path(args.md_root, case, f"T{T}K").glob("run*")):
                t, msd = proton_msd(run_dir, args.max_lag_ps, args.source, cfg["frame_ps"])
                D, a, b = fit_diffusion(t, msd, fit_start, args.max_lag_ps)
                ta, alpha = diffusion_exponent(t, msd)
                Ds.append(D)
                curves.append(msd)
                runs.append(dict(case=case, T=T, run=run_dir.name, D_cm2_s=D, slope_A2_ps=a,
                                 intercept_A2=b, alpha_end=alpha[-1]))
            if not Ds:
                continue
            curves = np.array(curves)
            ta, alpha = zip(*(diffusion_exponent(t, c) for c in curves))
            np.savez(out / f"{case}_T{T}K.npz", t=t, msd=curves, t_alpha=ta[0], alpha=np.array(alpha))
            summary.append(dict(case=case, T=T, n=len(Ds), D_mean=np.mean(Ds),
                                D_sd=np.std(Ds, ddof=1) if len(Ds) > 1 else 0.0))

    for name, rows in (("diffusion_runs.csv", runs), ("diffusion_summary.csv", summary)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"fit window {fit_start:g}-{args.max_lag_ps:g} ps; results in {out}")


if __name__ == "__main__":
    main()
