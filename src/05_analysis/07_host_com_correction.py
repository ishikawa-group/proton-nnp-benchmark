"""Effect of overall translation on the proton diffusion coefficient.

Net momentum is removed only at initialization. For each all-atom trajectory
the positions are unwrapped (minimum image), the mass-weighted displacement of
the non-hydrogen host is subtracted from the proton positions, and D is
recomputed with the same MSD analysis and fit as in 02_msd_diffusion.py.
Reported: D before and after the correction and the relative change.

Input:  runs/04_md/production/<case>_ft/T1000K/run*/{dump.xyz | traj.lammpstrj}  (all atoms, 50 fs)
Output: runs/05_analysis/host_com/host_com_correction.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import csv

import numpy as np
from diffusion import fit_diffusion, msd_fft

from parameters import ANALYSIS, MD
from trajectory_io import minimum_image_unwrap, read_frames


def all_atom_file(run_dir):
    for name in ("dump.xyz", "traj.lammpstrj"):
        if (Path(run_dir) / name).exists():
            return Path(run_dir) / name
    raise FileNotFoundError(f"no all-atom trajectory in {run_dir}")


def proton_positions(frames, remove_host_com):
    sym = np.array(frames[0].get_chemical_symbols())
    pos = minimum_image_unwrap(np.array([a.positions for a in frames]), frames[0].cell.lengths())
    h = pos[:, sym == "H"]
    if remove_host_com:
        m = frames[0].get_masses()[sym != "H"]
        com = (pos[:, sym != "H"] * m[None, :, None]).sum(axis=1) / m.sum()
        h = h - (com - com[0])[:, None, :]
    return h


def main(argv=None):
    cfg = ANALYSIS["msd"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--md-root", default="runs/04_md/production")
    ap.add_argument("--cases", nargs="+", default=["nep_ft", "mace_ft", "sevennet_ft"])
    ap.add_argument("--temperature", type=int, default=ANALYSIS["local_descriptors"]["temperature"])
    ap.add_argument("--dt-ps", type=float, default=MD["output"]["all_atoms_fs_descriptors"] / 1000,
                    help="time between all-atom frames")
    ap.add_argument("--max-lag-ps", type=float, default=cfg["max_lag_ps"])
    ap.add_argument("--out", default="runs/05_analysis/host_com")
    args = ap.parse_args(argv)

    max_lag = int(round(args.max_lag_ps / args.dt_ps))
    t = np.arange(max_lag + 1) * args.dt_ps
    lo = cfg["fit_start_fraction"] * args.max_lag_ps
    rows = []
    for case in args.cases:
        for run_dir in sorted(Path(args.md_root, case, f"T{args.temperature}K").glob("run*")):
            frames = read_frames(all_atom_file(run_dir))
            D0, D1 = (fit_diffusion(t, msd_fft(proton_positions(frames, c), max_lag), lo, args.max_lag_ps)[0]
                      for c in (False, True))
            rows.append(dict(case=case, run=run_dir.name, D_cm2_s=D0, D_host_com_cm2_s=D1,
                             relative_change_percent=100 * (D1 - D0) / D0))
            print(f"{case} {run_dir.name}: relative change {rows[-1]['relative_change_percent']:+.4f}%")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "host_com_correction.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
