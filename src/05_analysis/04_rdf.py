"""O-H and Y-H radial distribution functions.

g_AB(r) is computed over all A-B pairs in the periodic cell (minimum image,
orthorhombic cell), without site pre-selection, and averaged over frames:
    g_AB(r) = V / (N_A N_B) * <n_AB(r, r+dr)> / (4 pi r^2 dr)

Inputs are all-atom trajectories: AIMD XDATCAR, GPUMD dump.xyz or LAMMPS
traj.lammpstrj. Several files (e.g. the three runs) are averaged.

Usage:
    python src/05_analysis/04_rdf.py --pair O H --traj runs/04_md/production/nep_ft/T700K/run*/dump.xyz \
        --out runs/05_analysis/rdf/nep_ft_T700K_OH.csv
    python src/05_analysis/04_rdf.py --pair Y H --traj runs/02_dft_dataset/aimd/cfg_*_700K/XDATCAR \
        --out runs/05_analysis/rdf/aimd_T700K_YH.csv
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse

import numpy as np

from parameters import ANALYSIS
from trajectory_io import read_frames


def rdf(frames, a, b, r_max, n_bins):
    edges = np.linspace(0.0, r_max, n_bins + 1)
    hist = np.zeros(n_bins)
    norm = 0.0
    for atoms in frames:
        sym = np.array(atoms.get_chemical_symbols())
        L = atoms.cell.lengths()
        pa, pb = atoms.positions[sym == a], atoms.positions[sym == b]
        d = pa[:, None, :] - pb[None, :, :]
        d -= L * np.round(d / L)
        r = np.linalg.norm(d, axis=2).ravel()
        r = r[r > 1e-8]
        hist += np.histogram(r, edges)[0]
        norm += len(pa) * len(pb) / atoms.get_volume()
    shell = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    return 0.5 * (edges[1:] + edges[:-1]), hist / (shell * norm)


def main(argv=None):
    cfg = ANALYSIS["rdf"]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", nargs=2, default=["O", "H"])
    ap.add_argument("--traj", nargs="+", required=True)
    ap.add_argument("--r-max", type=float, default=cfg["r_max"])
    ap.add_argument("--bins", type=int, default=cfg["bins"])
    ap.add_argument("--skip", type=int, default=0, help="initial frames to discard per file")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    frames = [f for path in args.traj for f in read_frames(path)[args.skip:]]
    r, g = rdf(frames, *args.pair, args.r_max, args.bins)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.out, np.column_stack([r, g]), delimiter=",", header="r_A,g", comments="")
    print(f"{args.pair[0]}-{args.pair[1]} RDF from {len(frames)} frames -> {args.out}")


if __name__ == "__main__":
    main()
