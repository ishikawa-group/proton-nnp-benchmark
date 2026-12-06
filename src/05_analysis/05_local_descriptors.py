"""Local proton-dynamics descriptors at 1000 K.

Per frame and proton (minimum image, all-atom frames):
  * nearest and second-nearest O-H distances d1 <= d2;
    mean O-H = <d1>; proton-transfer coordinate = <d2 - d1>;
  * Y-associated when the nearest Y is closer than 3.0 A; the associated
    fraction is averaged over protons and frames;
  * O-H bond switching: a change of the nearest (donor) oxygen counts as a
    switch only when the new donor is kept for at least `--persist-ps`
    (persistent switching); the rate is switches per ps per proton.
Values are reported per trajectory and as mean +- SD over trajectories. The
per-frame transfer coordinates and nearest Y-H distances are also saved for
the distribution plots. `--window-ps a b` restricts the analysis to
a time window (AIMD window comparison).

Usage:
    python src/05_analysis/05_local_descriptors.py --label nep_ft --dt-ps 0.05 \
        --traj runs/04_md/production/nep_ft/T1000K/run*/dump.xyz
    python src/05_analysis/05_local_descriptors.py --label aimd --dt-ps 0.005 \
        --traj runs/02_dft_dataset/aimd/cfg_*_1000K/XDATCAR
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import csv

import numpy as np

from parameters import ANALYSIS
from trajectory_io import read_frames


def per_frame(atoms, y_cut):
    sym = np.array(atoms.get_chemical_symbols())
    L = atoms.cell.lengths()
    H, O, Y = (atoms.positions[sym == s] for s in ("H", "O", "Y"))

    def dist(p, q):
        d = p[:, None, :] - q[None, :, :]
        d -= L * np.round(d / L)
        return np.linalg.norm(d, axis=2)

    dOH = dist(H, O)
    order = np.argsort(dOH, axis=1)
    d1 = np.take_along_axis(dOH, order[:, :1], 1)[:, 0]
    d2 = np.take_along_axis(dOH, order[:, 1:2], 1)[:, 0]
    dY = dist(H, Y).min(axis=1)
    return order[:, 0], d1, d2, dY


def persistent_switches(donor, min_frames):
    """Count donor changes in a (frames,) series that persist for >= min_frames."""
    n, current, i = 0, donor[0], 1
    while i < len(donor):
        if donor[i] != current:
            j = i
            while j < len(donor) and donor[j] == donor[i]:
                j += 1
            if j - i >= min_frames:
                n += 1
                current = donor[i]
            i = j
        else:
            i += 1
    return n


def analyse(frames, dt_ps, persist_ps, y_cut):
    donor, d1, d2, dY = map(np.array, zip(*(per_frame(a, y_cut) for a in frames)))
    yassoc = dY < y_cut
    min_frames = max(1, int(round(persist_ps / dt_ps)))
    n_switch = sum(persistent_switches(donor[:, k], min_frames) for k in range(donor.shape[1]))
    duration = (len(frames) - 1) * dt_ps
    summary = dict(switch_rate_per_ps=n_switch / (duration * donor.shape[1]),
                   y_associated_fraction=yassoc.mean(),
                   mean_OH_A=d1.mean(),
                   mean_YH_A=dY.mean(),
                   transfer_coordinate_A=(d2 - d1).mean())
    return summary, (d2 - d1).ravel(), dY.ravel()


def main(argv=None):
    cfg = ANALYSIS["local_descriptors"]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--traj", nargs="+", required=True)
    ap.add_argument("--dt-ps", type=float, required=True, help="time between frames")
    ap.add_argument("--persist-ps", type=float, default=cfg["persist_ps"])
    ap.add_argument("--y-cut", type=float, default=cfg["y_cutoff"])
    ap.add_argument("--window-ps", type=float, nargs=2, metavar=("START", "END"))
    ap.add_argument("--out", default="runs/05_analysis/local")
    args = ap.parse_args(argv)

    rows, transfer, yh = [], [], []
    for p in args.traj:
        frames = read_frames(p)
        if args.window_ps:
            t = np.arange(len(frames)) * args.dt_ps
            frames = [f for f, ti in zip(frames, t) if args.window_ps[0] <= ti <= args.window_ps[1]]
        summary, q, d = analyse(frames, args.dt_ps, args.persist_ps, args.y_cut)
        rows.append(dict(label=args.label, traj=p, **summary))
        transfer.append(q)
        yh.append(d)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{args.label}_distributions.npz", transfer_coordinate=np.concatenate(transfer),
             nearest_YH=np.concatenate(yh))
    with open(out / f"{args.label}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for key in ("switch_rate_per_ps", "y_associated_fraction", "mean_OH_A", "mean_YH_A", "transfer_coordinate_A"):
        v = np.array([r[key] for r in rows])
        print(f"{args.label} {key}: {v.mean():.3f} +- {v.std(ddof=1) if len(v) > 1 else 0:.3f}")


if __name__ == "__main__":
    main()
