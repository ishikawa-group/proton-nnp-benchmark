"""SI figure: local proton-dynamics descriptors at 1000 K for AIMD and the fine-tuned NNPs.

(a) KDE of the proton-transfer coordinate d2 - d1, (b) persistent O-H switching rate,
(c) KDE of the nearest Y-H distance, (d) Y-associated fraction; bars: mean, error
bars: +-1 SD over trajectories.
Input: runs/05_analysis/local/<label>.csv and <label>_distributions.npz
(python src/05_analysis/05_local_descriptors.py, labels aimd, nep_ft, mace_ft, sevennet_ft).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import csv

import numpy as np
from scipy.stats import gaussian_kde

from constants import LABELS
from plot_style import COLORS, panel_label, plt

SERIES = [("aimd", "AIMD", COLORS["aimd"])] + [(f"{m}_ft", LABELS[m], COLORS[m]) for m in ("nep", "mace", "sevennet")]


def kde(ax, data, grid, color, label):
    sample = data if len(data) <= 200000 else np.random.default_rng(0).choice(data, 200000, replace=False)
    ax.plot(grid, gaussian_kde(sample)(grid), lw=1.8, color=color, label=label)


def bars(ax, src, key):
    for i, (label, _, color) in enumerate(SERIES):
        v = np.array([float(r[key]) for r in csv.DictReader(open(Path(src) / f"{label}.csv"))])
        ax.bar(i, v.mean(), 0.6, yerr=v.std(ddof=1) if len(v) > 1 else 0, capsize=4, color=color,
               edgecolor="black", lw=0.6)
    ax.set_xticks(range(len(SERIES)), [s[1] for s in SERIES])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="runs/05_analysis/local")
    ap.add_argument("--out", default="runs/figures/si_local_descriptors.png")
    args = ap.parse_args(argv)
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(11, 8.5))
    for label, name, color in SERIES:
        dist = np.load(Path(args.src) / f"{label}_distributions.npz")
        kde(a, dist["transfer_coordinate"], np.linspace(0, 2.5, 300), color, name)
        kde(c, dist["nearest_YH"], np.linspace(1.5, 6.0, 300), color, name)
    a.set_xlabel(r"$d_2 - d_1$ (Å)")
    c.set_xlabel("Nearest Y–H distance (Å)")
    for ax in (a, c):
        ax.set_ylabel("Density")
        ax.legend(frameon=False)
    bars(b, args.src, "switch_rate_per_ps")
    b.set_ylabel(r"O–H switching rate (ps$^{-1}$)")
    bars(d, args.src, "y_associated_fraction")
    d.set_ylabel("Y-associated fraction")
    for ax, lab in zip((a, b, c, d), "abcd"):
        panel_label(ax, f"({lab})")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)


if __name__ == "__main__":
    main()
