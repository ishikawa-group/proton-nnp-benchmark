"""Figure 5 (MACE and SevenNet with --case mace_ft / sevennet_ft): proton MSD at 700-1150 K.

Solid lines: mean over the three trajectories; shading: +-1 sample SD.
Input: runs/05_analysis/lag100/<case>_T<T>K.npz (python src/05_analysis/02_msd_diffusion.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse

import numpy as np

from parameters import MD
from plot_style import TEMP_COLORS, plt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", default="nep_ft")
    ap.add_argument("--src", default="runs/05_analysis/lag100")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for T in MD["temperatures"]:
        d = np.load(Path(args.src) / f"{args.case}_T{T}K.npz")
        m, s = d["msd"].mean(axis=0), d["msd"].std(axis=0, ddof=1)
        ax.plot(d["t"], m, lw=2, color=TEMP_COLORS[T], label=f"{T} K")
        ax.fill_between(d["t"], m - s, m + s, color=TEMP_COLORS[T], alpha=0.25, lw=0)
    ax.set_xlabel("Lag time (ps)")
    ax.set_ylabel("Proton MSD (Å$^2$)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    out = Path(args.out or f"runs/figures/fig5_msd_{args.case}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)


if __name__ == "__main__":
    main()
