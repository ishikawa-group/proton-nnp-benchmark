"""Figure 6 (MACE and SevenNet with --case mace_ft / sevennet_ft): alpha(t) = d ln MSD / d ln t.

Mean over the three trajectories at each temperature; dashed line: alpha = 1.
Input: runs/05_analysis/lag100/<case>_T<T>K.npz.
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
        ax.plot(d["t_alpha"], d["alpha"].mean(axis=0), lw=2, color=TEMP_COLORS[T], label=f"{T} K")
    ax.axhline(1.0, color="gray", ls="--", lw=1.2)
    ax.set_xscale("log")
    ax.set_xlabel("Lag time (ps)")
    ax.set_ylabel(r"$\alpha(t)$")
    ax.legend(frameon=False)
    out = Path(args.out or f"runs/figures/fig6_alpha_{args.case}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)


if __name__ == "__main__":
    main()
