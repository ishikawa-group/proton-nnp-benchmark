"""Figure 7: D / D_exp for pre-trained (hatched) and fine-tuned (solid) NNPs at 700-1150 K.

Error bars: +-1 sample SD over three trajectories divided by D_exp; dashed line: unity.
Input: runs/05_analysis/arrhenius/d_over_dexp.csv (python src/05_analysis/03_arrhenius.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import csv

import numpy as np
from matplotlib.patches import Patch

from constants import LABELS, MODELS
from parameters import MD
from plot_style import COLORS, plt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="runs/05_analysis/arrhenius/d_over_dexp.csv")
    ap.add_argument("--out", default="runs/figures/fig7_d_ratio.png")
    args = ap.parse_args(argv)
    temps = MD["temperatures"]
    rows = {(r["case"], int(r["T"])): r for r in csv.DictReader(open(args.src))}
    fig, ax = plt.subplots(figsize=(10, 5))
    w, x, k = 0.13, np.arange(len(temps)), 0
    for m in MODELS:
        for state in ("pt", "ft"):
            v = [float(rows[(f"{m}_{state}", T)]["ratio"]) for T in temps]
            e = [float(rows[(f"{m}_{state}", T)]["ratio_sd"]) for T in temps]
            ax.bar(x + (k - 2.5) * w, v, w, yerr=e, capsize=3, color=COLORS[m],
                   alpha=0.4 if state == "pt" else 1.0, hatch="//" if state == "pt" else None,
                   edgecolor="black", lw=0.6)
            k += 1
    ax.axhline(1.0, color="black", ls="--", lw=1.2)
    ax.set_xticks(x, [f"{T} K" for T in temps])
    ax.set_ylabel(r"$D/D_{\mathrm{exp}}$")
    handles = [Patch(facecolor=COLORS[m], edgecolor="black", label=LABELS[m]) for m in MODELS]
    handles += [Patch(facecolor="white", edgecolor="black", hatch="//", label="Pre-trained"),
                Patch(facecolor="white", edgecolor="black", label="Fine-tuned")]
    ax.legend(handles=handles, frameon=False, ncol=5, loc="upper right")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)


if __name__ == "__main__":
    main()
