"""SI figure: activation energy and prefactor with 95% bootstrap confidence intervals.

Bars: point estimates of the pre-trained (hatched) and fine-tuned (solid) NNPs;
error bars: asymmetric 2.5-97.5 percentile bounds. Panel (b) uses a log axis.
Input: runs/05_analysis/arrhenius/arrhenius_parameters.csv (python src/05_analysis/03_arrhenius.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import csv

import numpy as np

from constants import LABELS, MODELS
from plot_style import COLORS, panel_label, plt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="runs/05_analysis/arrhenius/arrhenius_parameters.csv")
    ap.add_argument("--out", default="runs/figures/si_arrhenius_ci.png")
    args = ap.parse_args(argv)
    p = {r["case"]: r for r in csv.DictReader(open(args.src))}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x, w = np.arange(len(MODELS)), 0.35
    for ax, key, ylabel, lab in ((axes[0], "Ea", r"$E_a$ (eV)", "a"),
                                 (axes[1], "D0", r"$D_0$ ($10^{-4}$ cm$^2$ s$^{-1}$)", "b")):
        col = "Ea_eV" if key == "Ea" else "D0_1e4"
        for k, state in enumerate(("pt", "ft")):
            rows = [p[f"{m}_{state}"] for m in MODELS]
            v = np.array([float(r[col]) for r in rows])
            lo = v - np.array([float(r[f"{key}_ci_low"]) for r in rows])
            hi = np.array([float(r[f"{key}_ci_high"]) for r in rows]) - v
            ax.bar(x + (k - 0.5) * w, v, w, yerr=[lo, hi], capsize=4, color=[COLORS[m] for m in MODELS],
                   alpha=0.4 if state == "pt" else 1.0, hatch="//" if state == "pt" else None,
                   edgecolor="black", lw=0.6)
        ax.set_xticks(x, [LABELS[m] for m in MODELS])
        ax.set_ylabel(ylabel)
        panel_label(ax, f"({lab})")
    axes[1].set_yscale("log")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)


if __name__ == "__main__":
    main()
