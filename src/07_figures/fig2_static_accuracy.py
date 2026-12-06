"""Figure 2: static evaluation of the fine-tuned NNPs on the 50 held-out configurations.

(a) energy RMSE and (b) force RMSE with 95% bootstrap CIs; (c) per-structure
energy-error and (d) force-component error distributions.
Input: runs/05_analysis/static (python src/05_analysis/01_static_errors.py).
"""
from __future__ import annotations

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
    ap.add_argument("--src", default="runs/05_analysis/static")
    ap.add_argument("--out", default="runs/figures/fig2_static_accuracy.png")
    args = ap.parse_args(argv)
    src = Path(args.src)
    rows = {r["case"]: r for r in csv.DictReader(open(src / "static_rmse.csv"))}

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    x = np.arange(len(MODELS))
    for ax, key, lo, hi, ylabel, fmt in (
            (axes[0, 0], "rmse_E_meV_atom", "E_ci_low", "E_ci_high", "Energy RMSE (meV/atom)", "{:.2f}"),
            (axes[0, 1], "rmse_F_meV_A", "F_ci_low", "F_ci_high", "Force RMSE (meV/Å)", "{:.1f}")):
        r = [rows[f"{m}_ft"] for m in MODELS]
        v = np.array([float(x_[key]) for x_ in r])
        err = np.array([v - [float(x_[lo]) for x_ in r], [float(x_[hi]) for x_ in r] - v])
        ax.bar(x, v, 0.6, color=[COLORS[m] for m in MODELS], edgecolor="black", yerr=err, capsize=5)
        top = v + err[1]
        for xi, vi, ti in zip(x, v, top):                 # label above the upper CI bound
            ax.text(xi, ti + 0.02 * top.max(), fmt.format(vi), ha="center", va="bottom", fontsize=10)
        ax.set_ylim(0, 1.15 * top.max())
        ax.set_xticks(x, [LABELS[m] for m in MODELS])
        ax.set_ylabel(ylabel)
    for ax, key, bins, xlabel in ((axes[1, 0], "dE_atom", 15, "Energy error (meV/atom)"),
                                  (axes[1, 1], "dF", 40, "Force-component error (meV/Å)")):
        for m in MODELS:
            d = np.load(src / f"{m}_ft_errors.npz")[key] * 1e3
            ax.hist(d, bins=bins, histtype="step", lw=2, color=COLORS[m], density=True, label=LABELS[m])
        ax.axvline(0, color="gray", ls="--", lw=1)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Probability density")
        ax.legend(frameon=False)
    for ax, lab in zip(axes.flat, "abcd"):
        panel_label(ax, f"({lab})")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)


if __name__ == "__main__":
    main()
