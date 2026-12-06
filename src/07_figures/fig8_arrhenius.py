"""Figure 8: Arrhenius plots of NEP, MACE and SevenNet (pre-trained, fine-tuned, experiment).

Points: mean D with +-1 sample SD propagated to ln D (SD / mean); lines:
unweighted fits of ln(mean D) vs 1/T; annotations: fitted E_a and D_0.
Inputs: runs/05_analysis/lag100/diffusion_summary.csv, runs/05_analysis/arrhenius/arrhenius_parameters.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import csv

import numpy as np

from constants import KB_EV, LABELS, MODELS, STATES
from parameters import ANALYSIS
from plot_style import COLORS, panel_label, plt
from trajectory_io import d_exp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="runs/05_analysis")
    ap.add_argument("--out", default="runs/figures/fig8_arrhenius.png")
    args = ap.parse_args(argv)
    src = Path(args.src)
    exp = ANALYSIS["experiment"]
    summary = list(csv.DictReader(open(src / "lag100/diffusion_summary.csv")))
    params = {r["case"]: r for r in csv.DictReader(open(src / "arrhenius/arrhenius_parameters.csv"))}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), sharey=True)
    Tline = np.linspace(680, 1170, 100)
    for ax, m, lab in zip(axes, MODELS, "abc"):
        for state, marker, alpha, ytext in (("pt", "s", 0.45, 0.11), ("ft", "o", 1.0, 0.04)):
            case = f"{m}_{state}"
            T, D, sd = map(np.array, zip(*sorted((int(r["T"]), float(r["D_mean"]), float(r["D_sd"]))
                                                 for r in summary if r["case"] == case)))
            ax.errorbar(1000 / T, np.log(D), yerr=sd / D, fmt=marker, ms=7, capsize=4,
                        color=COLORS[m], alpha=alpha, label=STATES[state])
            Ea, D0 = float(params[case]["Ea_eV"]), float(params[case]["D0_1e4"]) * 1e-4
            ax.plot(1000 / Tline, np.log(D0) - Ea / (KB_EV * Tline), "-", color=COLORS[m], alpha=alpha)
            ax.text(0.03, ytext, f"{STATES[state]}: $E_a$ = {Ea:.3f} eV, "
                    f"$D_0$ = {D0 * 1e4:.1f}×10$^{{-4}}$ cm$^2$ s$^{{-1}}$",
                    transform=ax.transAxes, fontsize=9, color=COLORS[m], alpha=max(alpha, 0.7))
        ax.plot(1000 / Tline, np.log(d_exp(Tline)), "k--", lw=1.5,
                label=f"Experiment ($E_a$ = {exp['Ea_eV']:.2f} eV, $D_0$ = {exp['D0_cm2_s'] * 1e4:.1f}×10$^{{-4}}$)")
        ax.set_title(LABELS[m])
        ax.set_xlabel("1000/T (K$^{-1}$)")
        ax.legend(frameon=False, fontsize=9, loc="upper right")
        panel_label(ax, f"({lab})")
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(lo - 0.3 * (hi - lo), hi + 0.2 * (hi - lo))
    axes[0].set_ylabel(r"ln $D$ ($D$ in cm$^2$ s$^{-1}$)")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)


if __name__ == "__main__":
    main()
