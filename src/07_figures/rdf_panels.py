"""Shared 2x2 RDF layout for Figures 3 and 4 (AIMD vs fine-tuned NNPs, 700-1150 K).

Expects <label>_T<T>K_<pair>.csv from `python src/05_analysis/04_rdf.py` with labels
aimd, nep_ft, mace_ft, sevennet_ft.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from constants import LABELS, MODELS
from parameters import MD
from plot_style import COLORS, panel_label, plt


def rdf_figure(src, pair, xlim, out):
    src = Path(src)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True)
    for ax, T, lab in zip(axes.flat, MD["temperatures"], "abcd"):
        for key, name, ls in [("aimd", "AIMD", "--")] + [(f"{m}_ft", LABELS[m], "-") for m in MODELS]:
            f = src / f"{key}_T{T}K_{pair}.csv"
            if f.exists():
                r, g = np.loadtxt(f, delimiter=",", skiprows=1, unpack=True)
                ax.plot(r, g, ls, lw=2, color=COLORS[key.split("_")[0]], label=name)
        ax.set_xlim(*xlim)
        ax.set_title(f"{T} K")
        ax.set_ylabel(f"$g_{{\\mathrm{{{pair[0]}-{pair[1:]}}}}}(r)$")
        panel_label(ax, f"({lab})")
    for ax in axes[1]:
        ax.set_xlabel("r (Å)")
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)


def cli(argv, pair, xlim, default_out):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="runs/05_analysis/rdf")
    ap.add_argument("--out", default=default_out)
    args = ap.parse_args(argv)
    rdf_figure(args.src, pair, xlim, args.out)
