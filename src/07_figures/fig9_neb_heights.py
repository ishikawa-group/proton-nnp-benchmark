"""Figure 9: NEB energy heights of the selected proton-transfer and O-H rotation paths.

(a) Forward (F) and reverse (R) heights from PBE, r2SCAN//PBE and the fine-tuned
NNPs. (b) Mean absolute deviations from PBE over the ten heights for
the pre-trained and fine-tuned NNPs; dashed line: mean absolute
PBE vs r2SCAN//PBE difference.
Inputs: runs/06_neb/heights.csv and runs/06_neb/mean_abs_dev.csv (python src/06_neb/04_energy_heights.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import csv

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from constants import LABELS, MODELS
from plot_style import COLORS, panel_label, plt

PATH_LABELS = {"near_Y_transfer": "Near-Y\ntransfer", "near_Y_rotation": "Near-Y\nrotation",
               "far_Y_transfer": "Far-Y\ntransfer", "far_Y_rotation_1": "Far-Y\nrotation 1",
               "far_Y_rotation_2": "Far-Y\nrotation 2"}
SERIES = [("PBE", "PBE", "#3a3a3a"), ("r2SCAN//PBE", "r2SCAN//PBE", "#b5b5b5")] + \
         [(f"{m}_ft", f"{LABELS[m]} FT", COLORS[m]) for m in MODELS]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--heights", default="runs/06_neb/heights.csv")
    ap.add_argument("--deviations", default="runs/06_neb/mean_abs_dev.csv")
    ap.add_argument("--out", default="runs/figures/fig9_neb_heights.png")
    args = ap.parse_args(argv)
    heights = list(csv.DictReader(open(args.heights)))
    mad = {r["method"]: float(r["mean_abs_dev"]) for r in csv.DictReader(open(args.deviations))}

    fig = plt.figure(figsize=(9, 7.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1], hspace=0.42)
    ax = fig.add_subplot(gs[0])
    w = 0.15
    x = np.arange(len(heights), dtype=float) + np.repeat(np.arange(len(heights) // 2), 2) * 0.35
    top = max(float(r[col]) for r in heights for col, _, _ in SERIES)
    for k, (col, label, color) in enumerate(SERIES):
        ax.bar(x + (k - 2) * w, [float(r[col]) for r in heights], w, color=color, edgecolor="black",
               lw=0.6, label=label)
    ax.set_xticks(x, [r["direction"] for r in heights])
    for p in range(len(heights) // 2):
        ax.text((x[2 * p] + x[2 * p + 1]) / 2, -0.12, PATH_LABELS.get(heights[2 * p]["path"], heights[2 * p]["path"]),
                ha="center", va="top", transform=ax.get_xaxis_transform())
    ax.set_ylabel("Energy height (eV)")
    ax.set_ylim(0, max(0.36, 1.05 * top))   # 0.36 eV in the published figure
    ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)
    ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=10.5,
              handlelength=1.4, columnspacing=1.2)
    panel_label(ax, "(a)", x=-0.075)

    ax = fig.add_subplot(gs[1])
    xb, wb = np.arange(len(MODELS)), 0.32
    r2 = mad["r2SCAN//PBE"]
    pt = [mad[f"{m}_pt"] for m in MODELS]
    ft = [mad[f"{m}_ft"] for m in MODELS]
    colors = [COLORS[m] for m in MODELS]
    ax.axhline(r2, color="#555", ls="--", lw=1.3, zorder=1)
    b1 = ax.bar(xb - wb / 2, pt, wb, color=colors, alpha=0.35, hatch="//", edgecolor="#555", lw=0.8, zorder=2)
    b2 = ax.bar(xb + wb / 2, ft, wb, color=colors, edgecolor="black", lw=0.8, zorder=2)
    for bars, vals in ((b1, pt), (b2, ft)):
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, max(v, r2) + 0.008, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=10)
    ax.set_ylim(0, max(0.5, 1.15 * max(pt + ft)))
    ax.set_xlim(-0.6, len(MODELS) - 0.4)
    ax.set_xticks(xb, [LABELS[m] for m in MODELS])
    ax.set_ylabel("Mean absolute deviation\nfrom PBE (eV)")
    ax.legend(handles=[Patch(facecolor="#ddd", edgecolor="#555", hatch="//", label="Pre-trained"),
                       Patch(facecolor="#ddd", edgecolor="black", label="Fine-tuned"),
                       Line2D([], [], color="#555", ls="--", label=f"r2SCAN//PBE ({r2:.3f})")],
              frameon=False, loc="upper right", fontsize=10.5)
    panel_label(ax, "(b)", x=-0.075)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)


if __name__ == "__main__":
    main()
