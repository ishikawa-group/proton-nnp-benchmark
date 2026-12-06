"""SI figure: long-record NVE energy statistics at the two time steps.

(a) undetrended temporal SD, (b) peak-to-peak range, (c) fitted change over the record,
in eV for the whole 328-atom cell. Filled circles: 0.5 fs; open squares: 0.25 fs.
Points: mean of three runs; error bars: one sample SD.
Input: runs/05_analysis/nve/nve_summary.csv (python src/05_analysis/06_nve_energy.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import csv

import numpy as np

from constants import LABELS, MODELS
from plot_style import COLORS, panel_label, plt

METRICS = [("sd_eV", "Temporal SD (eV)"), ("range_eV", "Range (eV)"), ("fitted_change_eV", "Fitted change (eV)")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="runs/05_analysis/nve/nve_summary.csv")
    ap.add_argument("--length", default="1", help="record length (ns)")
    ap.add_argument("--out", default="runs/figures/si_nve_long_stats.png")
    args = ap.parse_args(argv)
    s = {r["group"]: r for r in csv.DictReader(open(args.src)) if r["window"] == "full"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    x = np.arange(len(MODELS))
    for ax, (key, ylabel), lab in zip(axes, METRICS, "abc"):
        for dt, marker, shift in (("0.5", "o", -0.1), ("0.25", "s", 0.1)):
            for i, m in enumerate(MODELS):
                r = s[f"{args.length}ns_dt{dt}fs_{m}_ft"]
                ax.errorbar(x[i] + shift, float(r[f"{key}_mean"]), yerr=float(r[f"{key}_sd"]), fmt=marker,
                            ms=8, capsize=4, color=COLORS[m], mfc=COLORS[m] if dt == "0.5" else "white",
                            label=f"{dt} fs" if i == 0 else None)
        ax.set_xticks(x, [LABELS[m] for m in MODELS])
        ax.set_ylabel(ylabel)
        panel_label(ax, f"({lab})")
    axes[2].axhline(0, color="black", lw=0.8)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)


if __name__ == "__main__":
    main()
