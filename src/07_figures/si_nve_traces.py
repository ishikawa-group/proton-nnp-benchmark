"""SI figure: NVE total-energy traces of the separate 50 ps and 1 ns controls at 0.5 fs.

Energy change E(t) - E(0) of the whole 328-atom cell for every run, coloured by NNP.
Input: runs/05_analysis/nve/nve_traces.npz (python src/05_analysis/06_nve_energy.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse

import numpy as np

from constants import LABELS, MODELS
from plot_style import COLORS, panel_label, plt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="runs/05_analysis/nve/nve_traces.npz")
    ap.add_argument("--dt", default="0.5", help="time step (fs) of the runs shown")
    ap.add_argument("--out", default="runs/figures/si_nve_traces.png")
    args = ap.parse_args(argv)
    traces = np.load(args.src)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, length, title, lab in zip(axes, ("0.05", "1"), ("50 ps", "1 ns"), "ab"):
        for m in MODELS:
            group = f"{length}ns_dt{args.dt}fs_{m}_ft"
            for i, k in enumerate(sorted(k for k in traces.files if k.split("/")[0] == group)):
                t, E = traces[k].T
                ax.plot(t, E - E[0], lw=1, color=COLORS[m], label=LABELS[m] if i == 0 else None)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("Time (ps)")
        panel_label(ax, f"({lab})")
    axes[0].set_ylabel(r"$E(t) - E(0)$ (eV)")
    axes[0].legend(frameon=False)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)


if __name__ == "__main__":
    main()
