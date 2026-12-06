"""SI figure: NVE total-energy change over the 50 ps validation trajectories.

E(t) - E(0) for the whole 328-atom cell; solid lines: mean over the three runs of
each fine-tuned NNP, shading: +-1 sample SD.
Input: runs/05_analysis/nve/nve_traces.npz (python src/05_analysis/06_nve_energy.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse

import numpy as np

from constants import LABELS, MODELS
from plot_style import COLORS, plt


def runs_of(traces, group):
    keys = sorted(k for k in traces.files if k.split("/")[0] == group)
    n = min(len(traces[k]) for k in keys)
    t = traces[keys[0]][:n, 0]
    dE = np.array([traces[k][:n, 1] - traces[k][0, 1] for k in keys])
    return t, dE


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="runs/05_analysis/nve/nve_traces.npz")
    ap.add_argument("--tag", default="0.05ns_dt0.5fs", help="NVE group: <length>ns_dt<dt>fs")
    ap.add_argument("--out", default="runs/figures/si_nve_energy_change.png")
    args = ap.parse_args(argv)
    traces = np.load(args.src)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for m in MODELS:
        t, dE = runs_of(traces, f"{args.tag}_{m}_ft")
        mean, sd = dE.mean(axis=0), dE.std(axis=0, ddof=1)
        ax.plot(t, mean, lw=1.8, color=COLORS[m], label=LABELS[m])
        ax.fill_between(t, mean - sd, mean + sd, color=COLORS[m], alpha=0.25, lw=0)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Time (ps)")
    ax.set_ylabel(r"$E(t) - E(0)$ (eV)")
    ax.legend(frameon=False)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)


if __name__ == "__main__":
    main()
