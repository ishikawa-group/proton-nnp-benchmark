"""SI figure: AIMD energy and temperature of the four 41-atom configurations at 1000 K.

(a) physical energy F + EK, (b) extended energy (with thermostat), both relative to
the first saved value, (c) instantaneous temperature; the dashed line marks 2 ps,
the start of the restricted analysis window.
Input: runs/05_analysis/aimd_records/<label>_traces.npz (python src/05_analysis/09_aimd_energy_records.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse

import numpy as np

from parameters import ANALYSIS
from plot_style import panel_label, plt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="runs/05_analysis/aimd_records/aimd_1000K_traces.npz")
    ap.add_argument("--out", default="runs/figures/si_aimd_energy.png")
    args = ap.parse_args(argv)
    traces = np.load(args.src)
    fig, axes = plt.subplots(3, 1, figsize=(7, 10), sharex=True)
    for i, k in enumerate(sorted(traces.files)):
        t, E_phys, E_ext, T = traces[k].T
        axes[0].plot(t, E_phys - E_phys[0], lw=0.8, color=f"C{i}", label=f"Configuration {i + 1}")
        axes[1].plot(t, E_ext - E_ext[0], lw=0.8, color=f"C{i}")
        axes[2].plot(t, T, lw=0.8, color=f"C{i}")
    for ax, ylabel, lab in zip(axes, (r"$\Delta(F + E_K)$ (eV)", r"$\Delta E_{\mathrm{ext}}$ (eV)",
                                      "Temperature (K)"), "abc"):
        ax.axvline(ANALYSIS["aimd_records"]["equilibration_ps"], color="black", ls="--", lw=1)
        ax.set_ylabel(ylabel)
        panel_label(ax, f"({lab})")
    axes[0].legend(frameon=False, ncol=2)
    axes[-1].set_xlabel("Time (ps)")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)


if __name__ == "__main__":
    main()
