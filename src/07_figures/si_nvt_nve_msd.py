"""SI figure: NVT/NVE proton MSD comparison at 1000 K for the fine-tuned NNPs.

Solid: NVT production runs; dashed: NVE runs; shading: +-1 sample SD over trajectories.
Input: runs/05_analysis/lag100/<case>_T1000K.npz and the NVE MSDs, e.g.
    python src/05_analysis/02_msd_diffusion.py --md-root runs/04_md/nve --temps 1000 \
        --cases 1ns_dt0.5fs_nep_ft 1ns_dt0.5fs_mace_ft 1ns_dt0.5fs_sevennet_ft --out runs/05_analysis/nve_msd
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse

import numpy as np

from constants import LABELS, MODELS
from plot_style import COLORS, panel_label, plt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nvt", default="runs/05_analysis/lag100")
    ap.add_argument("--nve", default="runs/05_analysis/nve_msd")
    ap.add_argument("--nve-tag", default="1ns_dt0.5fs")
    ap.add_argument("--temperature", type=int, default=1000)
    ap.add_argument("--out", default="runs/figures/si_nvt_nve_msd.png")
    args = ap.parse_args(argv)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, m, lab in zip(axes, MODELS, "abc"):
        for src, ls, ens in ((Path(args.nvt) / f"{m}_ft", "-", "NVT"),
                             (Path(args.nve) / f"{args.nve_tag}_{m}_ft", "--", "NVE")):
            d = np.load(f"{src}_T{args.temperature}K.npz")
            mean, sd = d["msd"].mean(axis=0), d["msd"].std(axis=0, ddof=1)
            ax.plot(d["t"], mean, ls=ls, lw=1.8, color=COLORS[m], label=ens)
            ax.fill_between(d["t"], mean - sd, mean + sd, color=COLORS[m], alpha=0.2, lw=0)
        ax.set_title(LABELS[m])
        ax.set_xlabel("Lag time (ps)")
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False)
        panel_label(ax, f"({lab})")
    axes[0].set_ylabel("Proton MSD (Å$^2$)")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)


if __name__ == "__main__":
    main()
