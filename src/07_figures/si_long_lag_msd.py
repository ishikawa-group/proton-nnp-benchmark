"""SI figure: proton MSD and alpha(t) at 700 K with a maximum lag of 300 or 500 ps.

(a), (c), (e): MSD of NEP, MACE and SevenNet (mean +-1 SD); (b), (d), (f): mean of
the trajectory-level alpha(t), dashed line alpha = 1.
Input: runs/05_analysis/lag<lag>/<case>_T700K.npz, e.g.
    python src/05_analysis/02_msd_diffusion.py --temps 700 --cases nep_ft mace_ft sevennet_ft --max-lag-ps 300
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
    ap.add_argument("--lag", type=int, default=300, help="maximum lag (ps)")
    ap.add_argument("--temperature", type=int, default=700)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    fig, axes = plt.subplots(3, 2, figsize=(11, 12))
    for (ax_msd, ax_alpha), m, labs in zip(axes, MODELS, ("ab", "cd", "ef")):
        d = np.load(f"runs/05_analysis/lag{args.lag}/{m}_ft_T{args.temperature}K.npz")
        mean, sd = d["msd"].mean(axis=0), d["msd"].std(axis=0, ddof=1)
        ax_msd.plot(d["t"], mean, lw=1.8, color=COLORS[m])
        ax_msd.fill_between(d["t"], mean - sd, mean + sd, color=COLORS[m], alpha=0.25, lw=0)
        ax_msd.set_ylabel("Proton MSD (Å$^2$)")
        ax_msd.set_xlim(left=0)
        ax_msd.set_ylim(bottom=0)
        ax_alpha.semilogx(d["t_alpha"], d["alpha"].mean(axis=0), lw=1.8, color=COLORS[m])
        ax_alpha.axhline(1.0, color="black", ls="--", lw=1)
        ax_alpha.set_ylabel(r"$\alpha(t)$")
        for ax, lab in ((ax_msd, labs[0]), (ax_alpha, labs[1])):
            ax.set_title(LABELS[m])
            panel_label(ax, f"({lab})")
    for ax in axes[-1]:
        ax.set_xlabel("Lag time (ps)")
    fig.tight_layout()
    args.out = args.out or f"runs/figures/si_long_lag_msd_{args.lag}ps.png"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)


if __name__ == "__main__":
    main()
