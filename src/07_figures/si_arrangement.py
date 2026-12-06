"""SI figure: production and alternative Y/H arrangement control at 1000 K (fine-tuned NEP).

Bars: mean D; error bars: +-1 sample SD over three trajectories.
Input: diffusion_summary.csv of the production runs and of the alternative-arrangement runs:
    python src/05_analysis/02_msd_diffusion.py --md-root runs/04_md/alt_arrangement \
        --cases nep_ft --temps 1000 --out runs/05_analysis/alt_arrangement
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import csv

from plot_style import COLORS, plt


def read_d(path, case, T):
    for r in csv.DictReader(open(path)):
        if r["case"] == case and int(r["T"]) == T:
            return float(r["D_mean"]), float(r["D_sd"])
    raise KeyError(f"{case} at {T} K not in {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--production", default="runs/05_analysis/lag100/diffusion_summary.csv")
    ap.add_argument("--alternative", default="runs/05_analysis/alt_arrangement/diffusion_summary.csv")
    ap.add_argument("--case", default="nep_ft")
    ap.add_argument("--temperature", type=int, default=1000)
    ap.add_argument("--out", default="runs/figures/si_arrangement.png")
    args = ap.parse_args(argv)
    vals = [read_d(p, args.case, args.temperature) for p in (args.production, args.alternative)]
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.bar([0, 1], [v[0] * 1e5 for v in vals], 0.6, yerr=[v[1] * 1e5 for v in vals], capsize=5,
           color=COLORS[args.case.split("_")[0]], edgecolor="black", lw=0.8)
    ax.set_xticks([0, 1], ["Production", "Alternative"])
    ax.set_ylabel(r"$D$ ($10^{-5}$ cm$^2$ s$^{-1}$)")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)


if __name__ == "__main__":
    main()
