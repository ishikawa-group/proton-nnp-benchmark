"""Arrhenius analysis of the proton diffusion coefficients.

* E_a and D_0 from an unweighted linear fit of ln(mean D) against 1/T at the
  four temperatures, D(T) = D_0 exp(-E_a / k_B T).
* Uncertainty by parametric bootstrap: for each model and state, 10000 data sets
  are drawn from log-normal distributions whose mean and SD equal the mean and
  sample SD of D at each temperature (100 ps maximum-lag analysis); each data set
  is refitted, giving SDs and percentile 95% CIs of E_a and D_0.
* Temperature-point sensitivity: each temperature is omitted in turn and the
  remaining three mean D values are refitted.
* Training-seed spread: cases named <model>_ft_s2, <model>_ft_s3 (the two extra
  fine-tuning seeds) are combined with <model>_ft into the mean +- SD of E_a
  over the three checkpoints.
* D / D_exp with D_exp from the experimental reference (E_a = 0.43 eV,
  D_0 = 24.7e-4 cm^2/s); mean and SD are both divided by D_exp.

Usage: python src/05_analysis/03_arrhenius.py [diffusion_summary.csv ...]
The default reads the production summary and, if present, the training-seed
summary, which gives the three-seed E_a.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import csv
from collections import defaultdict

import numpy as np

from constants import KB_EV
from parameters import ANALYSIS
from trajectory_io import d_exp


def fit(T, D):
    slope, intercept = np.polyfit(1.0 / np.asarray(T, float), np.log(D), 1)
    return -slope * KB_EV, np.exp(intercept)


def lognormal_params(mean, sd):
    s2 = np.log1p((sd / mean) ** 2)
    return np.log(mean) - 0.5 * s2, np.sqrt(s2)


def bootstrap(T, mean, sd, n_boot, rng):
    mu, sig = lognormal_params(np.asarray(mean), np.asarray(sd))
    samples = np.exp(rng.normal(mu, sig, size=(n_boot, len(T))))
    x = 1.0 / np.asarray(T, float)
    xc = x - x.mean()
    y = np.log(samples)
    slope = (y - y.mean(axis=1, keepdims=True)) @ xc / (xc @ xc)
    intercept = y.mean(axis=1) - slope * x.mean()
    return -slope * KB_EV, np.exp(intercept)


def seed_column(p, m):
    seeds = [p[c]["Ea_eV"] for c in (f"{m}_ft", f"{m}_ft_s2", f"{m}_ft_s3") if c in p]
    if len(seeds) < 3:
        return ""
    return f"   {np.mean(seeds):.3f} +- {np.std(seeds, ddof=1):.3f}"


def main(argv=None):
    cfg = ANALYSIS
    EXP_EA, EXP_D0 = cfg["experiment"]["Ea_eV"], cfg["experiment"]["D0_cm2_s"]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("summary", nargs="*",
                    default=["runs/05_analysis/lag100/diffusion_summary.csv",
                             "runs/05_analysis/training_seeds/diffusion_summary.csv"],
                    help="diffusion_summary.csv files; missing default files are skipped")
    ap.add_argument("--n-boot", type=int, default=cfg["arrhenius"]["n_bootstrap"])
    ap.add_argument("--seed", type=int, default=cfg["arrhenius"]["seed"])
    ap.add_argument("--out", default="runs/05_analysis/arrhenius")
    args = ap.parse_args(argv)

    data = defaultdict(list)
    files = [Path(s) for s in args.summary if Path(s).exists()]
    if not files:
        ap.error("no diffusion_summary.csv found")
    for file in files:
        with open(file) as f:
            for r in csv.DictReader(f):
                data[r["case"]].append((int(r["T"]), float(r["D_mean"]), float(r["D_sd"])))

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    params, loo, ratios = [], [], []
    for case, rows in data.items():
        rows.sort()
        T, mean, sd = map(np.array, zip(*rows))
        Ea, D0 = fit(T, mean)
        Ea_b, D0_b = bootstrap(T, mean, sd, args.n_boot, rng)
        params.append(dict(
            case=case, Ea_eV=Ea, Ea_sd=Ea_b.std(ddof=1),
            Ea_ci_low=np.percentile(Ea_b, 2.5), Ea_ci_high=np.percentile(Ea_b, 97.5),
            D0_1e4=D0 * 1e4, D0_sd=D0_b.std(ddof=1) * 1e4,
            D0_ci_low=np.percentile(D0_b, 2.5) * 1e4, D0_ci_high=np.percentile(D0_b, 97.5) * 1e4))
        for i, Tout in enumerate(T):
            keep = np.arange(len(T)) != i
            Ea_i, _ = fit(T[keep], mean[keep])
            loo.append(dict(case=case, omitted_T=Tout, Ea_eV=Ea_i, delta_Ea_eV=Ea_i - Ea))
        for Ti, m, s in zip(T, mean, sd):
            ratios.append(dict(case=case, T=Ti, ratio=m / d_exp(Ti), ratio_sd=s / d_exp(Ti)))

    for name, rows in (("arrhenius_parameters.csv", params), ("temperature_exclusion.csv", loo),
                       ("d_over_dexp.csv", ratios)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    # PT and FT E_a with 95% CI, FT D_0 with 95% CI
    p = {r["case"]: r for r in params}
    lines = ["Model     PT Ea (eV)              FT Ea (eV)              FT D0 (1e-4 cm2/s)   FT Ea, three seeds (eV)"]
    for m, lab in (("nep", "NEP"), ("mace", "MACE"), ("sevennet", "SevenNet")):
        if f"{m}_pt" in p and f"{m}_ft" in p:
            pt, ft = p[f"{m}_pt"], p[f"{m}_ft"]
            lines.append(f"{lab:9s} {pt['Ea_eV']:.3f} ({pt['Ea_ci_low']:.3f}-{pt['Ea_ci_high']:.3f})   "
                         f"{ft['Ea_eV']:.3f} ({ft['Ea_ci_low']:.3f}-{ft['Ea_ci_high']:.3f})   "
                         f"{ft['D0_1e4']:.1f} ({ft['D0_ci_low']:.1f}-{ft['D0_ci_high']:.1f})"
                         + seed_column(p, m))
    lines.append(f"Experiment {EXP_EA:.2f}                                          {EXP_D0 * 1e4:.1f}")
    (out / "table1.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
