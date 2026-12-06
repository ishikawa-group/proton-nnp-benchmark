"""Static energy and force errors on the 50 held-out configurations.

    RMSE_E = sqrt( 1/S sum_s ((E_s^NNP - E_s^DFT) / N_s)^2 )
    RMSE_F = sqrt( sum_s sum_i sum_mu (F_siu^NNP - F_siu^DFT)^2 / (3 sum_s N_s) )

All Cartesian force components are pooled with equal weight. 95% CIs come from
10000 bootstrap resamples in which the 50 configurations are resampled as whole
units (percentile intervals).

Model files are taken from CHECKPOINTS in parameters.py (six production models
and the four additional training-seed checkpoints); `--model case=file`
overrides one entry.
Output: runs/05_analysis/static/{static_rmse.csv, <case>_errors.npz}
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
import csv

import numpy as np
from ase.io import read

from calculators import calculator
from parameters import ANALYSIS, CHECKPOINTS, FILES


def predict(frames, calc):
    E, F = [], []
    for a in frames:
        b = a.copy()
        b.calc = calc
        E.append(b.get_potential_energy())
        F.append(b.get_forces())
    return np.array(E), F


def rmse_e(dE_atom):
    return np.sqrt(np.mean(dE_atom**2))


def rmse_f(sq_sum, n_comp):
    return np.sqrt(sq_sum.sum() / n_comp.sum())


def bootstrap_ci(dE_atom, sq_sum, n_comp, n_boot, rng):
    idx = rng.integers(0, len(dE_atom), size=(n_boot, len(dE_atom)))
    e = np.sqrt(np.mean(dE_atom[idx] ** 2, axis=1))
    f = np.sqrt(sq_sum[idx].sum(axis=1) / n_comp[idx].sum(axis=1))
    return np.percentile(e, [2.5, 97.5]), np.percentile(f, [2.5, 97.5])


def main(argv=None):
    cfg = ANALYSIS["static"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--holdout", default=str(FILES["holdout"]))
    ap.add_argument("--cases", nargs="+", default=list(CHECKPOINTS))
    ap.add_argument("--model", action="append", default=[], help="case=file, overrides CHECKPOINTS")
    ap.add_argument("--n-boot", type=int, default=cfg["n_bootstrap"])
    ap.add_argument("--seed", type=int, default=cfg["seed"])
    ap.add_argument("--out", default=str(FILES["static"]))
    args = ap.parse_args(argv)
    models = {**CHECKPOINTS, **dict(m.split("=", 1) for m in args.model)}

    frames = read(args.holdout, ":")
    E_dft = np.array([a.get_potential_energy() for a in frames])
    F_dft = [a.get_forces() for a in frames]
    n_atoms = np.array([len(a) for a in frames])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    rows = []
    for case in args.cases:
        E, F = predict(frames, calculator(case, models[case]))
        dE_atom = (E - E_dft) / n_atoms
        dF = [f - fd for f, fd in zip(F, F_dft)]
        sq_sum = np.array([np.sum(d**2) for d in dF])
        n_comp = 3 * n_atoms
        ci_e, ci_f = bootstrap_ci(dE_atom, sq_sum, n_comp, args.n_boot, rng)
        rows.append(dict(case=case,
                         rmse_E_meV_atom=1e3 * rmse_e(dE_atom),
                         E_ci_low=1e3 * ci_e[0], E_ci_high=1e3 * ci_e[1],
                         rmse_F_meV_A=1e3 * rmse_f(sq_sum, n_comp),
                         F_ci_low=1e3 * ci_f[0], F_ci_high=1e3 * ci_f[1]))
        np.savez(out / f"{case}_errors.npz", dE_atom=dE_atom, dF=np.concatenate([d.ravel() for d in dF]))

    with open(out / "static_rmse.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['case']:12s} E {r['rmse_E_meV_atom']:7.2f} meV/atom "
              f"({r['E_ci_low']:.2f}-{r['E_ci_high']:.2f})  "
              f"F {r['rmse_F_meV_A']:7.2f} meV/A ({r['F_ci_low']:.2f}-{r['F_ci_high']:.2f})")


if __name__ == "__main__":
    main()
