#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _common import extract_task_group, extract_temperature_k, find_dat_files, load_numeric_table


def _fit_linear_region(x: np.ndarray, y: np.ndarray, start_frac: float, end_frac: float) -> tuple[float, float, float, float, int, int]:
    n = len(x)
    start = max(0, int(n * start_frac))
    end = min(n, int(n * end_frac))
    if end - start < 3:
        raise ValueError("fit window too short")

    x_fit = x[start:end]
    y_fit = y[start:end]

    coeffs, cov = np.polyfit(x_fit, y_fit, 1, cov=True)
    slope = float(coeffs[0])
    intercept = float(coeffs[1])
    slope_std = float(np.sqrt(cov[0, 0])) if np.isfinite(cov[0, 0]) and cov[0, 0] >= 0 else float("nan")

    y_pred = slope * x_fit + intercept
    ss_res = float(np.sum((y_fit - y_pred) ** 2))
    ss_tot = float(np.sum((y_fit - np.mean(y_fit)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return slope, intercept, slope_std, r2, start, end


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot MSD.dat and fit linear-region diffusivity")
    parser.add_argument("results_root", nargs="?", default="results")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fit-start", type=float, default=0.2, help="fractional start of fit window (default: 0.2)")
    parser.add_argument("--fit-end", type=float, default=0.8, help="fractional end of fit window (default: 0.8)")
    parser.add_argument("--dim-factor", type=float, default=6.0, help="Einstein denominator 2d (default: 6 for 3D)")
    args = parser.parse_args()

    if not (0.0 <= args.fit_start < args.fit_end <= 1.0):
        raise SystemExit("[ERROR] require 0 <= --fit-start < --fit-end <= 1")
    if args.dim_factor <= 0:
        raise SystemExit("[ERROR] --dim-factor must be positive")

    root = Path(args.results_root).expanduser().resolve()
    files = find_dat_files(root, "msd", "MSD.dat")
    if not files:
        print(f"[WARN] no MSD.dat found under: {root}")
        return 0

    made = 0
    fit_rows: list[dict[str, str]] = []
    for dat in files:
        png = dat.with_name("MSD.png")
        try:
            data = load_numeric_table(dat)
            x = data[:, 0]
            y = data[:, 1]

            slope, intercept, slope_std, r2, start_idx, end_idx = _fit_linear_region(
                x, y, args.fit_start, args.fit_end
            )

            d_a2_ps = slope / args.dim_factor
            d_cm2_s = d_a2_ps * 1e-4
            d_cm2_s_std = slope_std / args.dim_factor * 1e-4 if np.isfinite(slope_std) else float("nan")

            task_group = extract_task_group(dat)
            temp_k = extract_temperature_k(dat)
            fit_rows.append(
                {
                    "task_group": task_group,
                    "temperature_K": "" if temp_k is None else str(temp_k),
                    "D_cm2_s": f"{d_cm2_s:.10e}",
                    "D_cm2_s_std": "" if not np.isfinite(d_cm2_s_std) else f"{d_cm2_s_std:.10e}",
                    "slope": f"{slope:.10e}",
                    "slope_std": "" if not np.isfinite(slope_std) else f"{slope_std:.10e}",
                    "intercept": f"{intercept:.10e}",
                    "r2": "" if not np.isfinite(r2) else f"{r2:.8f}",
                    "fit_start_index": str(start_idx),
                    "fit_end_index": str(end_idx),
                    "source": str(dat),
                }
            )

            if png.exists() and not args.overwrite:
                continue

            x_fit = x[start_idx:end_idx]
            y_fit = slope * x_fit + intercept
            plt.figure(figsize=(5.2, 3.6), dpi=150)
            plt.plot(x, y, linewidth=1.0, label="MSD")
            plt.plot(x_fit, y_fit, linewidth=1.5, label=f"fit: D={d_cm2_s:.2e} cm$^2$/s")
            plt.xlabel("Time")
            plt.ylabel("MSD")
            plt.title(dat.parent.parent.name)
            plt.legend()
            plt.tight_layout()
            plt.savefig(png, dpi=200)
            plt.close()
            made += 1
            print(f"[OK  ] {png}")
        except Exception as exc:
            print(f"[INFO] skip {dat}: {exc}")

    if fit_rows:
        summary_csv = root / "msd_fit_summary.csv"
        with summary_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "task_group",
                    "temperature_K",
                    "D_cm2_s",
                    "D_cm2_s_std",
                    "slope",
                    "slope_std",
                    "intercept",
                    "r2",
                    "fit_start_index",
                    "fit_end_index",
                    "source",
                ],
            )
            writer.writeheader()
            writer.writerows(fit_rows)
        print(f"[DONE] MSD fit summary: {summary_csv}")

    print(f"[DONE] MSD plots generated: {made}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
