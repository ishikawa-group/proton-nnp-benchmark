#!/usr/bin/env python3
"""Arrhenius fit from diffusion_results.txt."""
from __future__ import annotations

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Arrhenius plot from diffusion_results.txt",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, help="diffusion_results.txt")
    parser.add_argument("--output-dir", default=".", help="Output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = []
    with open(args.input) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            t, d, r2 = line.split()
            data.append((float(t), float(d)))

    if len(data) < 2:
        print("Need >= 2 temperatures")
        return

    temperatures = np.array([t for t, _ in data])
    diffusion_coeffs = np.array([d for _, d in data])

    inv_T = 1000 / temperatures
    ln_D = np.log(diffusion_coeffs)

    slope, intercept = np.polyfit(inv_T, ln_D, 1)
    Ea = -slope * 8.617e-5
    D0 = np.exp(intercept)

    os.makedirs(args.output_dir, exist_ok=True)

    plt.figure(figsize=(8, 6))
    plt.scatter(inv_T, ln_D, s=60, color="red", zorder=3)
    x_fit = np.linspace(inv_T.min() * 0.95, inv_T.max() * 1.05, 100)
    y_fit = slope * x_fit + intercept
    plt.plot(x_fit, y_fit, "b-", linewidth=2, label=f"Ea = {Ea:.3f} eV")
    plt.xlabel("1000/T (K^-1)")
    plt.ylabel("ln(D) (cm^2/s)")
    plt.title("Arrhenius Plot")
    plt.legend()
    plt.grid(True, alpha=0.3)

    out_plot = os.path.join(args.output_dir, "arrhenius_plot.png")
    plt.savefig(out_plot, dpi=300, bbox_inches="tight")
    plt.close()

    param_path = os.path.join(args.output_dir, "arrhenius_parameters.txt")
    with open(param_path, "w") as f:
        f.write(f"Activation energy: {Ea:.4f} eV\n")
        f.write(f"Pre-exponential factor: {D0:.6e} cm^2/s\n")
        f.write(f"Temperature range: {temperatures.min()}-{temperatures.max()} K\n")

    print(f"Wrote {out_plot} and {param_path}")


if __name__ == "__main__":
    main()
